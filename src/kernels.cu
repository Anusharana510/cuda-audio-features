// Copyright 2026 GPU Specialization Capstone.

#include "kernels.cuh"

#include "cuda_check.cuh"
#include "feature_config.h"

namespace audio_features {
namespace {

constexpr int kWarpSize = 32;
constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kFrameThreads = 128;
constexpr int kMelThreads = 256;
constexpr int kCmvnThreads = 256;

// Tree reduction inside one warp using register shuffles (no shared
// memory, no __syncthreads). Lane 0 ends up holding the full sum.
__device__ __forceinline__ float WarpSum(float value) {
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(kFullMask, value, offset);
  }
  return value;
}

// Same as WarpSum, but every lane receives the result.
__device__ __forceinline__ float WarpSumAll(float value) {
  return __shfl_sync(kFullMask, WarpSum(value), 0);
}

// One block per frame. Threads stride over the n_fft output samples, so
// neighbouring threads read neighbouring PCM samples (coalesced loads) and
// write neighbouring floats (coalesced stores).
__global__ void FrameKernel(const int16_t* __restrict__ pcm,
                            const UtteranceSegment* __restrict__ segments,
                            const int* __restrict__ frame_to_utterance,
                            const float* __restrict__ window,
                            KernelParams params, float* __restrict__ frames) {
  const int frame = blockIdx.x;
  const UtteranceSegment segment = segments[frame_to_utterance[frame]];
  const int16_t* samples = pcm + segment.sample_offset;
  const int start = (frame - segment.frame_offset) * params.hop_length;
  const float kScale = 1.0f / 32768.0f;
  float* out = frames + static_cast<size_t>(frame) * params.n_fft;

  for (int i = threadIdx.x; i < params.n_fft; i += blockDim.x) {
    float value = 0.0f;
    const int j = start + i;
    if (i < params.win_length && j < segment.num_samples) {
      const float current = samples[j] * kScale;
      const float previous = j > 0 ? samples[j - 1] * kScale : current;
      value = (current - params.preemphasis * previous) * window[i];
    }
    out[i] = value;
  }
}

// One block per frame, three phases separated by __syncthreads():
//   1. all threads turn the complex spectrum into a power spectrum in shared
//      memory (so the filterbank never re-reads global memory);
//   2. one warp per mel band: lanes stride over the band's bins and combine
//      with a shuffle reduction, then lane 0 takes the log;
//   3. one warp per cepstral coefficient: the same pattern over the log-mel
//      vector (also in shared memory) gives the DCT.
// Fusing the three steps into one kernel keeps the power spectrum and the
// log-mel vector on-chip instead of making two round trips to DRAM.
__global__ void MelMfccKernel(const cufftComplex* __restrict__ spectrum,
                              DeviceTables tables, KernelParams params,
                              float* __restrict__ log_mel,
                              float* __restrict__ mfcc) {
  extern __shared__ float shared[];
  float* power = shared;                     // [num_bins]
  float* frame_log_mel = shared + params.num_bins;  // [n_mels]

  const int frame = blockIdx.x;
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  const int num_warps = blockDim.x / kWarpSize;

  const cufftComplex* frame_spectrum =
      spectrum + static_cast<size_t>(frame) * params.num_bins;
  for (int k = threadIdx.x; k < params.num_bins; k += blockDim.x) {
    const cufftComplex c = frame_spectrum[k];
    power[k] = c.x * c.x + c.y * c.y;
  }
  __syncthreads();

  for (int m = warp; m < params.n_mels; m += num_warps) {
    const int start = tables.mel_start[m];
    const int length = tables.mel_length[m];
    const float* weights = tables.mel_weights + tables.mel_offset[m];
    float energy = 0.0f;
    for (int b = lane; b < length; b += kWarpSize) {
      energy += weights[b] * power[start + b];
    }
    energy = WarpSum(energy);
    if (lane == 0) {
      const float value = logf(fmaxf(energy, kLogFloor));
      frame_log_mel[m] = value;
      log_mel[static_cast<size_t>(frame) * params.n_mels + m] = value;
    }
  }
  __syncthreads();

  for (int k = warp; k < params.n_mfcc; k += num_warps) {
    const float* dct_row = tables.dct + static_cast<size_t>(k) * params.n_mels;
    float sum = 0.0f;
    for (int m = lane; m < params.n_mels; m += kWarpSize) {
      sum += dct_row[m] * frame_log_mel[m];
    }
    sum = WarpSum(sum);
    if (lane == 0) mfcc[static_cast<size_t>(frame) * params.n_mfcc + k] = sum;
  }
}

// One block per utterance, one warp per coefficient. Lanes stride over the
// utterance's frames; two shuffle reductions give the mean and then the
// variance (two passes are more accurate in float than sum/sum-of-squares).
__global__ void CmvnKernel(const UtteranceSegment* __restrict__ segments,
                           int n_mfcc, float* __restrict__ mfcc) {
  const UtteranceSegment segment = segments[blockIdx.x];
  if (segment.num_frames == 0) return;
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  const int num_warps = blockDim.x / kWarpSize;
  float* rows = mfcc + static_cast<size_t>(segment.frame_offset) * n_mfcc;
  const float inv_frames = 1.0f / segment.num_frames;

  for (int c = warp; c < n_mfcc; c += num_warps) {
    float sum = 0.0f;
    for (int f = lane; f < segment.num_frames; f += kWarpSize) {
      sum += rows[f * n_mfcc + c];
    }
    const float mean = WarpSumAll(sum) * inv_frames;

    float squares = 0.0f;
    for (int f = lane; f < segment.num_frames; f += kWarpSize) {
      const float d = rows[f * n_mfcc + c] - mean;
      squares += d * d;
    }
    const float inv_std = rsqrtf(WarpSumAll(squares) * inv_frames +
                                 kCmvnEpsilon);

    for (int f = lane; f < segment.num_frames; f += kWarpSize) {
      float& value = rows[f * n_mfcc + c];
      value = (value - mean) * inv_std;
    }
  }
}

}  // namespace

void LaunchFrameKernel(const int16_t* pcm, const UtteranceSegment* segments,
                       const int* frame_to_utterance, int total_frames,
                       const DeviceTables& tables, const KernelParams& params,
                       float* frames, cudaStream_t stream) {
  if (total_frames == 0) return;
  FrameKernel<<<total_frames, kFrameThreads, 0, stream>>>(
      pcm, segments, frame_to_utterance, tables.window, params, frames);
  CUDA_CHECK_LAUNCH();
}

void LaunchMelMfccKernel(const cufftComplex* spectrum, int total_frames,
                         const DeviceTables& tables,
                         const KernelParams& params, float* log_mel,
                         float* mfcc, cudaStream_t stream) {
  if (total_frames == 0) return;
  const size_t shared_bytes = (params.num_bins + params.n_mels) * sizeof(float);
  MelMfccKernel<<<total_frames, kMelThreads, shared_bytes, stream>>>(
      spectrum, tables, params, log_mel, mfcc);
  CUDA_CHECK_LAUNCH();
}

void LaunchCmvnKernel(const UtteranceSegment* segments, int num_utterances,
                      int n_mfcc, float* mfcc, cudaStream_t stream) {
  if (num_utterances == 0) return;
  CmvnKernel<<<num_utterances, kCmvnThreads, 0, stream>>>(segments, n_mfcc,
                                                          mfcc);
  CUDA_CHECK_LAUNCH();
}

}  // namespace audio_features
