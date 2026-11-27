// Copyright 2026 GPU Specialization Capstone.
//
// Custom CUDA kernels for the feature pipeline. The FFT between the framing
// and mel stages is done by cuFFT (see gpu_features.cu).
//
// Many utterances are packed into one batch. Each kernel works on the
// batch's flat frame index and uses UtteranceSegment records to find where
// each utterance's samples and frames live.

#ifndef AUDIO_FEATURES_SRC_KERNELS_CUH_
#define AUDIO_FEATURES_SRC_KERNELS_CUH_

#include <cuda_runtime.h>
#include <cufft.h>

#include <cstdint>

namespace audio_features {

// Where one utterance sits inside a packed batch.
struct UtteranceSegment {
  int sample_offset;  // First sample in the batch's PCM buffer.
  int num_samples;    // Samples copied for this utterance.
  int frame_offset;   // First row in the batch's frame/feature matrices.
  int num_frames;
};

// Read-only lookup tables in device memory (see feature_config.h).
struct DeviceTables {
  const float* window;     // [win_length]
  const int* mel_start;    // [n_mels]
  const int* mel_length;   // [n_mels]
  const int* mel_offset;   // [n_mels]
  const float* mel_weights;
  const float* dct;        // [n_mfcc][n_mels]
};

// Shapes and parameters the kernels need.
struct KernelParams {
  int n_fft;
  int num_bins;  // n_fft / 2 + 1
  int win_length;
  int hop_length;
  int n_mels;
  int n_mfcc;
  float preemphasis;
};

// int16 PCM -> pre-emphasized, Hann-windowed, zero-padded float frames
// [total_frames][n_fft], ready for a batched real-to-complex FFT.
void LaunchFrameKernel(const int16_t* pcm, const UtteranceSegment* segments,
                       const int* frame_to_utterance, int total_frames,
                       const DeviceTables& tables, const KernelParams& params,
                       float* frames, cudaStream_t stream);

// Complex spectrum [total_frames][num_bins] -> power -> mel filterbank ->
// log -> DCT-II. Writes log-mel [total_frames][n_mels] and MFCC
// [total_frames][n_mfcc].
void LaunchMelMfccKernel(const cufftComplex* spectrum, int total_frames,
                         const DeviceTables& tables,
                         const KernelParams& params, float* log_mel,
                         float* mfcc, cudaStream_t stream);

// Per-utterance cepstral mean and variance normalization of the MFCCs.
void LaunchCmvnKernel(const UtteranceSegment* segments, int num_utterances,
                      int n_mfcc, float* mfcc, cudaStream_t stream);

}  // namespace audio_features

#endif  // AUDIO_FEATURES_SRC_KERNELS_CUH_
