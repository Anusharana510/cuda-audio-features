// Copyright 2026 GPU Specialization Capstone.
//
// Host side of the GPU pipeline.
//
// Batching: many short utterances are packed back to back into one PCM
// buffer, so one launch of each kernel and one batched cuFFT call cover
// thousands of frames from dozens of files. Launching per file would leave
// the GPU mostly idle on 1-second clips (about 100 frames each).
//
// Streams: the extractor owns N "slots", each with its own CUDA stream,
// pinned host buffers, device buffers and cuFFT plan. Batch b goes to slot
// b % N. While slot A's batch is copying or computing, the host packs the
// next batch into slot B, and the copy engine can move slot B's data while
// the SMs run slot A's kernels.

#include "gpu_features.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include "cuda_check.cuh"
#include "kernels.cuh"

namespace audio_features {
namespace {

// CUDA events recorded between stages, in the order they are recorded.
enum EventIndex {
  kEventStart = 0,
  kEventAfterH2d,
  kEventAfterFrame,
  kEventAfterFft,
  kEventAfterMel,
  kEventAfterCmvn,
  kEventAfterD2h,
  kNumEvents
};

// A run of consecutive utterances processed together.
struct Batch {
  int first_utterance = 0;
  int num_utterances = 0;
  int total_frames = 0;
  int total_samples = 0;
};

template <typename T>
T* DeviceAlloc(size_t count) {
  T* ptr = nullptr;
  CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
  return ptr;
}

template <typename T>
T* PinnedAlloc(size_t count) {
  T* ptr = nullptr;
  CUDA_CHECK(cudaMallocHost(&ptr, count * sizeof(T)));
  return ptr;
}

template <typename T>
T* UploadVector(const std::vector<T>& host) {
  // Allocate at least one element so empty tables still get a valid pointer.
  T* device = DeviceAlloc<T>(host.empty() ? 1 : host.size());
  if (!host.empty()) {
    CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T),
                          cudaMemcpyHostToDevice));
  }
  return device;
}

// Samples that the frames of an utterance actually touch.
int SamplesNeeded(const FeatureConfig& config, int num_samples) {
  if (num_samples < config.win_length) return num_samples;
  const int frames = config.NumFrames(num_samples);
  return (frames - 1) * config.hop_length + config.win_length;
}

// Everything one in-flight batch needs.
struct StreamSlot {
  cudaStream_t stream = nullptr;
  cufftHandle plan = 0;
  cudaEvent_t events[kNumEvents] = {};

  int16_t* host_pcm = nullptr;
  int16_t* device_pcm = nullptr;
  UtteranceSegment* host_segments = nullptr;
  UtteranceSegment* device_segments = nullptr;
  int* host_frame_to_utterance = nullptr;
  int* device_frame_to_utterance = nullptr;

  float* device_frames = nullptr;
  cufftComplex* device_spectrum = nullptr;
  float* device_log_mel = nullptr;
  float* device_mfcc = nullptr;
  float* host_log_mel = nullptr;
  float* host_mfcc = nullptr;

  int batch = -1;  // Batch currently in flight, or -1 when idle.
};

float ElapsedMs(cudaEvent_t start, cudaEvent_t stop) {
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  return ms;
}

}  // namespace

struct GpuFeatureExtractor::Impl {
  FeatureConfig config;
  KernelParams params{};
  DeviceTables tables{};
  int batch_frames = 0;
  int batch_samples = 0;
  std::vector<void*> table_buffers;
  std::vector<StreamSlot> slots;

  void InitSlot(StreamSlot* slot);
  void FreeSlot(StreamSlot* slot);
  std::vector<Batch> PlanBatches(const std::vector<Utterance>& utterances);
  void PackAndLaunch(const std::vector<Utterance>& utterances,
                     const Batch& batch, StreamSlot* slot);
  void WaitAndUnpack(const Batch& batch, StreamSlot* slot,
                     std::vector<Features>* features, GpuStageTimes* times);
};

void GpuFeatureExtractor::Impl::InitSlot(StreamSlot* slot) {
  const size_t frames = batch_frames;
  CUDA_CHECK(cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking));
  for (cudaEvent_t& event : slot->events) CUDA_CHECK(cudaEventCreate(&event));

  slot->host_pcm = PinnedAlloc<int16_t>(batch_samples);
  slot->device_pcm = DeviceAlloc<int16_t>(batch_samples);
  // A batch never holds more utterances than frames (each has >= 1 frame,
  // empty files are skipped before they get here).
  slot->host_segments = PinnedAlloc<UtteranceSegment>(frames);
  slot->device_segments = DeviceAlloc<UtteranceSegment>(frames);
  slot->host_frame_to_utterance = PinnedAlloc<int>(frames);
  slot->device_frame_to_utterance = DeviceAlloc<int>(frames);

  slot->device_frames = DeviceAlloc<float>(frames * params.n_fft);
  slot->device_spectrum = DeviceAlloc<cufftComplex>(frames * params.num_bins);
  slot->device_log_mel = DeviceAlloc<float>(frames * params.n_mels);
  slot->device_mfcc = DeviceAlloc<float>(frames * params.n_mfcc);
  slot->host_log_mel = PinnedAlloc<float>(frames * params.n_mels);
  slot->host_mfcc = PinnedAlloc<float>(frames * params.n_mfcc);
  // The FFT always transforms batch_frames rows; rows past the batch's real
  // frames are ignored, but start them at zero rather than garbage.
  CUDA_CHECK(cudaMemset(slot->device_frames, 0,
                        frames * params.n_fft * sizeof(float)));

  // One plan per slot: a cuFFT plan owns a work area, so two streams must
  // not share one plan concurrently.
  int fft_size = params.n_fft;
  CUFFT_CHECK(cufftPlanMany(&slot->plan, 1, &fft_size, nullptr, 1,
                            params.n_fft, nullptr, 1, params.num_bins,
                            CUFFT_R2C, batch_frames));
  CUFFT_CHECK(cufftSetStream(slot->plan, slot->stream));
}

void GpuFeatureExtractor::Impl::FreeSlot(StreamSlot* slot) {
  cufftDestroy(slot->plan);
  for (cudaEvent_t event : slot->events) cudaEventDestroy(event);
  cudaFreeHost(slot->host_pcm);
  cudaFree(slot->device_pcm);
  cudaFreeHost(slot->host_segments);
  cudaFree(slot->device_segments);
  cudaFreeHost(slot->host_frame_to_utterance);
  cudaFree(slot->device_frame_to_utterance);
  cudaFree(slot->device_frames);
  cudaFree(slot->device_spectrum);
  cudaFree(slot->device_log_mel);
  cudaFree(slot->device_mfcc);
  cudaFreeHost(slot->host_log_mel);
  cudaFreeHost(slot->host_mfcc);
  cudaStreamDestroy(slot->stream);
}

std::vector<Batch> GpuFeatureExtractor::Impl::PlanBatches(
    const std::vector<Utterance>& utterances) {
  std::vector<Batch> batches;
  Batch current;
  for (int i = 0; i < static_cast<int>(utterances.size()); ++i) {
    const int num_samples = static_cast<int>(utterances[i].pcm.size());
    const int frames = config.NumFrames(num_samples);
    const int samples = SamplesNeeded(config, num_samples);
    if (frames > batch_frames) {
      std::fprintf(stderr,
                   "Utterance %s has %d frames, more than --batch_frames=%d\n",
                   utterances[i].name.c_str(), frames, batch_frames);
      std::exit(EXIT_FAILURE);
    }
    const bool fits = current.total_frames + frames <= batch_frames &&
                      current.total_samples + samples <= batch_samples;
    if (!fits && current.num_utterances > 0) {
      batches.push_back(current);
      current = Batch();
      current.first_utterance = i;
    }
    ++current.num_utterances;
    current.total_frames += frames;
    current.total_samples += samples;
  }
  if (current.num_utterances > 0) batches.push_back(current);
  return batches;
}

void GpuFeatureExtractor::Impl::PackAndLaunch(
    const std::vector<Utterance>& utterances, const Batch& batch,
    StreamSlot* slot) {
  // Pack into pinned memory. Pinned (page-locked) buffers are what let
  // cudaMemcpyAsync run truly asynchronously via DMA.
  int sample_offset = 0;
  int frame_offset = 0;
  for (int u = 0; u < batch.num_utterances; ++u) {
    const Utterance& utt = utterances[batch.first_utterance + u];
    const int num_samples = static_cast<int>(utt.pcm.size());
    UtteranceSegment& segment = slot->host_segments[u];
    segment.sample_offset = sample_offset;
    segment.num_samples = SamplesNeeded(config, num_samples);
    segment.frame_offset = frame_offset;
    segment.num_frames = config.NumFrames(num_samples);
    std::memcpy(slot->host_pcm + sample_offset, utt.pcm.data(),
                segment.num_samples * sizeof(int16_t));
    for (int f = 0; f < segment.num_frames; ++f) {
      slot->host_frame_to_utterance[frame_offset + f] = u;
    }
    sample_offset += segment.num_samples;
    frame_offset += segment.num_frames;
  }

  cudaStream_t stream = slot->stream;
  const int frames = batch.total_frames;
  CUDA_CHECK(cudaEventRecord(slot->events[kEventStart], stream));
  CUDA_CHECK(cudaMemcpyAsync(slot->device_pcm, slot->host_pcm,
                             batch.total_samples * sizeof(int16_t),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(slot->device_segments, slot->host_segments,
                             batch.num_utterances * sizeof(UtteranceSegment),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(slot->device_frame_to_utterance,
                             slot->host_frame_to_utterance,
                             frames * sizeof(int), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaEventRecord(slot->events[kEventAfterH2d], stream));

  LaunchFrameKernel(slot->device_pcm, slot->device_segments,
                    slot->device_frame_to_utterance, frames, tables, params,
                    slot->device_frames, stream);
  CUDA_CHECK(cudaEventRecord(slot->events[kEventAfterFrame], stream));

  CUFFT_CHECK(cufftExecR2C(slot->plan, slot->device_frames,
                           slot->device_spectrum));
  CUDA_CHECK(cudaEventRecord(slot->events[kEventAfterFft], stream));

  LaunchMelMfccKernel(slot->device_spectrum, frames, tables, params,
                      slot->device_log_mel, slot->device_mfcc, stream);
  CUDA_CHECK(cudaEventRecord(slot->events[kEventAfterMel], stream));

  if (config.apply_cmvn) {
    LaunchCmvnKernel(slot->device_segments, batch.num_utterances,
                     params.n_mfcc, slot->device_mfcc, stream);
  }
  CUDA_CHECK(cudaEventRecord(slot->events[kEventAfterCmvn], stream));

  CUDA_CHECK(cudaMemcpyAsync(slot->host_log_mel, slot->device_log_mel,
                             static_cast<size_t>(frames) * params.n_mels *
                                 sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(slot->host_mfcc, slot->device_mfcc,
                             static_cast<size_t>(frames) * params.n_mfcc *
                                 sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaEventRecord(slot->events[kEventAfterD2h], stream));
}

void GpuFeatureExtractor::Impl::WaitAndUnpack(const Batch& batch,
                                              StreamSlot* slot,
                                              std::vector<Features>* features,
                                              GpuStageTimes* times) {
  CUDA_CHECK(cudaStreamSynchronize(slot->stream));
  const cudaEvent_t* e = slot->events;
  times->h2d_ms += ElapsedMs(e[kEventStart], e[kEventAfterH2d]);
  times->frame_ms += ElapsedMs(e[kEventAfterH2d], e[kEventAfterFrame]);
  times->fft_ms += ElapsedMs(e[kEventAfterFrame], e[kEventAfterFft]);
  times->mel_mfcc_ms += ElapsedMs(e[kEventAfterFft], e[kEventAfterMel]);
  times->cmvn_ms += ElapsedMs(e[kEventAfterMel], e[kEventAfterCmvn]);
  times->d2h_ms += ElapsedMs(e[kEventAfterCmvn], e[kEventAfterD2h]);

  for (int u = 0; u < batch.num_utterances; ++u) {
    const UtteranceSegment& segment = slot->host_segments[u];
    Features& out = (*features)[batch.first_utterance + u];
    out.num_frames = segment.num_frames;
    const float* log_mel =
        slot->host_log_mel +
        static_cast<size_t>(segment.frame_offset) * params.n_mels;
    const float* mfcc = slot->host_mfcc +
                        static_cast<size_t>(segment.frame_offset) *
                            params.n_mfcc;
    out.log_mel.assign(log_mel, log_mel + static_cast<size_t>(
                                              segment.num_frames) *
                                              params.n_mels);
    out.mfcc.assign(mfcc, mfcc + static_cast<size_t>(segment.num_frames) *
                                     params.n_mfcc);
  }
  slot->batch = -1;
}

GpuFeatureExtractor::GpuFeatureExtractor(const FeatureConfig& config,
                                         const FeatureTables& tables,
                                         int num_streams, int batch_frames)
    : impl_(std::make_unique<Impl>()) {
  Impl& impl = *impl_;
  impl.config = config;
  impl.params.n_fft = config.n_fft;
  impl.params.num_bins = config.NumBins();
  impl.params.win_length = config.win_length;
  impl.params.hop_length = config.hop_length;
  impl.params.n_mels = config.n_mels;
  impl.params.n_mfcc = config.n_mfcc;
  impl.params.preemphasis = config.preemphasis;
  impl.batch_frames = batch_frames;
  // Each frame adds at most win_length new samples, so this always fits.
  impl.batch_samples = batch_frames * config.win_length;

  float* window = UploadVector(tables.window);
  int* mel_start = UploadVector(tables.mel.start);
  int* mel_length = UploadVector(tables.mel.length);
  int* mel_offset = UploadVector(tables.mel.offset);
  float* mel_weights = UploadVector(tables.mel.weights);
  float* dct = UploadVector(tables.dct);
  impl.table_buffers = {window,     mel_start,   mel_length,
                        mel_offset, mel_weights, dct};
  impl.tables = {window, mel_start, mel_length, mel_offset, mel_weights, dct};

  impl.slots.resize(num_streams);
  for (StreamSlot& slot : impl.slots) impl.InitSlot(&slot);
  // The slots use non-blocking streams, which do not wait for the legacy
  // default stream, so make sure the setup memsets have finished.
  CUDA_CHECK(cudaDeviceSynchronize());
}

GpuFeatureExtractor::~GpuFeatureExtractor() {
  cudaDeviceSynchronize();
  for (StreamSlot& slot : impl_->slots) impl_->FreeSlot(&slot);
  for (void* buffer : impl_->table_buffers) cudaFree(buffer);
}

GpuRunStats GpuFeatureExtractor::Run(const std::vector<Utterance>& utterances,
                                     std::vector<Features>* features) {
  Impl& impl = *impl_;
  GpuRunStats stats;
  features->assign(utterances.size(), Features());
  stats.batch_of_utterance.assign(utterances.size(), -1);
  stats.stream_of_utterance.assign(utterances.size(), -1);

  const auto start = std::chrono::steady_clock::now();
  const std::vector<Batch> batches = impl.PlanBatches(utterances);
  const int num_slots = static_cast<int>(impl.slots.size());

  for (int b = 0; b < static_cast<int>(batches.size()); ++b) {
    StreamSlot& slot = impl.slots[b % num_slots];
    // The slot's pinned buffers are reused, so its previous batch must be
    // finished (and its results copied out) before packing new input.
    if (slot.batch >= 0) {
      impl.WaitAndUnpack(batches[slot.batch], &slot, features, &stats.stages);
    }
    impl.PackAndLaunch(utterances, batches[b], &slot);
    slot.batch = b;
    for (int u = 0; u < batches[b].num_utterances; ++u) {
      stats.batch_of_utterance[batches[b].first_utterance + u] = b;
      stats.stream_of_utterance[batches[b].first_utterance + u] =
          b % num_slots;
    }
  }
  for (StreamSlot& slot : impl.slots) {
    if (slot.batch >= 0) {
      impl.WaitAndUnpack(batches[slot.batch], &slot, features, &stats.stages);
    }
  }

  const auto stop = std::chrono::steady_clock::now();
  stats.wall_ms =
      std::chrono::duration<double, std::milli>(stop - start).count();
  stats.num_batches = static_cast<int>(batches.size());
  return stats;
}

std::string GpuFeatureExtractor::DeviceSummary() {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  int runtime_version = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
  std::ostringstream summary;
  summary << prop.name << " (compute " << prop.major << "." << prop.minor
          << ", " << prop.multiProcessorCount << " SMs, "
          << prop.totalGlobalMem / (1024 * 1024) << " MiB, CUDA runtime "
          << runtime_version / 1000 << "." << (runtime_version % 1000) / 10
          << ")";
  return summary.str();
}

}  // namespace audio_features
