// Copyright 2026 GPU Specialization Capstone.
//
// Batched, multi-stream GPU feature extractor. This header deliberately has
// no CUDA types in it so that plain C++ translation units (main.cc) can use
// it; all CUDA state lives behind a pointer to an implementation struct.

#ifndef AUDIO_FEATURES_SRC_GPU_FEATURES_H_
#define AUDIO_FEATURES_SRC_GPU_FEATURES_H_

#include <memory>
#include <string>
#include <vector>

#include "feature_config.h"
#include "wav_io.h"

namespace audio_features {

// Time each stage spent on its stream, summed over all batches, measured
// with CUDA events. When several streams run at once these intervals
// overlap, so their sum can be larger than the wall time.
struct GpuStageTimes {
  double h2d_ms = 0.0;
  double frame_ms = 0.0;
  double fft_ms = 0.0;
  double mel_mfcc_ms = 0.0;
  double cmvn_ms = 0.0;
  double d2h_ms = 0.0;
};

struct GpuRunStats {
  int num_batches = 0;
  double wall_ms = 0.0;  // Host clock: pack + transfer + compute + unpack.
  GpuStageTimes stages;
  std::vector<int> batch_of_utterance;
  std::vector<int> stream_of_utterance;
};

class GpuFeatureExtractor {
 public:
  // batch_frames is the frame capacity of one batch and must be at least the
  // frame count of the longest utterance. num_streams batches can be in
  // flight at once, each with its own buffers and cuFFT plan.
  GpuFeatureExtractor(const FeatureConfig& config, const FeatureTables& tables,
                      int num_streams, int batch_frames);
  ~GpuFeatureExtractor();

  GpuFeatureExtractor(const GpuFeatureExtractor&) = delete;
  GpuFeatureExtractor& operator=(const GpuFeatureExtractor&) = delete;

  // Extracts features for every utterance; (*features)[i] belongs to
  // utterances[i]. All utterances must use config.sample_rate.
  GpuRunStats Run(const std::vector<Utterance>& utterances,
                  std::vector<Features>* features);

  // One-line description of the active GPU (name, compute capability...).
  static std::string DeviceSummary();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace audio_features

#endif  // AUDIO_FEATURES_SRC_GPU_FEATURES_H_
