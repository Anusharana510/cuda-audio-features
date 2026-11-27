// Copyright 2026 GPU Specialization Capstone.
//
// Feature-extraction parameters and the lookup tables (window, mel
// filterbank, DCT matrix) shared by the CPU reference and the GPU pipeline.
// Building the tables in one place guarantees both implementations use
// bit-identical constants, so any difference in their output comes from the
// arithmetic (cuFFT vs. CPU FFT, float summation order), not the setup.

#ifndef AUDIO_FEATURES_SRC_FEATURE_CONFIG_H_
#define AUDIO_FEATURES_SRC_FEATURE_CONFIG_H_

#include <string>
#include <vector>

namespace audio_features {

// Hard limits that size the GPU kernels' shared memory.
inline constexpr int kMaxFftSize = 4096;
inline constexpr int kMaxMelBands = 256;
inline constexpr int kMaxMfcc = 64;

struct FeatureConfig {
  int sample_rate = 16000;
  int n_fft = 512;          // FFT size; must be a power of two.
  int win_length = 400;     // 25 ms at 16 kHz.
  int hop_length = 160;     // 10 ms at 16 kHz.
  int n_mels = 40;
  int n_mfcc = 13;
  float f_min = 20.0f;
  float f_max = 0.0f;       // 0 means sample_rate / 2.
  float preemphasis = 0.97f;
  bool apply_cmvn = true;   // Per-utterance mean/variance normalization.

  int NumBins() const { return n_fft / 2 + 1; }

  // Frames produced for a signal of num_samples samples. Frames never run
  // past the end of the signal ("snip edges"), except that a signal shorter
  // than one window still yields one zero-padded frame.
  int NumFrames(int num_samples) const;

  // Returns an empty string if the configuration is valid, otherwise a
  // human-readable description of the first problem found.
  std::string Validate() const;
};

// Triangular mel filters stored sparsely. Filter m covers FFT bins
// [start[m], start[m] + length[m]) and its weights live at
// weights[offset[m] ... offset[m] + length[m]).
struct MelFilterbank {
  std::vector<int> start;
  std::vector<int> length;
  std::vector<int> offset;
  std::vector<float> weights;
};

// All precomputed tables needed to turn audio into features.
struct FeatureTables {
  std::vector<float> window;  // [win_length]
  MelFilterbank mel;
  std::vector<float> dct;     // [n_mfcc][n_mels], row-major.
};

// Features of one utterance, both stored row-major by frame.
struct Features {
  int num_frames = 0;
  std::vector<float> log_mel;  // [num_frames][n_mels]
  std::vector<float> mfcc;     // [num_frames][n_mfcc]
};

// Periodic Hann window of win_length samples.
std::vector<float> BuildHannWindow(const FeatureConfig& config);

// HTK-style mel filterbank (mel = 2595 * log10(1 + f / 700)).
MelFilterbank BuildMelFilterbank(const FeatureConfig& config);

// Orthonormal DCT-II matrix, row-major [n_mfcc][n_mels].
std::vector<float> BuildDctMatrix(const FeatureConfig& config);

// Convenience wrapper that builds all three tables.
FeatureTables BuildFeatureTables(const FeatureConfig& config);

// Floor applied before the log so silent bands give a finite value.
inline constexpr float kLogFloor = 1e-10f;

// Small constant added to the variance in CMVN to avoid dividing by zero.
inline constexpr float kCmvnEpsilon = 1e-8f;

}  // namespace audio_features

#endif  // AUDIO_FEATURES_SRC_FEATURE_CONFIG_H_
