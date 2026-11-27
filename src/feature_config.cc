// Copyright 2026 GPU Specialization Capstone.

#include "feature_config.h"

#include <cmath>
#include <sstream>

namespace audio_features {
namespace {

constexpr double kPi = 3.14159265358979323846;

double HzToMel(double hz) { return 2595.0 * std::log10(1.0 + hz / 700.0); }

bool IsPowerOfTwo(int value) { return value > 0 && (value & (value - 1)) == 0; }

}  // namespace

int FeatureConfig::NumFrames(int num_samples) const {
  if (num_samples <= 0) return 0;
  if (num_samples < win_length) return 1;
  return 1 + (num_samples - win_length) / hop_length;
}

std::string FeatureConfig::Validate() const {
  std::ostringstream error;
  const float nyquist = sample_rate / 2.0f;
  const float upper = f_max > 0.0f ? f_max : nyquist;
  if (sample_rate <= 0) {
    error << "sample_rate must be positive";
  } else if (!IsPowerOfTwo(n_fft) || n_fft > kMaxFftSize) {
    error << "n_fft must be a power of two <= " << kMaxFftSize;
  } else if (win_length <= 0 || win_length > n_fft) {
    error << "win_length must be in [1, n_fft]";
  } else if (hop_length <= 0 || hop_length > win_length) {
    error << "hop_length must be in [1, win_length]";
  } else if (n_mels <= 0 || n_mels > kMaxMelBands) {
    error << "n_mels must be in [1, " << kMaxMelBands << "]";
  } else if (n_mfcc <= 0 || n_mfcc > n_mels || n_mfcc > kMaxMfcc) {
    error << "n_mfcc must be in [1, min(n_mels, " << kMaxMfcc << ")]";
  } else if (f_min < 0.0f || upper > nyquist || f_min >= upper) {
    error << "need 0 <= f_min < f_max <= sample_rate / 2";
  } else if (preemphasis < 0.0f || preemphasis >= 1.0f) {
    error << "preemphasis must be in [0, 1)";
  }
  return error.str();
}

std::vector<float> BuildHannWindow(const FeatureConfig& config) {
  std::vector<float> window(config.win_length);
  for (int i = 0; i < config.win_length; ++i) {
    window[i] = static_cast<float>(
        0.5 - 0.5 * std::cos(2.0 * kPi * i / config.win_length));
  }
  return window;
}

MelFilterbank BuildMelFilterbank(const FeatureConfig& config) {
  const double upper_hz =
      config.f_max > 0.0f ? config.f_max : config.sample_rate / 2.0;
  const double mel_low = HzToMel(config.f_min);
  const double mel_high = HzToMel(upper_hz);
  const double mel_step = (mel_high - mel_low) / (config.n_mels + 1);
  const double bin_hz = static_cast<double>(config.sample_rate) / config.n_fft;

  MelFilterbank bank;
  bank.start.resize(config.n_mels);
  bank.length.resize(config.n_mels);
  bank.offset.resize(config.n_mels);
  for (int m = 0; m < config.n_mels; ++m) {
    const double left = mel_low + m * mel_step;
    const double center = left + mel_step;
    const double right = center + mel_step;
    bank.start[m] = 0;
    bank.length[m] = 0;
    bank.offset[m] = static_cast<int>(bank.weights.size());
    for (int k = 0; k < config.NumBins(); ++k) {
      const double mel = HzToMel(k * bin_hz);
      double weight = 0.0;
      if (mel > left && mel < center) {
        weight = (mel - left) / (center - left);
      } else if (mel >= center && mel < right) {
        weight = (right - mel) / (right - center);
      }
      if (weight <= 0.0) continue;
      // Triangles are convex, so non-zero bins form one contiguous run.
      if (bank.length[m] == 0) bank.start[m] = k;
      bank.weights.push_back(static_cast<float>(weight));
      ++bank.length[m];
    }
  }
  return bank;
}

std::vector<float> BuildDctMatrix(const FeatureConfig& config) {
  const int num_mels = config.n_mels;
  std::vector<float> dct(static_cast<size_t>(config.n_mfcc) * num_mels);
  for (int k = 0; k < config.n_mfcc; ++k) {
    const double scale =
        k == 0 ? std::sqrt(1.0 / num_mels) : std::sqrt(2.0 / num_mels);
    for (int m = 0; m < num_mels; ++m) {
      dct[static_cast<size_t>(k) * num_mels + m] = static_cast<float>(
          scale * std::cos(kPi * k * (m + 0.5) / num_mels));
    }
  }
  return dct;
}

FeatureTables BuildFeatureTables(const FeatureConfig& config) {
  FeatureTables tables;
  tables.window = BuildHannWindow(config);
  tables.mel = BuildMelFilterbank(config);
  tables.dct = BuildDctMatrix(config);
  return tables;
}

}  // namespace audio_features
