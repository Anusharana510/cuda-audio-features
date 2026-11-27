// Copyright 2026 GPU Specialization Capstone.

#include "cpu_features.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <utility>

namespace audio_features {
namespace {

constexpr double kPi = 3.14159265358979323846;

// In-place iterative radix-2 Cooley-Tukey FFT; data.size() is a power of 2.
void Fft(std::vector<std::complex<double>>* data) {
  std::vector<std::complex<double>>& a = *data;
  const int n = static_cast<int>(a.size());
  for (int i = 1, j = 0; i < n; ++i) {  // Bit-reversal permutation.
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (int len = 2; len <= n; len <<= 1) {
    const double angle = -2.0 * kPi / len;
    const std::complex<double> step(std::cos(angle), std::sin(angle));
    for (int i = 0; i < n; i += len) {
      std::complex<double> twiddle(1.0, 0.0);
      for (int k = 0; k < len / 2; ++k) {
        const std::complex<double> even = a[i + k];
        const std::complex<double> odd = a[i + k + len / 2] * twiddle;
        a[i + k] = even + odd;
        a[i + k + len / 2] = even - odd;
        twiddle *= step;
      }
    }
  }
}

}  // namespace

Features ComputeFeaturesCpu(const std::vector<int16_t>& pcm,
                            const FeatureConfig& config,
                            const FeatureTables& tables) {
  const int num_samples = static_cast<int>(pcm.size());
  const int num_bins = config.NumBins();
  const float kScale = 1.0f / 32768.0f;

  Features out;
  out.num_frames = config.NumFrames(num_samples);
  out.log_mel.assign(static_cast<size_t>(out.num_frames) * config.n_mels, 0);
  out.mfcc.assign(static_cast<size_t>(out.num_frames) * config.n_mfcc, 0);

  std::vector<std::complex<double>> spectrum(config.n_fft);
  std::vector<double> power(num_bins);
  for (int f = 0; f < out.num_frames; ++f) {
    // 1. Pre-emphasis + Hann window + zero padding to n_fft.
    const int frame_start = f * config.hop_length;
    for (int i = 0; i < config.n_fft; ++i) {
      float value = 0.0f;
      const int j = frame_start + i;
      if (i < config.win_length && j < num_samples) {
        const float current = pcm[j] * kScale;
        const float previous = j > 0 ? pcm[j - 1] * kScale : current;
        value = (current - config.preemphasis * previous) * tables.window[i];
      }
      spectrum[i] = std::complex<double>(value, 0.0);
    }

    // 2. FFT and power spectrum (only the non-redundant half).
    Fft(&spectrum);
    for (int k = 0; k < num_bins; ++k) power[k] = std::norm(spectrum[k]);

    // 3. Mel filterbank + log.
    float* log_mel = &out.log_mel[static_cast<size_t>(f) * config.n_mels];
    for (int m = 0; m < config.n_mels; ++m) {
      double energy = 0.0;
      for (int b = 0; b < tables.mel.length[m]; ++b) {
        energy += tables.mel.weights[tables.mel.offset[m] + b] *
                  power[tables.mel.start[m] + b];
      }
      log_mel[m] = std::log(std::max(static_cast<float>(energy), kLogFloor));
    }

    // 4. DCT-II -> MFCC.
    float* mfcc = &out.mfcc[static_cast<size_t>(f) * config.n_mfcc];
    for (int k = 0; k < config.n_mfcc; ++k) {
      double sum = 0.0;
      for (int m = 0; m < config.n_mels; ++m) {
        sum += tables.dct[static_cast<size_t>(k) * config.n_mels + m] *
               log_mel[m];
      }
      mfcc[k] = static_cast<float>(sum);
    }
  }

  // 5. Optional per-utterance cepstral mean/variance normalization.
  if (config.apply_cmvn) ApplyCmvn(out.num_frames, config.n_mfcc, &out.mfcc);
  return out;
}

void ApplyCmvn(int num_frames, int num_coeffs, std::vector<float>* matrix) {
  if (num_frames <= 0) return;
  std::vector<float>& x = *matrix;
  for (int c = 0; c < num_coeffs; ++c) {
    double mean = 0.0;
    for (int f = 0; f < num_frames; ++f) mean += x[f * num_coeffs + c];
    mean /= num_frames;
    double variance = 0.0;
    for (int f = 0; f < num_frames; ++f) {
      const double d = x[f * num_coeffs + c] - mean;
      variance += d * d;
    }
    variance /= num_frames;
    const double inv_std = 1.0 / std::sqrt(variance + kCmvnEpsilon);
    for (int f = 0; f < num_frames; ++f) {
      float& value = x[f * num_coeffs + c];
      value = static_cast<float>((value - mean) * inv_std);
    }
  }
}

float MaxAbsDifference(const std::vector<float>& a,
                       const std::vector<float>& b) {
  float max_diff = 0.0f;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
  }
  return max_diff;
}

}  // namespace audio_features
