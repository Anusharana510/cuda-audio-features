// Copyright 2026 GPU Specialization Capstone.
//
// Single-threaded CPU reference implementation. It serves two purposes:
// checking the GPU output for correctness and providing a baseline for the
// speedup measurement. It follows exactly the same steps as the GPU kernels
// but uses a double-precision radix-2 FFT.

#ifndef AUDIO_FEATURES_SRC_CPU_FEATURES_H_
#define AUDIO_FEATURES_SRC_CPU_FEATURES_H_

#include <cstdint>
#include <vector>

#include "feature_config.h"

namespace audio_features {

// Computes log-mel energies and MFCCs (optionally CMVN-normalized) for one
// mono 16-bit signal.
Features ComputeFeaturesCpu(const std::vector<int16_t>& pcm,
                            const FeatureConfig& config,
                            const FeatureTables& tables);

// Normalizes each of the num_coeffs columns of a [num_frames][num_coeffs]
// matrix to zero mean and unit variance, in place.
void ApplyCmvn(int num_frames, int num_coeffs, std::vector<float>* matrix);

// Largest absolute element-wise difference; the inputs must match in size.
float MaxAbsDifference(const std::vector<float>& a,
                       const std::vector<float>& b);

}  // namespace audio_features

#endif  // AUDIO_FEATURES_SRC_CPU_FEATURES_H_
