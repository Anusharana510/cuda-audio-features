// Copyright 2026 GPU Specialization Capstone.
//
// Writes float32 matrices in NumPy's .npy format so the Python plotting
// scripts (and anyone training a model on the features) can load them with
// numpy.load().

#ifndef AUDIO_FEATURES_SRC_NPY_WRITER_H_
#define AUDIO_FEATURES_SRC_NPY_WRITER_H_

#include <string>
#include <vector>

namespace audio_features {

// Writes a row-major [rows][cols] float32 matrix. Returns false on I/O
// failure.
bool WriteNpyMatrix(const std::string& path, int rows, int cols,
                    const std::vector<float>& data);

}  // namespace audio_features

#endif  // AUDIO_FEATURES_SRC_NPY_WRITER_H_
