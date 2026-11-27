// Copyright 2026 GPU Specialization Capstone.
//
// Minimal RIFF/WAVE reader. Audio is converted to mono 16-bit PCM, which is
// what the GPU pipeline transfers (half the PCIe traffic of float32).

#ifndef AUDIO_FEATURES_SRC_WAV_IO_H_
#define AUDIO_FEATURES_SRC_WAV_IO_H_

#include <cstdint>
#include <string>
#include <vector>

namespace audio_features {

struct Utterance {
  std::string name;          // File name without directory or extension.
  int sample_rate = 0;
  std::vector<int16_t> pcm;  // Mono samples.
};

// Reads a PCM (8/16/24/32-bit) or IEEE float (32-bit) WAV file. Multi-channel
// audio is averaged down to mono. Returns false and fills *error on failure.
bool ReadWav(const std::string& path, Utterance* utterance,
             std::string* error);

// Returns the .wav files (case-insensitive extension) directly inside
// directory, sorted by name so runs are reproducible. Returns an empty list
// if the directory does not exist or cannot be read.
std::vector<std::string> ListWavFiles(const std::string& directory);

}  // namespace audio_features

#endif  // AUDIO_FEATURES_SRC_WAV_IO_H_
