// Copyright 2026 GPU Specialization Capstone.
//
// CPU-only helper used by `make test`: runs the C++ reference implementation
// on every WAV in a directory and writes .npy features in the same layout as
// the GPU binary. scripts/numpy_reference.py then checks them against an
// independent NumPy implementation. Needs no GPU, so it also runs on a
// laptop.
//
// Usage: cpu_dump INPUT_DIR OUTPUT_DIR [--no_cmvn]

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#include "cpu_features.h"
#include "feature_config.h"
#include "npy_writer.h"
#include "wav_io.h"

int main(int argc, char** argv) {
  using audio_features::FeatureConfig;
  if (argc < 3) {
    std::fprintf(stderr, "Usage: %s INPUT_DIR OUTPUT_DIR [--no_cmvn]\n",
                 argv[0]);
    return 1;
  }
  FeatureConfig config;
  if (argc > 3 && std::strcmp(argv[3], "--no_cmvn") == 0) {
    config.apply_cmvn = false;
  }
  const audio_features::FeatureTables tables =
      audio_features::BuildFeatureTables(config);
  std::filesystem::create_directories(argv[2]);

  int written = 0;
  for (const std::string& path : audio_features::ListWavFiles(argv[1])) {
    audio_features::Utterance utt;
    std::string error;
    if (!audio_features::ReadWav(path, &utt, &error) ||
        utt.sample_rate != config.sample_rate || utt.pcm.empty()) {
      std::fprintf(stderr, "skip %s %s\n", path.c_str(), error.c_str());
      continue;
    }
    const audio_features::Features f =
        audio_features::ComputeFeaturesCpu(utt.pcm, config, tables);
    const std::string base =
        (std::filesystem::path(argv[2]) / utt.name).string();
    audio_features::WriteNpyMatrix(base + ".logmel.npy", f.num_frames,
                                   config.n_mels, f.log_mel);
    audio_features::WriteNpyMatrix(base + ".mfcc.npy", f.num_frames,
                                   config.n_mfcc, f.mfcc);
    ++written;
  }
  std::printf("cpu_dump: wrote features for %d files to %s\n", written,
              argv[2]);
  return written > 0 ? 0 : 1;
}
