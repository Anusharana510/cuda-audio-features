// Copyright 2026 GPU Specialization Capstone.
//
// Command-line parsing for the audio_features binary. Flags use the
// --name=value or --name value form; run with --help for the full list.

#ifndef AUDIO_FEATURES_SRC_CLI_H_
#define AUDIO_FEATURES_SRC_CLI_H_

#include <string>

#include "feature_config.h"

namespace audio_features {

struct CliOptions {
  std::string input_dir;
  std::string output_dir = "output";
  std::string timing_csv;      // Defaults to <output_dir>/timing.csv.
  std::string run_label = "default";
  int max_files = 0;           // 0 = all files in input_dir.
  int num_streams = 4;
  int batch_frames = 8192;
  int verify_count = 64;       // Files checked against the CPU; -1 = all.
  bool cpu_baseline = false;   // Time the CPU reference on every file.
  int save_count = 16;         // Files whose features are saved; -1 = all.
  bool show_help = false;
  FeatureConfig features;
};

// Parses argv into *options. Returns false and fills *error for bad input.
bool ParseCommandLine(int argc, char** argv, CliOptions* options,
                      std::string* error);

// Text printed for --help.
std::string UsageText();

}  // namespace audio_features

#endif  // AUDIO_FEATURES_SRC_CLI_H_
