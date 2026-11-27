// Copyright 2026 GPU Specialization Capstone.

#include "cli.h"

#include <cerrno>
#include <cstdlib>
#include <functional>
#include <map>

namespace audio_features {
namespace {

bool ParseInt(const std::string& text, int* value) {
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(text.c_str(), &end, 10);  // NOLINT
  if (errno != 0 || end == text.c_str() || *end != '\0') return false;
  *value = static_cast<int>(parsed);
  return true;
}

bool ParseFloat(const std::string& text, float* value) {
  char* end = nullptr;
  errno = 0;
  const float parsed = std::strtof(text.c_str(), &end);
  if (errno != 0 || end == text.c_str() || *end != '\0') return false;
  *value = parsed;
  return true;
}

}  // namespace

std::string UsageText() {
  return R"(Usage: audio_features --input_dir DIR [options]

Batched GPU extraction of log-mel spectrograms and MFCCs from WAV files.

Input / output:
  --input_dir DIR       Directory of .wav files (required).
  --output_dir DIR      Where results are written (default: output).
  --max_files N         Process only the first N files (default: all).
  --save N              Save .npy features for the first N files;
                        -1 saves all (default: 16).
  --timing_csv FILE     Append a timing row here
                        (default: <output_dir>/timing.csv).
  --label TEXT          Label stored in the timing row (default: default).

GPU execution:
  --streams N           CUDA streams / in-flight batches (default: 4).
  --batch_frames N      Frames packed into one batch (default: 8192).

Checking and benchmarking:
  --verify N            Compare GPU vs CPU on the first N files;
                        -1 = all, 0 = off (default: 64).
  --cpu_baseline        Time the CPU reference on every file to report
                        a speedup.

Feature parameters:
  --sample_rate HZ      Expected sample rate (default: 16000).
  --n_fft N             FFT size, power of two (default: 512).
  --win_length N        Window length in samples (default: 400).
  --hop_length N        Hop between frames in samples (default: 160).
  --n_mels N            Mel bands (default: 40).
  --n_mfcc N            Cepstral coefficients (default: 13).
  --f_min HZ            Lowest mel filter edge (default: 20).
  --f_max HZ            Highest mel filter edge, 0 = Nyquist (default: 0).
  --preemphasis A       Pre-emphasis coefficient (default: 0.97).
  --no_cmvn             Skip per-utterance mean/variance normalization.

  --help                Show this message.
)";
}

bool ParseCommandLine(int argc, char** argv, CliOptions* options,
                      std::string* error) {
  FeatureConfig& f = options->features;
  using Setter = std::function<bool(const std::string&)>;
  const std::map<std::string, Setter> value_flags = {
      {"input_dir", [&](const std::string& v) {
         options->input_dir = v;
         return true;
       }},
      {"output_dir", [&](const std::string& v) {
         options->output_dir = v;
         return true;
       }},
      {"timing_csv", [&](const std::string& v) {
         options->timing_csv = v;
         return true;
       }},
      {"label", [&](const std::string& v) {
         options->run_label = v;
         return true;
       }},
      {"max_files", [&](const std::string& v) {
         return ParseInt(v, &options->max_files);
       }},
      {"streams", [&](const std::string& v) {
         return ParseInt(v, &options->num_streams);
       }},
      {"batch_frames", [&](const std::string& v) {
         return ParseInt(v, &options->batch_frames);
       }},
      {"verify", [&](const std::string& v) {
         return ParseInt(v, &options->verify_count);
       }},
      {"save", [&](const std::string& v) {
         return ParseInt(v, &options->save_count);
       }},
      {"sample_rate", [&](const std::string& v) {
         return ParseInt(v, &f.sample_rate);
       }},
      {"n_fft", [&](const std::string& v) { return ParseInt(v, &f.n_fft); }},
      {"win_length", [&](const std::string& v) {
         return ParseInt(v, &f.win_length);
       }},
      {"hop_length", [&](const std::string& v) {
         return ParseInt(v, &f.hop_length);
       }},
      {"n_mels", [&](const std::string& v) { return ParseInt(v, &f.n_mels); }},
      {"n_mfcc", [&](const std::string& v) { return ParseInt(v, &f.n_mfcc); }},
      {"f_min", [&](const std::string& v) { return ParseFloat(v, &f.f_min); }},
      {"f_max", [&](const std::string& v) { return ParseFloat(v, &f.f_max); }},
      {"preemphasis", [&](const std::string& v) {
         return ParseFloat(v, &f.preemphasis);
       }},
  };

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg.rfind("--", 0) != 0) {
      *error = "unexpected argument: " + arg;
      return false;
    }
    arg = arg.substr(2);
    std::string value;
    bool has_value = false;
    const size_t equals = arg.find('=');
    if (equals != std::string::npos) {
      value = arg.substr(equals + 1);
      arg = arg.substr(0, equals);
      has_value = true;
    }

    if (arg == "help") {
      options->show_help = true;
      return true;
    }
    if (arg == "cpu_baseline" || arg == "no_cmvn") {
      if (has_value) {
        *error = "--" + arg + " does not take a value";
        return false;
      }
      if (arg == "cpu_baseline") options->cpu_baseline = true;
      if (arg == "no_cmvn") f.apply_cmvn = false;
      continue;
    }

    const auto flag = value_flags.find(arg);
    if (flag == value_flags.end()) {
      *error = "unknown flag: --" + arg;
      return false;
    }
    if (!has_value) {
      if (i + 1 >= argc) {
        *error = "missing value for --" + arg;
        return false;
      }
      value = argv[++i];
    }
    if (!flag->second(value)) {
      *error = "bad value for --" + arg + ": " + value;
      return false;
    }
  }

  if (options->input_dir.empty()) {
    *error = "--input_dir is required";
    return false;
  }
  if (options->num_streams < 1 || options->num_streams > 32) {
    *error = "--streams must be in [1, 32]";
    return false;
  }
  if (options->batch_frames < 1) {
    *error = "--batch_frames must be positive";
    return false;
  }
  if (options->timing_csv.empty()) {
    options->timing_csv = options->output_dir + "/timing.csv";
  }
  *error = f.Validate();
  return error->empty();
}

}  // namespace audio_features
