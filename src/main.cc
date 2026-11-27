// Copyright 2026 GPU Specialization Capstone.
//
// audio_features: batched GPU extraction of log-mel spectrograms and MFCCs.
//
// One run loads every WAV file in a directory, extracts features for all of
// them on the GPU in a single pass, checks a subset against the CPU
// reference, optionally times the CPU on all of them, and writes:
//   <output_dir>/features/<name>.logmel.npy, <name>.mfcc.npy
//   <output_dir>/per_file_summary.csv   one row per input file
//   <timing_csv>                        one appended row per run

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "cli.h"
#include "cpu_features.h"
#include "feature_config.h"
#include "gpu_features.h"
#include "npy_writer.h"
#include "wav_io.h"

namespace audio_features {
namespace {

// float32 cuFFT vs. double CPU FFT agree to ~1e-5 in loud bands, but the log
// stretches tiny absolute differences in near-silent bands (e.g. low bands
// after pre-emphasis of a pure tone), hence the loose bounds.
constexpr float kLogMelTolerance = 0.2f;
constexpr float kMfccTolerance = 0.2f;
constexpr int kWarmupFiles = 8;

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

std::string Timestamp() {
  const std::time_t now = std::time(nullptr);
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%S",
                std::localtime(&now));
  return buffer;
}

// Loads up to max_files WAVs, skipping ones that are unreadable, empty or at
// the wrong sample rate (each skip is reported).
std::vector<Utterance> LoadUtterances(const CliOptions& options) {
  std::vector<std::string> paths = ListWavFiles(options.input_dir);
  if (options.max_files > 0 &&
      static_cast<int>(paths.size()) > options.max_files) {
    paths.resize(options.max_files);
  }
  std::vector<Utterance> utterances;
  utterances.reserve(paths.size());
  for (const std::string& path : paths) {
    Utterance utt;
    std::string error;
    if (!ReadWav(path, &utt, &error)) {
      std::printf("  skip %s: %s\n", path.c_str(), error.c_str());
    } else if (utt.sample_rate != options.features.sample_rate) {
      std::printf("  skip %s: sample rate %d, expected %d\n", path.c_str(),
                  utt.sample_rate, options.features.sample_rate);
    } else if (utt.pcm.empty()) {
      std::printf("  skip %s: no samples\n", path.c_str());
    } else {
      utterances.push_back(std::move(utt));
    }
  }
  return utterances;
}

double Mean(const std::vector<float>& values) {
  if (values.empty()) return 0.0;
  double sum = 0.0;
  for (float v : values) sum += v;
  return sum / values.size();
}

void AppendTimingRow(const std::string& path, const std::string& row) {
  const bool exists = std::filesystem::exists(path);
  std::ofstream file(path, std::ios::app);
  if (!exists) {
    file << "timestamp,label,device,num_files,audio_seconds,total_frames,"
            "streams,batch_frames,num_batches,gpu_wall_ms,h2d_ms,frame_ms,"
            "fft_ms,mel_mfcc_ms,cmvn_ms,d2h_ms,gpu_files_per_s,"
            "gpu_realtime_factor,cpu_ms,speedup,verified_files,"
            "max_logmel_err,max_mfcc_err,verify_pass\n";
  }
  file << row << "\n";
}

int Run(const CliOptions& options) {
  const FeatureConfig& config = options.features;
  std::printf("=== GPU audio feature extraction ===\n");
  std::printf("Device       : %s\n",
              GpuFeatureExtractor::DeviceSummary().c_str());
  std::printf("Input        : %s\n", options.input_dir.c_str());
  std::printf("Features     : %d Hz, n_fft=%d, win=%d, hop=%d, %d mels, "
              "%d MFCC, CMVN=%s\n",
              config.sample_rate, config.n_fft, config.win_length,
              config.hop_length, config.n_mels, config.n_mfcc,
              config.apply_cmvn ? "on" : "off");

  // ---- Load audio --------------------------------------------------------
  const Clock::time_point load_start = Clock::now();
  const std::vector<Utterance> utterances = LoadUtterances(options);
  if (utterances.empty()) {
    std::fprintf(stderr, "No usable .wav files in %s (missing directory?)\n",
                 options.input_dir.c_str());
    return 1;
  }
  size_t total_samples = 0;
  int total_frames = 0;
  int max_frames = 0;
  for (const Utterance& utt : utterances) {
    total_samples += utt.pcm.size();
    const int frames = config.NumFrames(static_cast<int>(utt.pcm.size()));
    total_frames += frames;
    max_frames = std::max(max_frames, frames);
  }
  const double audio_seconds =
      static_cast<double>(total_samples) / config.sample_rate;
  std::printf("Loaded       : %zu files, %.1f s of audio, %d frames "
              "(%.0f ms disk read)\n",
              utterances.size(), audio_seconds, total_frames,
              MsSince(load_start));

  // ---- GPU ---------------------------------------------------------------
  const FeatureTables tables = BuildFeatureTables(config);
  const int batch_frames = std::max(options.batch_frames, max_frames);
  if (batch_frames != options.batch_frames) {
    std::printf("Note         : --batch_frames raised to %d to fit the "
                "longest file\n", batch_frames);
  }
  GpuFeatureExtractor extractor(config, tables, options.num_streams,
                                batch_frames);

  // Warm-up: the first cuFFT call and first kernel launches pay one-time
  // module-loading costs that would otherwise distort the timing.
  {
    const size_t count = std::min<size_t>(kWarmupFiles, utterances.size());
    const std::vector<Utterance> warmup(utterances.begin(),
                                        utterances.begin() + count);
    std::vector<Features> ignored;
    extractor.Run(warmup, &ignored);
  }

  std::vector<Features> gpu_features;
  const GpuRunStats stats = extractor.Run(utterances, &gpu_features);
  const double files_per_s = utterances.size() / (stats.wall_ms / 1000.0);
  const double realtime_factor = audio_seconds / (stats.wall_ms / 1000.0);
  std::printf("GPU          : %.2f ms for %zu files in %d batches on %d "
              "streams -> %.0f files/s, %.0fx real time\n",
              stats.wall_ms, utterances.size(), stats.num_batches,
              options.num_streams, files_per_s, realtime_factor);
  const GpuStageTimes& s = stats.stages;
  std::printf("GPU stages   : H2D %.2f | frame %.2f | cuFFT %.2f | "
              "mel+log+DCT %.2f | CMVN %.2f | D2H %.2f  (ms, summed over "
              "batches)\n",
              s.h2d_ms, s.frame_ms, s.fft_ms, s.mel_mfcc_ms, s.cmvn_ms,
              s.d2h_ms);

  // ---- CPU baseline and verification ------------------------------------
  const int num_files = static_cast<int>(utterances.size());
  const int verify_count = options.verify_count < 0
                               ? num_files
                               : std::min(options.verify_count, num_files);
  const int cpu_count = options.cpu_baseline ? num_files : verify_count;
  std::vector<float> logmel_error(num_files, -1.0f);
  std::vector<float> mfcc_error(num_files, -1.0f);
  float max_logmel_error = 0.0f;
  float max_mfcc_error = 0.0f;
  double cpu_ms = 0.0;
  for (int i = 0; i < cpu_count; ++i) {
    const Clock::time_point cpu_start = Clock::now();
    const Features cpu = ComputeFeaturesCpu(utterances[i].pcm, config, tables);
    cpu_ms += MsSince(cpu_start);
    if (i < verify_count) {
      logmel_error[i] = MaxAbsDifference(cpu.log_mel, gpu_features[i].log_mel);
      mfcc_error[i] = MaxAbsDifference(cpu.mfcc, gpu_features[i].mfcc);
      max_logmel_error = std::max(max_logmel_error, logmel_error[i]);
      max_mfcc_error = std::max(max_mfcc_error, mfcc_error[i]);
    }
  }
  const bool verify_pass = max_logmel_error <= kLogMelTolerance &&
                           max_mfcc_error <= kMfccTolerance;
  if (verify_count > 0) {
    std::printf("Verify       : %d files vs CPU, max |err| log-mel %.2e, "
                "MFCC %.2e -> %s\n",
                verify_count, max_logmel_error, max_mfcc_error,
                verify_pass ? "PASS" : "FAIL");
  }
  double speedup = 0.0;
  if (options.cpu_baseline) {
    speedup = cpu_ms / stats.wall_ms;
    std::printf("CPU baseline : %.2f ms single-threaded -> GPU speedup "
                "%.1fx (end to end, including transfers)\n",
                cpu_ms, speedup);
  }

  // ---- Outputs -----------------------------------------------------------
  const std::filesystem::path out_dir(options.output_dir);
  std::filesystem::create_directories(out_dir / "features");
  const int save_count = options.save_count < 0
                             ? num_files
                             : std::min(options.save_count, num_files);
  for (int i = 0; i < save_count; ++i) {
    const std::filesystem::path base = out_dir / "features" /
                                       utterances[i].name;
    const Features& f = gpu_features[i];
    const bool ok =
        WriteNpyMatrix(base.string() + ".logmel.npy", f.num_frames,
                       config.n_mels, f.log_mel) &&
        WriteNpyMatrix(base.string() + ".mfcc.npy", f.num_frames,
                       config.n_mfcc, f.mfcc);
    if (!ok) {
      std::fprintf(stderr, "Failed to write %s\n", base.string().c_str());
    }
  }

  std::ofstream summary(out_dir / "per_file_summary.csv");
  summary << "index,name,num_samples,duration_s,num_frames,batch,stream,"
             "logmel_mean,logmel_max_err,mfcc_max_err\n";
  for (int i = 0; i < num_files; ++i) {
    char row[512];
    std::snprintf(row, sizeof(row), "%d,%s,%zu,%.3f,%d,%d,%d,%.4f,", i,
                  utterances[i].name.c_str(), utterances[i].pcm.size(),
                  static_cast<double>(utterances[i].pcm.size()) /
                      config.sample_rate,
                  gpu_features[i].num_frames, stats.batch_of_utterance[i],
                  stats.stream_of_utterance[i],
                  Mean(gpu_features[i].log_mel));
    summary << row;
    if (logmel_error[i] >= 0.0f) {
      summary << logmel_error[i] << "," << mfcc_error[i];
    } else {
      summary << ",";
    }
    summary << "\n";
  }

  char timing[1024];
  std::snprintf(
      timing, sizeof(timing),
      "%s,%s,\"%s\",%d,%.2f,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,"
      "%.1f,%.1f,%.3f,%.2f,%d,%.3e,%.3e,%s",
      Timestamp().c_str(), options.run_label.c_str(),
      GpuFeatureExtractor::DeviceSummary().c_str(), num_files, audio_seconds,
      total_frames, options.num_streams, batch_frames, stats.num_batches,
      stats.wall_ms, s.h2d_ms, s.frame_ms, s.fft_ms, s.mel_mfcc_ms, s.cmvn_ms,
      s.d2h_ms, files_per_s, realtime_factor,
      options.cpu_baseline ? cpu_ms : 0.0, speedup, verify_count,
      max_logmel_error, max_mfcc_error,
      verify_count == 0 ? "n/a" : (verify_pass ? "PASS" : "FAIL"));
  AppendTimingRow(options.timing_csv, timing);

  std::printf("Outputs      : %d feature files in %s, per-file CSV, timing "
              "row in %s\n",
              save_count, (out_dir / "features").string().c_str(),
              options.timing_csv.c_str());
  return verify_pass ? 0 : 2;
}

}  // namespace
}  // namespace audio_features

int main(int argc, char** argv) {
  audio_features::CliOptions options;
  std::string error;
  if (!audio_features::ParseCommandLine(argc, argv, &options, &error)) {
    std::fprintf(stderr, "Error: %s\n\n%s", error.c_str(),
                 audio_features::UsageText().c_str());
    return 1;
  }
  if (options.show_help) {
    std::printf("%s", audio_features::UsageText().c_str());
    return 0;
  }
  return audio_features::Run(options);
}
