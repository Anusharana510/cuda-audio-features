// Copyright 2026 GPU Specialization Capstone.

#include "wav_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace audio_features {
namespace {

constexpr uint16_t kFormatPcm = 1;
constexpr uint16_t kFormatFloat = 3;
constexpr uint16_t kFormatExtensible = 0xFFFE;

uint16_t ReadU16(const unsigned char* p) {
  return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

uint32_t ReadU32(const unsigned char* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

// Decodes one sample to the range [-1, 1).
double DecodeSample(const unsigned char* p, uint16_t format, int bits) {
  if (format == kFormatFloat) {
    float value;
    std::memcpy(&value, p, sizeof(value));
    return value;
  }
  switch (bits) {
    case 8:
      return (static_cast<int>(p[0]) - 128) / 128.0;
    case 16:
      return static_cast<int16_t>(ReadU16(p)) / 32768.0;
    case 24: {
      int32_t value = p[0] | (p[1] << 8) | (p[2] << 16);
      if (value & 0x800000) value -= 0x1000000;
      return value / 8388608.0;
    }
    default:  // 32-bit PCM.
      return static_cast<int32_t>(ReadU32(p)) / 2147483648.0;
  }
}

}  // namespace

bool ReadWav(const std::string& path, Utterance* utterance,
             std::string* error) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    *error = "cannot open file";
    return false;
  }
  const std::vector<unsigned char> bytes(
      (std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
      std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
    *error = "not a RIFF/WAVE file";
    return false;
  }

  uint16_t format = 0;
  int channels = 0;
  int sample_rate = 0;
  int bits = 0;
  const unsigned char* data = nullptr;
  size_t data_size = 0;

  size_t pos = 12;
  while (pos + 8 <= bytes.size()) {
    const unsigned char* chunk = bytes.data() + pos;
    const size_t chunk_size = ReadU32(chunk + 4);
    const size_t body = pos + 8;
    const size_t available = std::min(chunk_size, bytes.size() - body);
    if (std::memcmp(chunk, "fmt ", 4) == 0 && available >= 16) {
      format = ReadU16(chunk + 8);
      channels = ReadU16(chunk + 10);
      sample_rate = static_cast<int>(ReadU32(chunk + 12));
      bits = ReadU16(chunk + 22);
      if (format == kFormatExtensible && available >= 26) {
        // The first two bytes of the sub-format GUID hold the real format.
        format = ReadU16(chunk + 32);
      }
    } else if (std::memcmp(chunk, "data", 4) == 0) {
      data = chunk + 8;
      data_size = available;
    }
    pos = body + chunk_size + (chunk_size & 1);  // Chunks are word aligned.
  }

  const bool pcm_ok = format == kFormatPcm &&
                      (bits == 8 || bits == 16 || bits == 24 || bits == 32);
  const bool float_ok = format == kFormatFloat && bits == 32;
  if (!pcm_ok && !float_ok) {
    *error = "unsupported encoding (need PCM 8/16/24/32-bit or float32)";
    return false;
  }
  if (channels <= 0 || sample_rate <= 0 || data == nullptr) {
    *error = "missing fmt or data chunk";
    return false;
  }

  const int bytes_per_sample = bits / 8;
  const size_t frame_bytes = static_cast<size_t>(bytes_per_sample) * channels;
  const size_t num_samples = data_size / frame_bytes;
  utterance->name = std::filesystem::path(path).stem().string();
  utterance->sample_rate = sample_rate;
  utterance->pcm.resize(num_samples);
  for (size_t i = 0; i < num_samples; ++i) {
    double sum = 0.0;
    for (int c = 0; c < channels; ++c) {
      sum += DecodeSample(data + i * frame_bytes + c * bytes_per_sample,
                          format, bits);
    }
    const double scaled = std::round(sum / channels * 32768.0);
    utterance->pcm[i] =
        static_cast<int16_t>(std::clamp(scaled, -32768.0, 32767.0));
  }
  return true;
}

std::vector<std::string> ListWavFiles(const std::string& directory) {
  std::vector<std::string> files;
  // Non-throwing overload: a missing directory yields an empty list, which
  // the caller reports, instead of an uncaught filesystem_error.
  std::error_code error;
  std::filesystem::directory_iterator it(directory, error);
  if (error) return files;
  for (const auto& entry : it) {
    if (!entry.is_regular_file()) continue;
    std::string extension = entry.path().extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (extension == ".wav") files.push_back(entry.path().string());
  }
  std::sort(files.begin(), files.end());
  return files;
}

}  // namespace audio_features
