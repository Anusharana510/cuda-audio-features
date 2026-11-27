// Copyright 2026 GPU Specialization Capstone.

#include "npy_writer.h"

#include <cstdint>
#include <fstream>

namespace audio_features {

bool WriteNpyMatrix(const std::string& path, int rows, int cols,
                    const std::vector<float>& data) {
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                       std::to_string(rows) + ", " + std::to_string(cols) +
                       "), }";
  // Magic (6) + version (2) + length (2) + header must be a multiple of 64,
  // and the header ends with a newline.
  constexpr size_t kPreamble = 10;
  while ((kPreamble + header.size() + 1) % 64 != 0) header += ' ';
  header += '\n';

  std::ofstream file(path, std::ios::binary);
  if (!file) return false;
  const char magic[] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
  file.write(magic, sizeof(magic));
  const uint16_t header_length = static_cast<uint16_t>(header.size());
  const char length_bytes[] = {static_cast<char>(header_length & 0xff),
                               static_cast<char>(header_length >> 8)};
  file.write(length_bytes, sizeof(length_bytes));
  file.write(header.data(), static_cast<std::streamsize>(header.size()));
  file.write(reinterpret_cast<const char*>(data.data()),
             static_cast<std::streamsize>(data.size() * sizeof(float)));
  return static_cast<bool>(file);
}

}  // namespace audio_features
