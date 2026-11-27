// Copyright 2026 GPU Specialization Capstone.
//
// Error-checking macros for CUDA runtime and cuFFT calls. A failed call
// prints the file, line and error text, then exits: a feature pipeline that
// silently produces garbage is worse than one that stops.

#ifndef AUDIO_FEATURES_SRC_CUDA_CHECK_CUH_
#define AUDIO_FEATURES_SRC_CUDA_CHECK_CUH_

#include <cuda_runtime.h>
#include <cufft.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                               \
  do {                                                                 \
    const cudaError_t cuda_status_ = (call);                           \
    if (cuda_status_ != cudaSuccess) {                                 \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call,      \
                   __FILE__, __LINE__, cudaGetErrorString(cuda_status_)); \
      std::exit(EXIT_FAILURE);                                         \
    }                                                                  \
  } while (0)

#define CUFFT_CHECK(call)                                              \
  do {                                                                 \
    const cufftResult cufft_status_ = (call);                          \
    if (cufft_status_ != CUFFT_SUCCESS) {                              \
      std::fprintf(stderr, "cuFFT error %d from %s at %s:%d\n",        \
                   static_cast<int>(cufft_status_), #call, __FILE__,   \
                   __LINE__);                                          \
      std::exit(EXIT_FAILURE);                                         \
    }                                                                  \
  } while (0)

// Checks for errors from the most recent kernel launch.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

#endif  // AUDIO_FEATURES_SRC_CUDA_CHECK_CUH_
