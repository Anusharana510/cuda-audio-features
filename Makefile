# Build file for the GPU audio feature extractor.
#
#   make            build bin/audio_features (needs nvcc + cuFFT)
#   make test       CPU-only check: C++ reference vs. NumPy (no GPU needed)
#   make data       generate the synthetic WAV dataset
#   make run        full pipeline (build, data, GPU runs, plots) via run.sh
#   make lint       Google C++ style check (needs `pip install cpplint`)
#   make clean      remove build outputs
#
# The default targets cover Turing (T4) through Ada (L4) and embed PTX so
# newer GPUs (H100, Blackwell) JIT-compile it. For an older card or to build
# only for the GPU in this machine: `make GENCODE=-arch=native`.

NVCC     ?= nvcc
CXX      ?= g++
PYTHON   ?= python3
GENCODE  ?= -gencode arch=compute_75,code=sm_75 \
            -gencode arch=compute_80,code=sm_80 \
            -gencode arch=compute_86,code=sm_86 \
            -gencode arch=compute_89,code=sm_89 \
            -gencode arch=compute_89,code=compute_89

SRC_DIR   := src
BUILD_DIR := build
BIN_DIR   := bin
TARGET    := $(BIN_DIR)/audio_features
CPU_TOOL  := $(BIN_DIR)/cpu_dump

NVCCFLAGS := -O3 -std=c++17 -I$(SRC_DIR) $(GENCODE) -lineinfo \
             -Xcompiler -Wall,-Wextra
CXXFLAGS  := -O3 -std=c++17 -I$(SRC_DIR) -Wall -Wextra
LDLIBS    := -lcufft

CPU_SRCS := feature_config.cc wav_io.cc cpu_features.cc npy_writer.cc
GPU_SRCS := $(CPU_SRCS) cli.cc main.cc kernels.cu gpu_features.cu
GPU_OBJS := $(patsubst %,$(BUILD_DIR)/%.o,$(GPU_SRCS))
HEADERS  := $(wildcard $(SRC_DIR)/*.h $(SRC_DIR)/*.cuh)

.PHONY: all test data run lint clean

all: $(TARGET)

$(TARGET): $(GPU_OBJS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(LDLIBS)

# nvcc compiles both .cu and .cc files so the whole binary uses one toolchain.
$(BUILD_DIR)/%.o: $(SRC_DIR)/% $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -x $(if $(filter %.cu,$<),cu,c++) -c $< -o $@

# The CPU-only checker is built with the plain host compiler.
$(CPU_TOOL): tests/cpu_dump.cc $(addprefix $(SRC_DIR)/,$(CPU_SRCS)) \
             $(HEADERS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -o $@ tests/cpu_dump.cc \
	    $(addprefix $(SRC_DIR)/,$(CPU_SRCS))

test: $(CPU_TOOL)
	$(PYTHON) scripts/generate_signals.py --out data/test_clips --count 24 \
	    --seed 7
	./$(CPU_TOOL) data/test_clips $(BUILD_DIR)/test_features
	$(PYTHON) scripts/numpy_reference.py --wav_dir data/test_clips \
	    --features_dir $(BUILD_DIR)/test_features

data:
	$(PYTHON) scripts/generate_signals.py --out data/synthetic --count 1000

run:
	./run.sh

lint:
	cpplint --recursive --extensions=cc,h,cu,cuh src tests

$(BUILD_DIR) $(BIN_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)
