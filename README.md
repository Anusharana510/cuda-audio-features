# GPU Speech Front-End: Batched Log-Mel and MFCC Extraction with CUDA + cuFFT

GPU Specialization capstone project. The program turns a directory of
audio clips into speech-recognition features: **log-mel spectrograms** and
**MFCCs** (mel-frequency cepstral coefficients). It processes
**every clip in one run**. A typical run covers 1,000 synthetic clips (about 29
minutes of audio, about 170,000 frames) plus 3,000 real spoken-digit recordings.
The work runs as custom CUDA kernels, batched cuFFT and several CUDA streams.

```
 WAV files ──► pack many clips ──► H2D ──► frame + pre-emphasis ──► batched ──► power + mel ──► CMVN ──► D2H ──► .npy / CSV
 (int16)       into one pinned     copy    + Hann window            cuFFT R2C   + log + DCT     (per                  features
               batch buffer                (custom kernel)          (library)   (fused kernel)  utterance)
                     └──────────── N batches in flight on N CUDA streams (copies overlap kernels) ────────────┘
```

## Why this project

Every speech recognizer starts by converting raw audio into a time-frequency
representation such as log-mel energies or MFCCs. Training sets hold
thousands of hours of audio, so this front end is a real throughput
bottleneck. It is usually done on the CPU, one file at a time, before the
data reaches the GPU model.

The work is parallel at three levels:
* across **files**: they are independent;
* across **frames** inside a file: 100 frames per second, each independent;
* across **frequency bins and mel bands** inside a frame.

The challenge is that speech clips are *short*. A 1-second clip is only
about 100 frames, which is far too little work to keep a GPU busy. Most of
this project's design goes into hiding that problem with batching and
streams.

## Algorithm and kernels

| # | Stage | Implementation | GPU technique |
|---|---|---|---|
| 1 | Framing, pre-emphasis `y[n]=x[n]-0.97x[n-1]`, Hann window, zero-pad to `n_fft` | `FrameKernel` in [src/kernels.cu](src/kernels.cu) | One block per frame across *all* clips in the batch. A `frame → utterance` table and `UtteranceSegment` records let one launch cover dozens of files of different lengths. Threads stride over samples, so int16 loads and float stores are coalesced. |
| 2 | Real-to-complex FFT | `cufftPlanMany` / `cufftExecR2C` in [src/gpu_features.cu](src/gpu_features.cu) | One batched cuFFT call transforms thousands of frames at once. Each stream has its own plan because a plan owns a work area that two streams must not share. |
| 3 | Power spectrum → mel filterbank → log → DCT-II | `MelMfccKernel` (fused) | Block per frame. The power spectrum is staged in **shared memory**. Then **one warp per mel band**: lanes stride over the band's FFT bins and combine with `__shfl_down_sync` (no shared-memory reduction or `__syncthreads`). The log-mel vector stays in shared memory and the DCT uses the same warp-per-output pattern. Fusing the three steps avoids two DRAM round trips. |
| 4 | Per-utterance cepstral mean/variance normalization | `CmvnKernel` | Block per *utterance*, warp per coefficient. Two warp-shuffle reductions compute the mean and then the variance (two passes, which is more accurate in float32), then normalize in place. |

The mel filterbank is stored **sparsely**: each triangle keeps only its
non-zero run of bins (about 2 × 257 weights instead of a dense 40 × 257
matrix). All lookup tables (window, filterbank, DCT matrix) are built once
in [src/feature_config.cc](src/feature_config.cc) and shared by the CPU and
GPU code, so the two implementations use identical constants.

### Batching and concurrency

[src/gpu_features.cu](src/gpu_features.cu) owns *N stream slots*. Each slot
has its own `cudaStream_t`, **pinned** host buffers (`cudaMallocHost`, which
truly asynchronous DMA copies require), device buffers, CUDA events and a
cuFFT plan. The host:

1. **plans batches** by greedily packing consecutive clips until a batch
   holds `--batch_frames` frames (default 8192, about 80 one-second clips);
2. assigns batch *b* to slot *b mod N*;
3. waits for that slot's *previous* batch, copies its results out, packs the
   new batch into the slot's pinned buffer, and enqueues
   H2D → frame → cuFFT → mel/MFCC → CMVN → D2H on that slot's stream.

While the GPU works on slot A, the CPU packs slot B and the copy engine
moves slot C's data. CUDA events between the stages give a per-stage time
breakdown.

## Repository layout

```
src/
  main.cc            CLI program: load → GPU → verify → write outputs
  cli.{h,cc}         command-line parsing (--flag=value or --flag value)
  feature_config.*   parameters + window / mel filterbank / DCT tables
  wav_io.*           RIFF/WAVE reader (PCM 8/16/24/32-bit, float32, any channels)
  gpu_features.*     batched multi-stream GPU pipeline (host side)
  kernels.{cuh,cu}   the three custom CUDA kernels
  cpu_features.*     single-threaded CPU reference (double-precision FFT)
  npy_writer.*       writes NumPy .npy matrices
  cuda_check.cuh     CUDA_CHECK / CUFFT_CHECK error macros
tests/cpu_dump.cc    CPU-only feature dump used by `make test`
scripts/
  generate_signals.py   synthetic dataset: tones, chirps, vowels, words, noise, plucks
  fetch_fsdd.sh         downloads the Free Spoken Digit Dataset (real speech)
  numpy_reference.py    independent NumPy implementation used to check outputs
  plot_features.py      spectrogram mosaic, per-file plots, benchmark charts
Makefile, run.sh, colab_run.ipynb
output/              proof-of-execution artifacts (committed)
docs/                project description + presentation script
```

## Requirements

* NVIDIA GPU and CUDA Toolkit 11.0 or newer (`nvcc` and **cuFFT**, both part
  of the toolkit)
* `g++` with C++17 and GNU `make`
* Python 3 with `numpy` and `matplotlib` (for data generation, checking and
  plots)
* `git` (only to download the real-speech dataset)

This all works on **Google Colab** (Runtime → Change runtime type → T4
GPU) or the Coursera GPU lab. A laptop with no NVIDIA GPU can still run
`make test`, which checks the CPU reference against NumPy.

## Build and run

```bash
make                 # builds bin/audio_features
./run.sh             # full pipeline: data, all GPU runs, checks, plots, log
```

`run.sh` writes everything to `output/` and saves the full console log to
`output/logs/`. To run from Colab, open
[colab_run.ipynb](colab_run.ipynb) and run the cells in order.

Single runs with the CLI:

```bash
python3 scripts/generate_signals.py --out data/synthetic --count 1000

# All files, 4 streams, verify every file against the CPU, report speedup
./bin/audio_features --input_dir data/synthetic --output_dir output/synthetic \
    --streams 4 --verify -1 --cpu_baseline --save 24

# Real speech at 8 kHz (Free Spoken Digit Dataset)
bash scripts/fetch_fsdd.sh data/fsdd
./bin/audio_features --input_dir data/fsdd --output_dir output/fsdd \
    --sample_rate 8000 --n_fft 256 --win_length 200 --hop_length 80 --n_mels 26

./bin/audio_features --help     # all flags
```

| Flag | Default | Meaning |
|---|---|---|
| `--input_dir` | (required) | directory of `.wav` files |
| `--output_dir` | `output` | where features and CSVs go |
| `--streams` | 4 | CUDA streams / batches in flight |
| `--batch_frames` | 8192 | frames packed into one batch |
| `--verify N` | 64 | compare GPU vs CPU on the first N files (-1 = all) |
| `--cpu_baseline` | off | time the CPU reference on every file for a speedup figure |
| `--save N` | 16 | write `.npy` features for the first N files (-1 = all) |
| `--max_files N` | all | limit the number of input files |
| `--sample_rate`, `--n_fft`, `--win_length`, `--hop_length`, `--n_mels`, `--n_mfcc`, `--f_min`, `--f_max`, `--preemphasis`, `--no_cmvn` | 16000, 512, 400, 160, 40, 13, 20, Nyquist, 0.97, CMVN on | feature parameters |

Exit code: 0 on success, 1 on bad input, 2 if GPU and CPU results disagree.

## Correctness checks

1. **GPU vs C++ CPU reference** (inside the binary, `--verify`): the largest
   absolute difference in log-mel and MFCC values over the verified files.
2. **C++ CPU vs independent NumPy** (`make test`, no GPU needed):
   `np.fft.rfft` and a filterbank written separately in Python. On 24 test
   clips the max difference is 2e-2 in log-mel and 7e-3 in MFCC; most
   files are around 1e-5.
3. **GPU vs NumPy** (`run.sh` runs `numpy_reference.py` on the saved GPU
   features). On the L4 run: 24 files, max difference 6.4e-2 in log-mel
   and 1.9e-2 in MFCC, PASS.

The larger differences come from **near-silent bands**. When a pure tone is
pre-emphasized, the low mel bands keep only the -70 dB noise floor, and the
logarithm turns tiny absolute float32 rounding differences there into
visible ones. Loud bands agree to about 1e-5.

## Proof of execution (in `output/`)

| File | What it shows |
|---|---|
| `logs/run_*.log` | full console output of `run.sh`, including `nvidia-smi`, device name, each run's file count, timings and PASS/FAIL |
| `timing.csv` | one row per run: files, seconds of audio, streams, batch size, GPU wall time, per-stage times, files/s, real-time factor, CPU time, speedup, verification error |
| `synthetic/per_file_summary.csv` | one row for *each* of the 1,000 inputs: duration, frames, which batch and stream processed it, and its GPU-vs-CPU error |
| `synthetic/features/*.npy` | log-mel and MFCC matrices for 24 clips |
| `synthetic/plots/mosaic.png` | 16 log-mel spectrograms from one GPU run |
| `synthetic/plots/<clip>.png` | waveform + log-mel + MFCC for individual clips |
| `synthetic/plots/benchmark.png`, `stages.png` | stream/batch sweeps and per-stage GPU time |
| `fsdd/…` | the same artifacts for 3,000 real spoken-digit recordings |
| `sample_inputs/` | a few input WAVs and the dataset manifest |

## Results

Measured in the Coursera GPU lab: **NVIDIA L4** (compute 8.9, 58 SMs), CUDA
11.3. All numbers come from `output/timing.csv` and
`output/logs/run_20261127_180337.log`. "GPU time" is end to end: packing,
host↔device copies, all kernels and unpacking (disk reads excluded). The
CPU baseline is the single-threaded C++ reference on the same files.

| Run | Files | Audio | GPU time | Files/s | × real time | CPU time | Speedup | Check vs CPU |
|---|---|---|---|---|---|---|---|---|
| **main_4streams** (synthetic) | 1,000 | 29.5 min | **23.5 ms** | 42,575 | 75,483× | 1,409 ms | **60.0×** | PASS (all 1,000) |
| **fsdd_speech** (real speech, 8 kHz) | 3,000 | 21.9 min | **13.5 ms** | 222,884 | 97,497× | 482 ms | **35.8×** | PASS (all 3,000), max err 2.9e-4 |
| wide_80mel (1024-pt FFT, 80 mels, 20 MFCC) | 1,000 | 29.5 min | 40.4 ms | 24,778 | 43,931× | 3,039 ms | 75.3× | FAIL by a hair (see below) |

**Stream sweep** (1,000 clips, 8,192 frames per batch, 22 batches):

| Streams | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| GPU time (ms) | 34.0 | **23.4** | 23.5 | 25.2 |

**Batch-size sweep** (1,000 clips, 4 streams):

| Frames per batch | 512 | 2,048 | 8,192 | 32,768 |
|---|---|---|---|---|
| Batches | 426 | 90 | 22 | 6 |
| GPU time (ms) | 38.5 | 26.4 | **23.5** | 24.5 |

What the numbers show:

* **Batching matters most.** Tiny batches (512 frames, about 3 clips) take
  64% longer than 8,192-frame batches. With 426 batches, launch and copy
  overheads dominate and each kernel has too few blocks to fill 58 SMs.
* **Streams give 31% (34.0 → 23.4 ms), but two are enough.** Per-stage
  times show the copies (H2D 4.5 ms + D2H 3.1 ms) cost *more* than all
  kernels together (about 5 ms). The win comes from overlapping one
  batch's copies with another batch's kernels. The L4 has one copy
  engine per direction, so extra streams queue behind it, and 8 streams
  are slightly *slower* because of the extra synchronization.
* **Very large batches lose some overlap.** With only 6 batches, the first
  copy and the last kernel can't overlap anything, so 32,768 frames is a
  little slower than 8,192.
* **Speedup grows with work per frame:** 35.8× at 8 kHz / 256-point FFT,
  60× at 16 kHz / 512-point, 75× at 1024-point / 80 mels. The CPU cost
  grows with FFT size much faster than the GPU cost does.

### The one failed check

`wide_80mel` failed verification because its largest log-mel difference
was **0.2005 against a 0.2 tolerance**. The MFCC difference was a
comfortable 0.037. All of the worst files are **pure chirps**: a single
sinusoid leaves most of the 80 narrow mel bands at the -70 dB noise floor,
where the log turns float32 rounding into visible differences (see
Correctness checks). On the 1,000-clip main run, 58% of files differ from
the CPU by less than 1e-3, the worst file (also a chirp) differs by 0.097,
and on real speech the worst difference is 2.9e-4. I left the result as
it is rather than quietly widening the tolerance after the fact. A
better check would compare only bands within, say, 60 dB of each frame's
peak (see Next steps).

## Challenges and lessons learned

* **Short clips starve the GPU.** Launching the pipeline once per file gives
  each kernel about 100 blocks and a cuFFT batch of about 100. Packing many
  clips per batch was the single biggest improvement; the `batch_512` vs
  `batch_32768` rows in `timing.csv` measure it.
* **Constant memory was the wrong home for the tables.** It is fast only when
  every thread in a warp reads the *same* address. Here each thread reads a
  different window sample or filter weight, which would serialize, so the
  tables live in global memory behind `const __restrict__` (read-only cache).
* **A cuFFT plan cannot be shared across concurrent streams**, because it
  owns a work area. Each slot creates its own plan.
* **Non-blocking streams do not wait for the default stream.** A setup
  `cudaMemset` on the default stream could race with the first batch, so the
  constructor ends with `cudaDeviceSynchronize()`.
* **Fixed-size FFT plans.** The plan always transforms `batch_frames` rows.
  Rows past the batch's real frames hold stale data, which is fine because
  nothing reads their output. That avoids re-planning (slow) for every batch
  size.
* **Pinned memory is required for overlap.** `cudaMemcpyAsync` from pageable
  memory is staged synchronously, so every slot uses `cudaMallocHost` buffers.
* **The log amplifies float error** in silent bands (see Correctness checks).
  Validating against two references was what made this clear.

## Next steps

* Use **cuFFT load/store callbacks** to fuse windowing into the FFT's load and
  the power spectrum into its store, removing the frame buffer round trip.
* Add delta and delta-delta features and SpecAugment-style masking on the GPU.
* Hand the device buffers to PyTorch through DLPack, so features go straight
  into a model without the D2H copy.
* A real-time streaming mode for live microphone input.
* Run on a larger real corpus (for example LibriSpeech or an Indic-language
  speech dataset) and sweep `n_fft` and `n_mels` sizes.
* Make verification aware of dynamic range: compare only bands within about
  60 dB of each frame's peak, so float32 noise in silent bands can't cause
  a false FAIL like the `wide_80mel` one.
* Shrink the D2H copy, which costs more than all the kernels: return
  float16 features, or skip log-mel when only MFCCs are needed.

## Code style

The C++/CUDA code follows the
[Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html):
`snake_case` files and variables, `CamelCase` types and functions,
`kConstant` names, header guards of the form `AUDIO_FEATURES_SRC_FILE_H_`, a
project namespace, 80-column lines, and no `using namespace`. Run `make lint`
to check with `cpplint`.

## Data credits

* Synthetic clips are generated by `scripts/generate_signals.py` (seeded, so
  they are reproducible).
* Free Spoken Digit Dataset, Z. Jackson et al., CC BY-SA 4.0:
  https://github.com/Jakobovski/free-spoken-digit-dataset
