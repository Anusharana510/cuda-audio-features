#!/usr/bin/env bash
# End-to-end run that produces every proof-of-execution artifact in output/:
#   1. build the CUDA binary
#   2. generate the synthetic dataset (and fetch real speech, if online)
#   3. main GPU run over all files, verified against the CPU on every file
#   4. sweeps over CUDA streams and batch size (performance study)
#   5. real spoken-digit recordings (Free Spoken Digit Dataset)
#   6. independent NumPy check and plots
# Everything printed is also saved to output/logs/run_<timestamp>.log.
#
# Usage: ./run.sh            (env: COUNT=1000 PYTHON=python3 SKIP_FSDD=0)

set -uo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
COUNT="${COUNT:-1000}"
SKIP_FSDD="${SKIP_FSDD:-0}"
OUT=output
BIN=./bin/audio_features
TIMING="${OUT}/timing.csv"

mkdir -p "${OUT}/logs"
LOG="${OUT}/logs/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG}") 2>&1

FAILURES=0
step() {  # step "description" command...  -- runs and records failures
  local name="$1"
  shift
  echo
  echo "################ ${name}"
  echo "+ $*"
  if ! "$@"; then
    echo "!!!! step failed: ${name}"
    FAILURES=$((FAILURES + 1))
  fi
}

echo "Run started $(date)"
nvidia-smi || echo "(nvidia-smi not available)"
nvcc --version | tail -n 2 || true

if ! "${PYTHON}" -c "import numpy, matplotlib" 2>/dev/null; then
  echo "Installing numpy and matplotlib for data generation and plots..."
  "${PYTHON}" -m pip install --user numpy matplotlib || \
    echo "!!!! pip install failed: synthetic data, checks and plots will fail"
fi

make -j4 || { echo "Build failed"; exit 1; }
"${BIN}" --help | head -n 3

if [[ ! -f data/synthetic/manifest.csv ]]; then
  step "Generate ${COUNT} synthetic clips" \
    "${PYTHON}" scripts/generate_signals.py --out data/synthetic \
    --count "${COUNT}"
fi

rm -f "${TIMING}"

step "Main run: all synthetic clips, 4 streams, CPU baseline + full verify" \
  "${BIN}" --input_dir data/synthetic --output_dir "${OUT}/synthetic" \
  --timing_csv "${TIMING}" --label main_4streams --streams 4 \
  --verify -1 --cpu_baseline --save 24

for streams in 1 2 8; do
  step "Stream sweep: ${streams} stream(s)" \
    "${BIN}" --input_dir data/synthetic --output_dir "${OUT}/sweep" \
    --timing_csv "${TIMING}" --label "streams_${streams}" \
    --streams "${streams}" --verify 0 --save 0
done

for frames in 512 2048 32768; do
  step "Batch sweep: ${frames} frames per batch" \
    "${BIN}" --input_dir data/synthetic --output_dir "${OUT}/sweep" \
    --timing_csv "${TIMING}" --label "batch_${frames}" \
    --batch_frames "${frames}" --verify 0 --save 0
done

step "Wider features: 1024-point FFT, 80 mels, 20 MFCC" \
  "${BIN}" --input_dir data/synthetic --output_dir "${OUT}/wide" \
  --timing_csv "${TIMING}" --label wide_80mel --n_fft 1024 --n_mels 80 \
  --n_mfcc 20 --verify 64 --cpu_baseline --save 4

if [[ "${SKIP_FSDD}" != "1" ]]; then
  step "Fetch Free Spoken Digit Dataset" bash scripts/fetch_fsdd.sh data/fsdd
fi
if compgen -G "data/fsdd/*.wav" > /dev/null; then
  step "Real speech: spoken digits at 8 kHz" \
    "${BIN}" --input_dir data/fsdd --output_dir "${OUT}/fsdd" \
    --timing_csv "${TIMING}" --label fsdd_speech --sample_rate 8000 \
    --n_fft 256 --win_length 200 --hop_length 80 --n_mels 26 \
    --verify -1 --cpu_baseline --save 16
  step "Plots for spoken digits" \
    "${PYTHON}" scripts/plot_features.py --wav_dir data/fsdd \
    --out "${OUT}/fsdd"
fi

step "Independent NumPy check of the saved GPU features" \
  "${PYTHON}" scripts/numpy_reference.py --wav_dir data/synthetic \
  --features_dir "${OUT}/synthetic/features"

step "Plots" \
  "${PYTHON}" scripts/plot_features.py --wav_dir data/synthetic \
  --out "${OUT}/synthetic" --timing_csv "${TIMING}"

# Keep a few inputs next to the outputs so the repository shows both.
mkdir -p "${OUT}/sample_inputs"
cp data/synthetic/manifest.csv "${OUT}/sample_inputs/"
ls data/synthetic/*.wav | head -n 6 | xargs -I{} cp {} "${OUT}/sample_inputs/"

echo
echo "Run finished $(date) with ${FAILURES} failed step(s). Log: ${LOG}"
"${PYTHON}" - "${TIMING}" <<'EOF'
import csv, sys
cols = ["label", "num_files", "streams", "batch_frames", "gpu_wall_ms",
        "gpu_files_per_s", "gpu_realtime_factor", "cpu_ms", "speedup",
        "verify_pass"]
rows = list(csv.DictReader(open(sys.argv[1])))
widths = [max(len(c), *(len(r[c]) for r in rows)) for c in cols]
print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
for r in rows:
    print("  ".join(r[c].ljust(w) for c, w in zip(cols, widths)))
EOF
exit "${FAILURES}"
