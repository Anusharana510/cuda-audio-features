#!/usr/bin/env bash
# Downloads the Free Spoken Digit Dataset (3,000 recordings of the digits
# 0-9 by six speakers, 8 kHz mono 16-bit WAV, CC BY-SA 4.0):
#   https://github.com/Jakobovski/free-spoken-digit-dataset
# and puts the WAV files in the given directory (default: data/fsdd).

set -euo pipefail
DEST="${1:-data/fsdd}"
REPO_DIR="$(dirname "${DEST}")/fsdd_repo"

if compgen -G "${DEST}/*.wav" > /dev/null; then
  echo "FSDD already present in ${DEST}"
  exit 0
fi

git clone --depth 1 \
  https://github.com/Jakobovski/free-spoken-digit-dataset.git "${REPO_DIR}"
mkdir -p "${DEST}"
cp "${REPO_DIR}"/recordings/*.wav "${DEST}/"
echo "Copied $(ls "${DEST}"/*.wav | wc -l) recordings to ${DEST}"
