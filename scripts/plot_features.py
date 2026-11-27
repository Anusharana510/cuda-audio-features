#!/usr/bin/env python3
"""Turns the binary's outputs into PNG proof-of-execution figures.

  <out>/plots/mosaic.png        log-mel spectrograms of many files at once
  <out>/plots/<name>.png        waveform + log-mel + MFCC for a few files
  <out>/plots/benchmark.png     wall time and speedup for each timing row
  <out>/plots/stages.png        where GPU time goes, per run

Usage:
  python3 scripts/plot_features.py --wav_dir data/synthetic \
      --out output/synthetic [--timing_csv output/timing.csv]
"""

import argparse
import csv
import glob
import os
import wave

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def read_wav(path):
    with wave.open(path, "rb") as f:
        sr = f.getframerate()
        channels = f.getnchannels()
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    return pcm.reshape(-1, channels).mean(axis=1) / 32768.0, sr


def feature_names(features_dir):
    paths = sorted(glob.glob(os.path.join(features_dir, "*.mfcc.npy")))
    return [os.path.basename(p)[:-len(".mfcc.npy")] for p in paths]


def plot_detail(name, wav_dir, features_dir, plots_dir):
    x, sr = read_wav(os.path.join(wav_dir, name + ".wav"))
    log_mel = np.load(os.path.join(features_dir, name + ".logmel.npy"))
    mfcc = np.load(os.path.join(features_dir, name + ".mfcc.npy"))
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), constrained_layout=True)
    axes[0].plot(np.arange(len(x)) / sr, x, linewidth=0.5, color="#2a6fb0")
    axes[0].set(title=f"{name}: waveform", xlabel="time (s)",
                xlim=(0, len(x) / sr))
    im = axes[1].imshow(log_mel.T, origin="lower", aspect="auto",
                        cmap="magma")
    axes[1].set(title="log-mel energies (GPU)", xlabel="frame",
                ylabel="mel band")
    fig.colorbar(im, ax=axes[1], label="log energy")
    im = axes[2].imshow(mfcc.T, origin="lower", aspect="auto",
                        cmap="coolwarm")
    axes[2].set(title="MFCC (GPU, CMVN-normalized)", xlabel="frame",
                ylabel="coefficient")
    fig.colorbar(im, ax=axes[2])
    fig.savefig(os.path.join(plots_dir, name + ".png"), dpi=110)
    plt.close(fig)


def plot_mosaic(names, features_dir, plots_dir, columns=4):
    rows = int(np.ceil(len(names) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns,
                                                     2.2 * rows),
                             constrained_layout=True, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names):
        log_mel = np.load(os.path.join(features_dir, name + ".logmel.npy"))
        ax.imshow(log_mel.T, origin="lower", aspect="auto", cmap="magma")
        ax.set_title(name, fontsize=8)
    fig.suptitle(f"Log-mel spectrograms computed on the GPU "
                 f"({len(names)} files from one run)")
    fig.savefig(os.path.join(plots_dir, "mosaic.png"), dpi=110)
    plt.close(fig)


def plot_timing(timing_csv, plots_dir):
    with open(timing_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    labels = [r["label"] for r in rows]
    wall = [float(r["gpu_wall_ms"]) for r in rows]
    speedup = [float(r["speedup"]) for r in rows]

    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(rows)), 4),
                           constrained_layout=True)
    bars = ax.bar(labels, wall, color="#2a6fb0")
    for bar, s in zip(bars, speedup):
        if s > 0:
            ax.annotate(f"{s:.0f}x vs CPU", (bar.get_x() + bar.get_width() / 2,
                                             bar.get_height()),
                        ha="center", va="bottom", fontsize=8)
    ax.set(ylabel="GPU end-to-end time (ms)", title="GPU runs")
    ax.tick_params(axis="x", rotation=30)
    fig.savefig(os.path.join(plots_dir, "benchmark.png"), dpi=110)
    plt.close(fig)

    stages = ["h2d_ms", "frame_ms", "fft_ms", "mel_mfcc_ms", "cmvn_ms",
              "d2h_ms"]
    names = ["H2D copy", "frame+window", "cuFFT", "mel+log+DCT", "CMVN",
             "D2H copy"]
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(rows)), 4),
                           constrained_layout=True)
    bottom = np.zeros(len(rows))
    for stage, name in zip(stages, names):
        values = np.array([float(r[stage]) for r in rows])
        ax.bar(labels, values, bottom=bottom, label=name)
        bottom += values
    ax.set(ylabel="stream time, summed over batches (ms)",
           title="Where the GPU time goes")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(plots_dir, "stages.png"), dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--wav_dir", required=True)
    parser.add_argument("--out", required=True,
                        help="output dir of one run (holds features/)")
    parser.add_argument("--timing_csv", default="")
    parser.add_argument("--details", type=int, default=6)
    parser.add_argument("--mosaic", type=int, default=16)
    args = parser.parse_args()

    features_dir = os.path.join(args.out, "features")
    plots_dir = os.path.join(args.out, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    names = feature_names(features_dir)
    if names:
        plot_mosaic(names[:args.mosaic], features_dir, plots_dir)
        for name in names[:args.details]:
            plot_detail(name, args.wav_dir, features_dir, plots_dir)
    if args.timing_csv and os.path.exists(args.timing_csv):
        plot_timing(args.timing_csv, plots_dir)
    print(f"Plots written to {plots_dir}")


if __name__ == "__main__":
    main()
