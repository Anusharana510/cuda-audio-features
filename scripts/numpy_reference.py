#!/usr/bin/env python3
"""Independent NumPy check of saved features.

Recomputes log-mel and MFCC features for every <name>.mfcc.npy found in
--features_dir (using np.fft.rfft and a filterbank written from scratch here)
and reports the largest difference from the saved values. Works on the GPU
binary's output and on the CPU-only tests/cpu_dump output alike.

Usage:
  python3 scripts/numpy_reference.py --wav_dir data/synthetic \
      --features_dir output/synthetic/features
"""

import argparse
import glob
import os
import sys
import wave

import numpy as np


def read_wav_mono_int16(path):
    with wave.open(path, "rb") as f:
        if f.getsampwidth() != 2:
            raise ValueError("this checker only reads 16-bit WAV files")
        channels = f.getnchannels()
        sr = f.getframerate()
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    pcm = pcm.reshape(-1, channels).astype(np.float64).mean(axis=1)
    return np.clip(np.round(pcm), -32768, 32767), sr


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_filterbank(sr, n_fft, n_mels, f_min, f_max):
    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    bin_mels = hz_to_mel(np.arange(n_fft // 2 + 1) * sr / n_fft)
    bank = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(n_mels):
        left, center, right = mel_points[m:m + 3]
        rising = (bin_mels - left) / (center - left)
        falling = (right - bin_mels) / (right - center)
        bank[m] = np.where((bin_mels > left) & (bin_mels < center), rising,
                           np.where((bin_mels >= center) & (bin_mels < right),
                                    falling, 0.0))
    return bank


def dct_matrix(n_mfcc, n_mels):
    k = np.arange(n_mfcc)[:, None]
    m = np.arange(n_mels)[None, :]
    dct = np.sqrt(2.0 / n_mels) * np.cos(np.pi * k * (m + 0.5) / n_mels)
    dct[0] *= np.sqrt(0.5)
    return dct


def features(pcm, args):
    x = pcm / 32768.0
    n = len(x)
    if n < args.win_length:
        num_frames = 1
    else:
        num_frames = 1 + (n - args.win_length) // args.hop_length
    previous = np.concatenate(([x[0]], x[:-1]))
    emphasized = x - args.preemphasis * previous
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(args.win_length) /
                                args.win_length)
    frames = np.zeros((num_frames, args.n_fft))
    for f in range(num_frames):
        chunk = emphasized[f * args.hop_length:
                           f * args.hop_length + args.win_length]
        frames[f, :len(chunk)] = chunk * window[:len(chunk)]
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    f_max = args.f_max if args.f_max > 0 else args.sample_rate / 2
    bank = mel_filterbank(args.sample_rate, args.n_fft, args.n_mels,
                          args.f_min, f_max)
    log_mel = np.log(np.maximum(power @ bank.T, 1e-10))
    mfcc = log_mel @ dct_matrix(args.n_mfcc, args.n_mels).T
    if not args.no_cmvn:
        mfcc = (mfcc - mfcc.mean(axis=0)) / np.sqrt(mfcc.var(axis=0) + 1e-8)
    return log_mel, mfcc


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--wav_dir", required=True)
    parser.add_argument("--features_dir", required=True)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--n_fft", type=int, default=512)
    parser.add_argument("--win_length", type=int, default=400)
    parser.add_argument("--hop_length", type=int, default=160)
    parser.add_argument("--n_mels", type=int, default=40)
    parser.add_argument("--n_mfcc", type=int, default=13)
    parser.add_argument("--f_min", type=float, default=20.0)
    parser.add_argument("--f_max", type=float, default=0.0)
    parser.add_argument("--preemphasis", type=float, default=0.97)
    parser.add_argument("--no_cmvn", action="store_true")
    parser.add_argument("--tolerance", type=float, default=0.2)
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.features_dir, "*.mfcc.npy")))
    if not paths:
        sys.exit(f"No *.mfcc.npy files in {args.features_dir}")
    worst_mel = worst_mfcc = 0.0
    for path in paths:
        name = os.path.basename(path)[:-len(".mfcc.npy")]
        pcm, sr = read_wav_mono_int16(os.path.join(args.wav_dir, name + ".wav"))
        if sr != args.sample_rate:
            sys.exit(f"{name}: sample rate {sr}, expected {args.sample_rate}")
        ref_mel, ref_mfcc = features(pcm, args)
        got_mel = np.load(os.path.join(args.features_dir,
                                       name + ".logmel.npy"))
        got_mfcc = np.load(path)
        if got_mel.shape != ref_mel.shape or got_mfcc.shape != ref_mfcc.shape:
            sys.exit(f"{name}: shape {got_mfcc.shape} vs {ref_mfcc.shape}")
        err_mel = float(np.max(np.abs(got_mel - ref_mel)))
        err_mfcc = float(np.max(np.abs(got_mfcc - ref_mfcc)))
        worst_mel = max(worst_mel, err_mel)
        worst_mfcc = max(worst_mfcc, err_mfcc)
        print(f"  {name:28s} frames={ref_mel.shape[0]:4d} "
              f"log-mel err={err_mel:.2e} mfcc err={err_mfcc:.2e}")
    ok = worst_mel <= args.tolerance and worst_mfcc <= args.tolerance
    print(f"NumPy check: {len(paths)} files, max log-mel err {worst_mel:.2e}, "
          f"max MFCC err {worst_mfcc:.2e} -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
