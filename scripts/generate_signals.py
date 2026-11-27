#!/usr/bin/env python3
"""Generates a labelled set of short synthetic audio clips (16-bit mono WAV).

Six signal families with clearly different spectral fingerprints, so the
log-mel / MFCC plots are easy to tell apart in the demo:

  tone   - 1 to 3 steady sinusoids with an attack/decay envelope
  chirp  - linear or exponential frequency sweep
  vowel  - harmonic source (f0 with vibrato) shaped by vowel formants
  word   - 2 to 4 vowels joined with fricative noise bursts (speech-like)
  noise  - white, pink or brown noise
  pluck  - Karplus-Strong plucked string

Usage:
  python3 scripts/generate_signals.py --out data/synthetic --count 1000
"""

import argparse
import csv
import os
import wave

import numpy as np

CLASSES = ("tone", "chirp", "vowel", "word", "noise", "pluck")

# Average formant frequencies (Hz) of five vowels for an adult speaker.
FORMANTS = {
    "a": (730, 1090, 2440),
    "e": (530, 1840, 2480),
    "i": (270, 2290, 3010),
    "o": (570, 840, 2410),
    "u": (300, 870, 2240),
}


def envelope(n, sr, rng):
    """Attack / sustain / release envelope with random timings."""
    attack = int(sr * rng.uniform(0.005, 0.08))
    release = int(sr * rng.uniform(0.02, 0.3))
    attack = min(attack, n // 3)
    release = min(release, n // 3)
    env = np.ones(n)
    env[:attack] = np.linspace(0.0, 1.0, attack, endpoint=False)
    if release:
        env[n - release:] = np.linspace(1.0, 0.0, release)
    return env


def tone(n, sr, rng):
    t = np.arange(n) / sr
    k = rng.integers(1, 4)
    freqs = rng.uniform(100, 4000, size=k)
    x = sum(rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * f * t) for f in freqs)
    return x * envelope(n, sr, rng), "freqs=" + "/".join(f"{f:.0f}" for f in freqs)


def chirp(n, sr, rng):
    t = np.arange(n) / sr
    f0, f1 = sorted(rng.uniform(80, 7000, size=2))
    if rng.random() < 0.5:
        f0, f1 = f1, f0
    duration = n / sr
    if rng.random() < 0.5:
        phase = 2 * np.pi * (f0 * t + (f1 - f0) * t**2 / (2 * duration))
        kind = "linear"
    else:
        ratio = f1 / f0
        phase = 2 * np.pi * f0 * duration / np.log(ratio) * (
            ratio ** (t / duration) - 1)
        kind = "exp"
    return np.sin(phase) * envelope(n, sr, rng), f"{kind} {f0:.0f}->{f1:.0f}"


def formant_gain(freqs, formants, bandwidth=90.0):
    """Sum of resonance peaks evaluated at the given frequencies."""
    gain = np.zeros_like(freqs)
    for i, fc in enumerate(formants):
        gain += (0.6 ** i) / (1.0 + ((freqs - fc) / bandwidth) ** 2)
    return gain


def voiced(n, sr, rng, vowel, f0):
    """Additive synthesis: harmonics of a vibrato f0, weighted by formants."""
    t = np.arange(n) / sr
    vibrato = 1.0 + 0.01 * np.sin(2 * np.pi * rng.uniform(4, 7) * t)
    glide = np.linspace(1.0, rng.uniform(0.85, 1.15), n)
    inst_f0 = f0 * vibrato * glide
    phase = 2 * np.pi * np.cumsum(inst_f0) / sr
    x = np.zeros(n)
    for h in range(1, int((sr / 2) / f0)):
        x += formant_gain(np.array([h * f0]), FORMANTS[vowel])[0] / h**0.5 * \
            np.sin(h * phase)
    return x


def vowel(n, sr, rng):
    v = rng.choice(list(FORMANTS))
    f0 = rng.uniform(85, 260)
    return voiced(n, sr, rng, v, f0) * envelope(n, sr, rng), f"/{v}/ f0={f0:.0f}"


def band_noise(n, sr, rng, low, high):
    """White noise band-limited to [low, high] Hz via the FFT."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    spectrum[(freqs < low) | (freqs > high)] = 0
    return np.fft.irfft(spectrum, n)


def word(n, sr, rng):
    parts = rng.integers(2, 5)
    bounds = np.linspace(0, n, parts + 1).astype(int)
    f0 = rng.uniform(85, 260)
    x = np.zeros(n)
    labels = []
    for i in range(parts):
        seg = bounds[i + 1] - bounds[i]
        if i % 2 == 1 and rng.random() < 0.6:  # Fricative ("s", "sh", "f").
            low = rng.choice([2500, 4000, 1500])
            piece = 0.4 * band_noise(seg, sr, rng, low, min(7900, low * 2))
            labels.append("fric")
        else:
            v = rng.choice(list(FORMANTS))
            piece = voiced(seg, sr, rng, v, f0)
            labels.append(v)
        x[bounds[i]:bounds[i + 1]] = piece * np.hanning(seg)
    return x, "-".join(labels)


def noise(n, sr, rng):
    color = rng.choice(["white", "pink", "brown"])
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0)
    if color == "pink":
        spectrum /= np.sqrt(freqs)
    elif color == "brown":
        spectrum /= freqs
    return np.fft.irfft(spectrum, n) * envelope(n, sr, rng), color


def pluck(n, sr, rng):
    f0 = rng.uniform(80, 900)
    period = max(2, int(sr / f0))
    buf = rng.uniform(-1, 1, period)
    x = np.zeros(n)
    decay = rng.uniform(0.990, 0.999)
    for i in range(n):  # Karplus-Strong: averaging delay line.
        x[i] = buf[i % period]
        buf[i % period] = decay * 0.5 * (buf[i % period] +
                                         buf[(i + 1) % period])
    return x, f"f0={f0:.0f}"


GENERATORS = {"tone": tone, "chirp": chirp, "vowel": vowel, "word": word,
              "noise": noise, "pluck": pluck}


def write_wav(path, x, sr):
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--min_seconds", type=float, default=0.5)
    parser.add_argument("--max_seconds", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for i in range(args.count):
        label = CLASSES[i % len(CLASSES)]
        n = int(args.sr * rng.uniform(args.min_seconds, args.max_seconds))
        x, details = GENERATORS[label](n, args.sr, rng)
        x = x / (np.max(np.abs(x)) + 1e-12) * rng.uniform(0.3, 0.9)
        x += 10 ** (-70 / 20) * rng.standard_normal(n)  # Dither / noise floor.
        name = f"{i:05d}_{label}"
        write_wav(os.path.join(args.out, name + ".wav"), x, args.sr)
        rows.append((name + ".wav", label, f"{n / args.sr:.3f}", details))
        if (i + 1) % 200 == 0:
            print(f"  generated {i + 1}/{args.count}")

    with open(os.path.join(args.out, "manifest.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "class", "duration_s", "details"])
        writer.writerows(rows)
    total = sum(float(r[2]) for r in rows)
    print(f"Wrote {len(rows)} clips ({total:.0f} s of audio) to {args.out}")


if __name__ == "__main__":
    main()
