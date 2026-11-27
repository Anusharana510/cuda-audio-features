# Short project description (for the submission form)

**GPU Speech Front-End: batched log-mel and MFCC extraction with CUDA and
cuFFT.**

Every speech recognizer begins by converting audio into log-mel spectrograms
or MFCCs. This is usually done on the CPU one file at a time, which becomes
a bottleneck on large training sets. I wrote a C++/CUDA command-line program
that extracts these features for an entire directory of WAV files in one GPU
run. I tested it on 1,000 generated clips (tones, chirps, synthetic vowels
and words, noise, plucked strings; about 29 minutes of audio) and on 3,000
real spoken-digit recordings from the Free Spoken Digit Dataset.

The pipeline has three custom kernels and one cuFFT call:
1. a framing kernel that applies pre-emphasis and a Hann window;
2. a batched real-to-complex cuFFT;
3. a fused kernel that computes the power spectrum in shared memory, then
   uses one warp per mel band and one warp per cepstral coefficient, with
   warp-shuffle reductions, for the mel filterbank, log and DCT;
4. a per-utterance CMVN kernel (block per utterance, warp per coefficient).

The main challenge was that speech clips are short (about 100 frames per
second), too little work to fill a GPU. I solved it by packing many clips
into one batch, using segment tables so that one launch covers dozens of
files. Batches then run on several CUDA streams, each with its own pinned
buffers and cuFFT plan, so copies overlap computation.

Every GPU result is checked against a double-precision CPU reference and an
independent NumPy implementation. The program logs per-stage timings and
speedup over the CPU to CSV, and I ran sweeps over the number of streams and
the batch size to measure what each optimization contributes. The README
covers the lessons learned: when constant memory helps and when it hurts,
why cuFFT plans cannot be shared across streams, the race between
non-blocking streams and the default stream, and how the logarithm amplifies
float32 rounding in silent bands.

Repository: https://github.com/Anusharana510/cuda-audio-features
Proof of execution: `output/` (logs, timing CSV, per-file CSV for all
inputs, `.npy` features, spectrogram plots).
