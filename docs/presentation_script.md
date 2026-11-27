# Presentation plan (target 7–8 minutes; the rubric requires 5–10)

Record your screen (OBS, Zoom or Loom) with the Colab notebook, the repo and
the plots open in tabs. The rubric's top tier asks for **an interesting
demo** *and* **next steps**, so make sure both are in the video.

| Time | Show | Say |
|---|---|---|
| 0:00–0:45 | README title + pipeline diagram | Who you are and the goal: every speech recognizer starts with log-mel/MFCC features. This is usually a CPU job done one file at a time. I moved it to the GPU for thousands of files at once. Why it matters to you personally. |
| 0:45–2:00 | `synthetic/plots/<word clip>.png`, then `mosaic.png` | What the features are: waveform → frames → FFT → mel bands → log → DCT. Point out that tones are flat lines, chirps are diagonal, vowels show formant bands, noise fills everything. The mosaic shows 16 different files from a *single* run. |
| 2:00–3:30 | `src/kernels.cu` | Walk through the three kernels. Frame kernel: one block per frame across all clips, using the segment table. Fused mel kernel: power spectrum in shared memory, warp per mel band, `__shfl_down_sync` reduction, DCT with the same pattern. CMVN kernel: block per utterance. Mention the sparse filterbank. |
| 3:30–4:30 | `src/gpu_features.cu` (`PlanBatches`, `Run`) | The short-clip problem (about 100 frames each). Packing clips into batches, stream slots with pinned buffers and a cuFFT plan each, how one batch's copy overlaps another's compute. |
| 4:30–6:00 | **Live demo** in Colab: run `./bin/audio_features --input_dir data/synthetic --streams 4 --verify -1 --cpu_baseline`, then show `benchmark.png` / `stages.png` | Read out files/s, × real time, speedup and PASS. Explain the sweeps: 1 vs 4 vs 8 streams, small vs large batches. Which stage dominates and why. Be honest if the transfers dominate or if a sweep showed little difference; that counts as a result too. |
| 6:00–6:45 | `fsdd/plots/mosaic.png` | It also works on real speech: 3,000 spoken digits at 8 kHz with different parameters, and the same PASS. |
| 6:45–7:30 | README "Challenges" | Two or three lessons: constant memory vs uniform access, cuFFT plans per stream, the default-stream race, the log amplifying float error in silent bands. |
| 7:30–8:00 | README "Next steps" | cuFFT callbacks to fuse windowing, deltas and SpecAugment on the GPU, DLPack hand-off to PyTorch, streaming input, a larger real corpus. |

Tips: keep the terminal font large, play an audio clip next to its
spectrogram if you can (it makes the demo memorable), and upload the video
as an unlisted YouTube video. Put the link in the README and the submission.
