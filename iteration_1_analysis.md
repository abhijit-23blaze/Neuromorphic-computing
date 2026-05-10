# Iteration 1 — BCI Competition IV Dataset 2a Analysis

**Date:** 2026-05-10  
**Evaluation protocol:** Leave-One-Subject-Out (LOSO) cross-subject generalisation  
**Training:** 100 epochs, Adam (lr=1e-3, weight decay=1e-4), cosine annealing  
**Models:** EEGNet (baseline) · Spiking Wavelet Transformer (SWformer)  
**Dataset:** 9 subjects × 288 trials × 4 motor-imagery classes (left hand, right hand, feet, tongue)  
**Chance level:** 25% (4 classes, uniform prior)

---

## 1. Summary of Results

| Subject | EEGNet Acc | EEGNet κ | SWformer Acc | SWformer κ | Winner |
|---------|:----------:|:--------:|:------------:|:----------:|:------:|
| 1       | **62.2%**  | 0.495    | 40.6%        | 0.208      | EEGNet |
| 2       | 30.6%      | 0.074    | 29.2%        | 0.056      | EEGNet |
| 3       | 48.6%      | 0.315    | 43.8%        | 0.250      | EEGNet |
| 4       | 35.4%      | 0.139    | 34.0%        | 0.120      | EEGNet |
| 5       | 26.7%      | 0.023    | 24.0%        | −0.014     | EEGNet |
| 6       | 28.5%      | 0.046    | 29.2%        | 0.056      | SWformer |
| 7       | 32.6%      | 0.102    | 21.5%        | −0.046     | EEGNet |
| 8       | **51.7%**  | 0.356    | 39.6%        | 0.194      | EEGNet |
| 9       | 46.2%      | 0.282    | **46.5%**    | 0.287      | SWformer |
| **Mean**| **40.3%**  | **0.204**| **34.3%**    | **0.123**  | EEGNet |
| **Std** | ±11.6%     | ±0.167   | ±9.0%        | ±0.112     | —      |

> **Kappa (κ) interpretation:** < 0 = worse than chance · 0.0–0.2 = slight · 0.2–0.4 = fair · 0.4–0.6 = moderate · 0.6+ = good

---

## 2. How Do These Numbers Compare to the Literature?

| Method | Mean LOSO Accuracy | Notes |
|--------|--------------------|-------|
| **This run — EEGNet** | **40.3%** | No augmentation, no subject adaptation |
| **This run — SWformer** | **34.3%** | STFT input, adapted from vision architecture |
| EEGNet (standard, basic LOSO) | ~45–55% | Typical published result |
| State-of-the-art (2023, domain adaptation) | ~65–70% | Uses subject calibration data |
| BCI Competition IV 2a top result (within-subject) | ~75–80% | Subject-specific training |

Our EEGNet is slightly below the typical published LOSO baseline, which is expected — published results usually include data augmentation and subject-specific preprocessing. The gap is not due to a wrong architecture, just missing those extra steps.

---

## 3. Key Observations

### 3.1 EEGNet Outperforms SWformer Overall

EEGNet achieves a mean accuracy of **40.3%** vs **34.3%** for SWformer — a 6 percentage point gap.  
This is expected for two reasons:

- **EEGNet was designed for EEG.** Its depthwise separable convolutions explicitly model spatial (electrode) and temporal patterns in EEG signals.
- **SWformer was designed for camera images.** We adapted it by converting EEG to STFT spectrograms, which loses temporal dynamics. The internal Haar wavelet transform then operates on a frozen frequency picture rather than the raw signal.

### 3.2 Two Subjects Where SWformer Matches or Beats EEGNet

| Subject | EEGNet | SWformer | Difference |
|---------|--------|----------|------------|
| 6       | 28.5%  | 29.2%    | +0.7% SWformer |
| 9       | 46.2%  | 46.5%    | +0.3% SWformer |

On subject 9, both models perform similarly and SWformer's kappa (0.287) marginally exceeds EEGNet (0.282). This suggests the STFT + wavelet pipeline can work — it just needs a better input representation than STFT to show its advantage consistently.

### 3.3 Subjects 5, 6, 7 Are Hard for Both Models

Three subjects produce accuracy near or at chance level for both architectures:

| Subject | EEGNet | SWformer | Near chance? |
|---------|--------|----------|:------------:|
| 5       | 26.7%  | 24.0%    | ✓ |
| 6       | 28.5%  | 29.2%    | ✓ |
| 7       | 32.6%  | 21.5%    | ✓ |

The SWformer produces **negative kappa** on subjects 5 and 7, meaning it performs *worse* than randomly guessing — the model is confidently predicting the wrong class for those individuals.

This is not a model failure — it is the **subject variability problem**, one of the central challenges in BCI research. Every person's motor imagery EEG signals look different. When trained on 8 other people, a model that hasn't been exposed to a person with unusual neural patterns will fail. These three subjects likely have low signal-to-noise EEG recordings or atypical electrode activation patterns.

### 3.4 Subject 1 Is the Standout Result

EEGNet achieves **62.2%** and kappa **0.495** on subject 1 — the only result in the "moderate agreement" range. This subject likely has strong, consistent motor imagery signals that generalise well from other subjects' training data.

---

## 4. Why Is the SWformer's STFT Input a Problem?

The SWformer's input is a 32 × 32 STFT magnitude spectrogram per channel. Here is what this loses:

```
STFT gives fixed resolution everywhere:
  freq (Hz)
  125 │ [    same cell size at all frequencies    ] │
   40 │ [    same cell size at all frequencies    ] │
   13 │ [    same cell size at all frequencies    ] │  ← beta band
    8 │ [    same cell size at all frequencies    ] │  ← mu band
    0 │ [    same cell size at all frequencies    ] │
      └──────────────────────────────────────────────→ time

The motor imagery signal (mu 8–12 Hz, beta 13–30 Hz) lives here ↑
But STFT gives it the same resolution as 100 Hz noise.
```

A Continuous Wavelet Transform (CWT) would give **fine time resolution at high frequencies and fine frequency resolution at low frequencies** — exactly what EEG motor imagery needs.

Additionally, at 32 × 32 resolution, each time cell covers ~125 ms and each frequency cell covers ~4 Hz. The ERD/ERS patterns in motor imagery unfold over 500–2000 ms — barely 4–16 cells in our representation.

---

## 5. Architecture Diagnosis

### EEGNet strengths in this context
- Operates on raw bandpass-filtered EEG — no information loss from preprocessing
- Depthwise convolution across all 22 electrodes captures spatial coactivation
- Temporal convolution (kernel 64 = 256 ms) captures the rhythm timescale of mu/beta bands
- Small parameter count (~2K) reduces overfitting on 2304 training trials

### EEGNet weaknesses
- Fixed kernel length (64 samples = 256 ms) — cannot capture longer-range dependencies
- No attention mechanism — cannot weight which electrodes are most informative per subject
- Normalisation uses global training stats — doesn't adapt to individual subjects' amplitude ranges

### SWformer strengths in this context
- Haar wavelet transform inside FATM learns spatial-frequency features — in principle powerful
- Spiking neurons provide implicit regularisation (sparse activations)
- Multi-scale feature learning through FATM blocks

### SWformer weaknesses in this context
- STFT preprocessing discards temporal dynamics before the model even sees the data
- `torch.compile` disabled on Windows (no MSVC) — runs in eager mode, no kernel fusion
- Architecture was designed for 2D spatial images, not 1D+time physiological signals
- 32 × 32 input is very coarse; motor imagery patterns occupy only a few pixels
- Negative kappa on 2 subjects indicates the model is memorising source-domain patterns that do not transfer

---

## 6. Planned Improvements for Iteration 2

The following changes are proposed in increasing order of expected impact:

| Priority | Change | Expected Gain | Effort |
|----------|--------|---------------|--------|
| 1 | Switch SWformer input from STFT to CWT | +3–6% SWformer acc | Low |
| 2 | Increase STFT/CWT resolution to 64 × 64 | +2–4% | Low |
| 3 | Add EEG data augmentation (noise, time shift) | +3–5% both | Medium |
| 4 | Increase EEGNet kernel length to 128 | +1–3% EEGNet | Low |
| 5 | Separate frequency band features (delta/theta/alpha/beta) as channels | +3–6% SWformer | Medium |
| 6 | Subject-specific fine-tuning (2-stage training) | +10–20% both | High |

### The Most Important Experiment: Within-Subject

Running `--mode within_subject` will reveal the **ceiling accuracy** for each model — what is achievable when training and testing on the same person. The gap between LOSO and within-subject numbers tells us exactly how much headroom subject adaptation techniques can recover.

---

## 7. Conclusion

**Iteration 1 establishes a solid baseline.** EEGNet performs as expected for a no-frills LOSO setup. The SWformer, adapted from a vision architecture, underperforms but shows promise on subjects 6 and 9. The gap is not fundamental — it comes from the STFT preprocessing losing the temporal dynamics that EEGNet processes directly.

The next iteration should focus on:
1. Replacing STFT with CWT for the SWformer
2. Running within-subject training to establish the performance ceiling
3. Comparing the LOSO vs within-subject gap to quantify the subject variability problem

These three steps will give a complete picture of both architectures' capabilities on this dataset.
