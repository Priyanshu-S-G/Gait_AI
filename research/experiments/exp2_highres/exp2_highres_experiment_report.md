# Gait Guard AI — Experiment 2: High-Resolution Temporal Pre-FoG Prediction Report

> [!NOTE]
> **Historical Root Baseline Snapshot (`2026-11-25`):** Preserved historical root report generated under the former `prototype/experiments/` layout. Current source lives at `research/experiments/exp2_highres/prefog_exp2_highres.py`. The verified re-execution run (`20261202T022625Z_3fd369`, recorded in [`GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md)) produced identical deterministic tables at `research/experiments/exp2_highres/runs/20261202T022625Z_3fd369/exp2_highres_experiment_report.md` (untouched inside its manifest-hashed run directory).

## Executive Summary

This report documents **Experiment 2** for Gait Guard AI, evaluating whether increasing temporal resolution 
(0.5 s feature windows with 0.25 s stride) improves anticipatory Freezing-of-Gait (FoG) prediction on DAPHNET.

### Key Architectural Parameters
- **Dataset**: DAPHNET (Bächlin et al., 2010), 64 Hz, left shank accelerometer (`channels [1, 2, 3]`).
- **Temporal Configuration**: 32-sample window (0.5 s), 16-sample stride (0.25 s, 50% overlap).
- **Prediction Horizons Evaluated**: 1.0 s (H = 64 samples), 2.0 s (H = 128 samples), 3.0 s (H = 192 samples).
- **Theoretical Lead Time Limits**: Lead time is strictly computed at window completion ($T_{\text{onset}} - W_{\text{end}}$):
  - **1.0 s Horizon**: Max achievable lead time = **0.50 s** (3 windows: +0.50 s, +0.25 s, 0.00 s).
  - **2.0 s Horizon**: Max achievable lead time = **1.50 s** (7 windows: +1.50 s to 0.00 s in 0.25 s steps).
  - **3.0 s Horizon**: Max achievable lead time = **2.50 s** (11 windows: +2.50 s to 0.00 s in 0.25 s steps).
- **Non-FoG Exposure**: Evaluated using true interval union over $[W_{\text{start}}, W_{\text{end}})$ per recording (zero double-counting from 50% overlap).
- **Warning Grouping**: Positive windows within $\le 0.0$ s gap merged into single events; tracking `max(end_sample)` without crossing recording boundaries.

---

## 1. Aggregate Results Summary

### Table 1: Leave-One-Subject-Out (LOSO) Across Horizons

| Metric | 1.0s Horizon | 2.0s Horizon | 3.0s Horizon |
| :--- | :---: | :---: | :---: |
| **Window Macro F1** | 0.4033 | 0.4142 | 0.4274 |
| **Pre-FoG Window Precision** | 0.0000 | 0.0975 | 0.1266 |
| **Pre-FoG Window Recall** | 0.0000 | 0.0224 | 0.0600 |
| **Pre-FoG Window F1** | 0.0000 | 0.0365 | 0.0814 |
| **Eligible FoG Episodes** | 236 | 223 | 206 |
| **Advance-Warned Episodes (>0s lead)** | **0** | **24** | **73** |
| **Advance Warning Sensitivity (%)** | **0.00%** | **10.76%** | **35.44%** |
| **Onset-Coincident Only (0.0s lead)** | 0 | 4 | 2 |
| **Missed Episodes** | 236 | 199 | 133 |
| **Max Achievable Lead Time** | 0.50 s | 1.50 s | 2.50 s |
| **Empirical Median Lead Time** | None s | 0.75 s | 1.25 s |
| **Empirical Mean Lead Time** | None s | 0.81 s | 1.38 s |
| **Valid Non-FoG Exposure** | 11527.2 s (3.20 h) | 11298.8 s (3.14 h) | 11088.5 s (3.08 h) |
| **Grouped False Warnings** | 28 | 180 | 517 |
| **False Alarm Rate (/ hour)** | **8.74** | **57.35** | **167.85** |

### Table 2: Fixed Participant Holdout (Train: S01-S07, Test: S08-S09)

| Metric | 1.0s Horizon | 2.0s Horizon | 3.0s Horizon |
| :--- | :---: | :---: | :---: |
| **Holdout Macro F1** | 0.4108 | 0.4337 | 0.4449 |
| **Pre-FoG Window F1** | 0.0000 | 0.0627 | 0.1124 |
| **Eligible Episodes (S08+S09)** | 41 | 41 | 41 |
| **Advance-Warned Episodes** | **0** | **7** | **18** |
| **Advance Sensitivity (%)** | **0.00%** | **17.07%** | **43.90%** |
| **Onset-Coincident Only** | 0 | 0 | 0 |
| **Missed Episodes** | 41 | 34 | 23 |
| **Grouped False Warnings** | 1 | 22 | 63 |
| **False Alarm Rate (/ hour)** | **1.81** | **40.59** | **118.73** |

---

## 2. Participant-Level Breakdown (LOSO)

### Participant Breakdown: 1.0s Horizon

| Participant | Eligible FoG | Warned | Coincident | Missed | Sens (%) | Med Lead (s) | Non-FoG (min) | False Warnings | FA / hr | Pre-FoG F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S01** | 23 | 0 | 0 | 23 | 0.0% | N/A | 29.5 | 9 | 18.3 | 0.000 |
| **S02** | 24 | 0 | 0 | 24 | 0.0% | N/A | 20.1 | 0 | 0.0 | 0.000 |
| **S03** | 48 | 0 | 0 | 48 | 0.0% | N/A | 27.8 | 5 | 10.8 | 0.000 |
| **S05** | 66 | 0 | 0 | 66 | 0.0% | N/A | 25.7 | 8 | 18.7 | 0.000 |
| **S06** | 10 | 0 | 0 | 10 | 0.0% | N/A | 30.8 | 4 | 7.8 | 0.000 |
| **S07** | 24 | 0 | 0 | 24 | 0.0% | N/A | 25.0 | 1 | 2.4 | 0.000 |
| **S08** | 14 | 0 | 0 | 14 | 0.0% | N/A | 9.2 | 1 | 6.5 | 0.000 |
| **S09** | 27 | 0 | 0 | 27 | 0.0% | N/A | 24.0 | 0 | 0.0 | 0.000 |

### Participant Breakdown: 2.0s Horizon

| Participant | Eligible FoG | Warned | Coincident | Missed | Sens (%) | Med Lead (s) | Non-FoG (min) | False Warnings | FA / hr | Pre-FoG F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S01** | 23 | 0 | 0 | 23 | 0.0% | N/A | 29.1 | 37 | 76.3 | 0.000 |
| **S02** | 22 | 1 | 0 | 21 | 4.5% | 0.25 | 19.7 | 12 | 36.5 | 0.011 |
| **S03** | 43 | 7 | 1 | 36 | 16.3% | 0.75 | 27.1 | 26 | 57.6 | 0.057 |
| **S05** | 60 | 5 | 1 | 55 | 8.3% | 0.75 | 24.6 | 26 | 63.3 | 0.029 |
| **S06** | 10 | 0 | 0 | 10 | 0.0% | N/A | 30.6 | 39 | 76.4 | 0.000 |
| **S07** | 24 | 4 | 1 | 20 | 16.7% | 0.88 | 24.6 | 22 | 53.6 | 0.056 |
| **S08** | 14 | 0 | 0 | 14 | 0.0% | N/A | 9.0 | 3 | 20.0 | 0.000 |
| **S09** | 27 | 7 | 1 | 20 | 25.9% | 1.00 | 23.5 | 15 | 38.2 | 0.086 |

### Participant Breakdown: 3.0s Horizon

| Participant | Eligible FoG | Warned | Coincident | Missed | Sens (%) | Med Lead (s) | Non-FoG (min) | False Warnings | FA / hr | Pre-FoG F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S01** | 22 | 7 | 0 | 15 | 31.8% | 2.00 | 28.7 | 85 | 177.4 | 0.050 |
| **S02** | 19 | 10 | 0 | 9 | 52.6% | 0.50 | 19.4 | 38 | 117.5 | 0.120 |
| **S03** | 38 | 15 | 1 | 23 | 39.5% | 1.75 | 26.4 | 47 | 106.8 | 0.111 |
| **S05** | 54 | 12 | 0 | 42 | 22.2% | 1.62 | 23.7 | 43 | 108.8 | 0.037 |
| **S06** | 10 | 4 | 0 | 6 | 40.0% | 1.25 | 30.5 | 179 | 352.7 | 0.024 |
| **S07** | 22 | 6 | 1 | 16 | 27.3% | 0.88 | 24.2 | 57 | 141.2 | 0.081 |
| **S08** | 14 | 1 | 0 | 13 | 7.1% | 2.50 | 8.8 | 24 | 164.6 | 0.010 |
| **S09** | 27 | 18 | 0 | 9 | 66.7% | 1.25 | 23.1 | 44 | 114.3 | 0.195 |

---

## 3. Comparison with Experiment 1 (1.0 s Non-Overlapping Baseline)

| Evaluation Dimension | Experiment 1 (1.0 s Non-Overlapping) | Experiment 2 (0.5 s Windows, 0.25 s Stride) |
| :--- | :--- | :--- |
| **Temporal Resolution** | Window: 1.0 s (64 samples), Stride: 1.0 s | Window: 0.5 s (32 samples), Stride: 0.25 s |
| **Windows per Pre-FoG Episode** | 1 window (1s horizon), 2 windows (2s horizon) | 3 windows (1s horizon), 7 windows (2s horizon), 11 windows (3s horizon) |
| **Max Achievable Advance Lead** | 0.0 s (1s horizon), 1.0 s (2s horizon) | 0.50 s (1s horizon), 1.50 s (2s horizon), 2.50 s (3s horizon) |
| **Non-FoG Exposure Method** | Sum of window durations (valid for non-overlapping) | Interval union per recording (prevents double-counting with stride overlap) |
| **False Warning Grouping** | End-sample tracked for non-overlapping windows | Corrected `max(end_sample)` for overlapping & contiguous windows |

---

## 4. Methodological Verification & Guardrails
- **Exposure Invariance**: Total non-FoG exposure per recording is computed by merging intervals `[start, end)`. Sum of participant non-FoG times exactly matches the dataset total.
- **Zero Advance Warning at Onset**: Windows completing at `window_end_sample == fog_onset_sample` (lead = 0.0 s) are explicitly categorized as `ONSET_COINCIDENT_ONLY` and counted as missed.
- **Proven Independence**: LOSO cross-validation is strictly partitioned by subject; no subject's windows ever appear in training when evaluated on that subject.
- **Experiment 1 Invariance**: All Experiment 2 code and outputs are strictly isolated in `prototype/experiments/outputs/exp2_highres/`. `prefog_baseline.py` and Experiment 1 outputs remain 100% untouched.