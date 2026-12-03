# Experiment 4 — Cross-Dataset and Window-Size Model Benchmark Report

> [!NOTE]
> **Historical Baseline Snapshot (`2026-11-30`):** Generated under the prior `prototype/experiments/` layout with hardcoded `LogisticRegression(max_iter=300, tol=1e-3)`. Following repair to honor `experiment4_config.json` (`max_iter=1000`, default `tol=1e-4`), fresh run `20261202T023156Z_91d8a2` preserved all tree-ensemble results while shifting `9` `LogisticRegression` rows by up to `1.35 pp` (documented in [`GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/GAIT_GUARD_AI_COMPLETE_EXECUTION_REPORT_20261202T0837.md)). Historical tables below remain untouched.

**Date:** 2026-11-30  
**Directory:** `prototype/experiments/exp4_dataset_window_benchmark/`  
**Status:** Completed (All 96 dataset/window/horizon/model configurations + 16 harmonized cross-dataset evaluations executed and verified)

---

## 1. Executive Summary

Experiment 4 independently evaluated **DAPHNET** (64 Hz, left shank accelerometer, 8 manifestors, 206–236 usable episodes) and **FoG-STAR** (60 Hz, left ankle accelerometer, 16 manifestors, 89–94 usable episodes) across four causal window sizes (`0.25 s`, `0.5 s`, `1.0 s`, `2.0 s` with 50% overlap), three prediction horizons (`1.0 s`, `2.0 s`, `3.0 s`), and four model families (`LogisticRegression`, `RandomForest`, `ExtraTrees`, `HistGradientBoosting`).

**Key Findings:**
1. **Window Size vs. Horizon Feasibility:** Causal windows with `window_sec >= horizon_sec` (`1.0 s` at `1.0 s`; `2.0 s` at `1.0 s` or `2.0 s`) yield **0.00% advance warning sensitivity**, because windows cannot complete strictly prior to onset ($w_{\text{end}} < T_{\text{onset}}$). Sub-second windows (`0.25 s` or `0.5 s`) are required to unlock positive warning lead times.
2. **No Practical Clinical Predictor Yet:** While `HistGradientBoosting` and `LogisticRegression` achieve `74%–98%` episode sensitivity at `0.25 s` windows, they generate **`1,651–3,475 false warnings/hour`** (27–58 false alarms per minute of walking). Conversely, `ExtraTrees` keeps false alarms low (`1.25–31.17 FA/hr` on DAPHNET) but misses `>90%` of episodes (`0.00%–9.22%` sensitivity at `0.5 s`).
3. **Dataset Compatibility & Cross-Dataset Non-Generalization:** DAPHNET and FoG-STAR cannot be directly pooled due to sampling rate (`64` vs `60 Hz`), unit (`mg` vs `g`), gravity-axis orientation (`+col 2` vs `-acc_x`), and protocol differences. Even after harmonizing to `60 Hz` orientation-invariant acceleration magnitude (`g`), zero-shot cross-dataset transfer produces severe false-alarm inflation (`414.92–722.76 FA/hr` for Random Forest; `697–2,080 FA/hr` for HistGradientBoosting).
4. **Recommended Configuration for Further Development:** **DAPHNET + `0.5 s` window (`32` samples, `0.25 s` stride) + `3.0 s` horizon + `RandomForest` (or calibrated `HistGradientBoosting` with consecutive-window confirmation / probability threshold tuning)**. Among uncalibrated baselines, `DAPHNET | 0.5 s | 3.0 s | RandomForest` provides the most balanced baseline (`35.44%` sensitivity, `1.25 s` median lead, `167.85 FA/hr`, `0.0076 ms/window` inference, `0/8` zero-sensitivity participants) for downstream false-alarm suppression research.

---

## 2. Dataset Comparison Summary (`dataset_audit.md`)

- **DAPHNET (`64 Hz`, 8-fold LOSO):** 0 NaNs, `3.08–3.21 hours` of valid non-FoG walking exposure across 8 manifestors, `206–236` usable Pre-FoG episodes. Supports stable false-alarm-per-hour estimation.
- **FoG-STAR (`60 Hz`, 16-fold LOSO):** `timestamp` is in seconds (`0.017 s` step) despite README stating `ms`; `ankleL` contains `3.11%` NaNs; non-FoG exposure restricted strictly to walking/turning (`activity in {1, 6, 7}`) leaves only **`0.47–0.52 hours`** across 16 manifestors (`89–94` usable episodes) segmented into 74 short task bouts (~51 s each). Consequently, every single false positive event inflates `FA/hr` ~6x faster than on DAPHNET.

---

## 3. Window-Size & Model Benchmark Results

### Table 1: DAPHNET (64 Hz, 8-Fold LOSO) — Selected Configurations Across Window Sizes & Models (`3.0 s` Horizon, 206 Eligible Episodes)

| Window (Stride) | Model | Warned Eps | Ep Sens (%) | Macro Sens (%) | Median Lead | FA / hour | Macro FA/hr | Pre-FoG F1 | Train (s) | Inf (ms/win) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.25 s** (0.125 s) | `LogisticRegression` | 188 | 91.26% | 88.67% | 2.50 s | 1808.59 | 1818.59 | 0.1199 | 5.25 | 0.00020 |
| **0.25 s** (0.125 s) | `RandomForest` | 105 | 50.97% | 52.17% | 1.75 s | 482.14 | 454.56 | 0.0567 | 29.55 | 0.00447 |
| **0.25 s** (0.125 s) | `ExtraTrees` | 42 | 20.39% | 19.39% | 1.50 s | 92.08 | 86.44 | 0.0226 | 14.50 | 0.00425 |
| **0.25 s** (0.125 s) | `HistGradientBoosting` | 202 | 98.06% | 97.86% | 2.50 s | 2061.50 | 2093.34 | 0.1154 | 45.24 | 0.00337 |
| **0.50 s** (0.25 s) | `LogisticRegression` | 178 | 86.41% | 81.85% | 2.25 s | 836.00 | 807.08 | 0.1254 | 2.46 | 0.00025 |
| **0.50 s** (0.25 s) | **`RandomForest`** | **73** | **35.44%** | **35.90%** | **1.25 s** | **167.85** | **160.39** | **0.0814** | **11.97** | **0.00759** |
| **0.50 s** (0.25 s) | `ExtraTrees` | 19 | 9.22% | 8.54% | 1.25 s | 31.17 | 28.50 | 0.0234 | 5.27 | 0.00699 |
| **0.50 s** (0.25 s) | `HistGradientBoosting` | 178 | 86.41% | 86.24% | 2.00 s | 865.87 | 886.48 | 0.1231 | 40.79 | 0.00333 |
| **1.00 s** (0.50 s) | `LogisticRegression` | 134 | 65.05% | 56.86% | 2.00 s | 335.94 | 313.55 | 0.1115 | 1.50 | 0.00035 |
| **1.00 s** (0.50 s) | `RandomForest` | 30 | 14.56% | 13.65% | 1.00 s | 72.27 | 63.33 | 0.0662 | 5.09 | 0.01230 |
| **1.00 s** (0.50 s) | `ExtraTrees` | 9 | 4.37% | 3.36% | 1.00 s | 14.32 | 12.38 | 0.0228 | 2.87 | 0.01231 |
| **1.00 s** (0.50 s) | `HistGradientBoosting` | 99 | 48.06% | 45.86% | 1.50 s | 275.40 | 257.88 | 0.1086 | 34.19 | 0.00313 |
| **2.00 s** (1.00 s) | `RandomForest` | 5 | 2.43% | 1.79% | 1.00 s | 26.20 | 23.50 | 0.0319 | 3.10 | 0.02546 |
| **2.00 s** (1.00 s) | `HistGradientBoosting` | 33 | 16.02% | 14.55% | 1.00 s | 117.26 | 114.02 | 0.0974 | 25.01 | 0.00218 |

### Table 2: FoG-STAR (60 Hz, 16-Fold LOSO) — `0.50 s` and `1.00 s` Windows at `3.0 s` Horizon (89 Eligible Episodes, 0.47 h Exposure)

| Window (Stride) | Model | Warned Eps | Ep Sens (%) | Macro Sens (%) | Median Lead | FA / hour | Macro FA/hr | Pre-FoG F1 | Train (s) | Inf (ms/win) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.50 s** (0.25 s) | `LogisticRegression` | 66 | 74.16% | 67.01% | 2.25 s | 1473.16 | 1322.13 | 0.1701 | 1.42 | 0.00111 |
| **0.50 s** (0.25 s) | `RandomForest` | 23 | 25.84% | 27.56% | 1.00 s | 397.52 | 305.79 | 0.0599 | 7.61 | 0.05313 |
| **0.50 s** (0.25 s) | `ExtraTrees` | 7 | 7.87% | 10.21% | 1.50 s | 112.67 | 81.19 | 0.0409 | 4.44 | 0.05407 |
| **0.50 s** (0.25 s) | `HistGradientBoosting` | 50 | 56.18% | 57.04% | 1.75 s | 1122.41 | 950.27 | 0.1280 | 55.28 | 0.00575 |
| **1.00 s** (0.50 s) | `LogisticRegression` | 49 | 55.06% | 53.05% | 2.00 s | 642.67 | 544.56 | 0.1536 | 0.92 | 0.00209 |
| **1.00 s** (0.50 s) | `RandomForest` | 9 | 10.11% | 12.68% | 2.00 s | 169.24 | 139.11 | 0.0773 | 4.83 | 0.11012 |
| **1.00 s** (0.50 s) | `HistGradientBoosting` | 16 | 17.98% | 23.26% | 1.25 s | 237.79 | 198.56 | 0.1121 | 53.53 | 0.01511 |

*(Full 96-row table across all 4 window sizes and 3 horizons is in `benchmark_results.csv`.)*

---

## 4. Participant-Level Variability & Trade-Off Analysis

- **DAPHNET (`0.5 s | 3.0 s`):**
  - `RandomForest`: sensitivity spans **`7.14%–66.67%`** across the 8 manifestors (`0/8` zero-sensitivity subjects), with FA/hr from **`106.78–352.66`**.
  - `ExtraTrees`: `2/8` participants receive **`0.00%`** advance warnings (`0.00%–18.42%`).
  - `HistGradientBoosting` & `LogisticRegression`: `0/8` zero-sensitivity participants (`77.27%–96.30%` and `50.00%–100.00%`), but at unsustainable false-alarm burdens (**`592.99–1,317.42 FA/hr`**).
- **FoG-STAR (`0.5 s | 3.0 s`):**
  - `RandomForest`: **`8/16` participants receive `0.00%` sensitivity** (`0.00%–100.00%`), with FA/hr ranging from `0.00–988.24` due to short task segments and low per-subject episode counts (1–13 episodes per participant).
- **Why Window F1 Misleads:** `LogisticRegression` achieves the highest Pre-FoG F1 on FoG-STAR (`0.1701` at `0.5 s | 3.0 s`), yet generates **`1,473.16 FA/hr`** (~24.5 false warnings/min). Selecting a model on F1 alone would deploy an unusable constant-alarm system.

---

## 5. Harmonized Cross-Dataset Transfer (`cross_dataset_results.csv`)

Even after resampling DAPHNET to `60 Hz`, scaling to `g`, and computing orientation-invariant 3D vector magnitude (`6` features, `0.5 s` window, `3.0 s` horizon):
- **DAPHNET $\rightarrow$ FoG-STAR (`RandomForest`):** `53.93%` sensitivity (`1.75 s` median lead), but **`722.76 FA/hr`** (Pre-FoG F1 = `0.0834`).
- **FoG-STAR $\rightarrow$ DAPHNET (`RandomForest`):** `40.29%` sensitivity (`1.75 s` median lead), **`414.92 FA/hr`** (Pre-FoG F1 = `0.0586`).
- **HistGradientBoosting / LogisticRegression:** Exceed **`697–2,036 FA/hr`** in zero-shot cross-dataset transfer.

Zero-shot cross-dataset generalization without domain adaptation or temporal false-alarm suppression is **not supported**.

---

## 6. Recommendation & Limitations

### Recommended Configuration for Further Development
* **Dataset:** **DAPHNET** (primary benchmark due to `3.08+ hours` of continuous non-FoG walking exposure and `206+` episodes) + **FoG-STAR** (secondary turning/gyroscope evaluation).
* **Window Size & Horizon:** **`0.5 s` window (`0.25 s` stride)** at **`3.0 s` horizon** (`0.25 s` explodes false alarms to `482–2,061 FA/hr`, while `1.0–2.0 s` windows lose advance warning capacity).
* **Model Family:** **`RandomForest` (100 trees, `0.0076 ms/window` CPU inference)** as the primary balanced baseline, or **`HistGradientBoosting` (`0.0033 ms/window`) paired with post-hoc probability threshold calibration and consecutive-window confirmation ($k$-of-$n$)** to suppress transient false alarms.

### Key Limitations
1. No tested uncalibrated configuration satisfies realistic clinical false-alarm limits (`< 5–10 FA/hr`).
2. Pre-FoG labels remain retrospectively shifted from video onset (with DAPHNET's documented annotation jitter).
3. All evaluations are offline desktop Python benchmarks; embedded ESP32 inference and prospective clinical trials remain unimplemented.
