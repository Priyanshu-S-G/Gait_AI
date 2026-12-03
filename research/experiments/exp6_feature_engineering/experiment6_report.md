# Experiment 6 — Predictive Feature Engineering Report

> [!NOTE]
> **Historical Root Baseline Snapshot (`2026-11-30`):** Written under the former `prototype/experiments/` path before isolated `runs/` and dataset-hash provenance (`runs/20261202T030036Z_d0f2c7`). Core DAPHNET feature-engineering results remain unchanged.

**Date:** 2026-11-30  
**Directory:** `prototype/experiments/exp6_feature_engineering/`  
**Status:** Completed (All 30 feature-set/model/post-processing evaluations + nested operating points + feature importances executed)

---

## 1. Objective & Baseline Verification

Experiment 6 investigated whether causal frequency-domain, temporal-dynamics, and cross-axis accelerometer features improve early FoG prediction over the 18-feature baseline (`DAPHNET | left shank [1,2,3] | 64 Hz | 0.5 s window, 0.25 s stride | 3.0 s horizon | 8-fold LOSO`).

- **Exact Baseline Reproduction:** `Baseline_18 + RandomForest + single_window_1of1` reproduced Experiment 4/5 identically (`206` eligible episodes, `73` warned, **35.44%** sensitivity, `1.25 s` median lead, **167.85 FA/hr**).
- **Feature Extraction Cost:** Extracting all `63` causal features across `52,974` windows took `36.07 s` (`0.6808 ms/window` in unoptimized Python).

---

## 2. Feature-Set Comparison (`feature_comparison.csv`)

### Table 1: Random Forest (100 Trees) Across Feature Sets & Post-Processing Modes

| Feature Set | # Feats | Mode | Warned / Elig | Ep Sens (%) | Macro Sens (%) | Median Lead | FA / hour | Macro FA/hr | Pre-FoG F1 | Inf (ms/win) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_18` | 18 | `1-of-1` | `73 / 206` | **35.44%** | 35.90% | 1.25 s | **167.85** | 160.39 | 0.0814 | 0.0155 |
| `Baseline_Plus_Temporal_27` | 27 | `1-of-1` | `62 / 206` | **30.10%** | 30.58% | **2.50 s** | **106.49** | 98.77 | 0.0720 | 0.0163 |
| `Baseline_Plus_Frequency_42` | 42 | `1-of-1` | `51 / 206` | **24.76%** | 24.44% | 1.50 s | **79.87** | 70.77 | 0.0671 | 0.0189 |
| `Baseline_Plus_CrossAxis_30` | 30 | `1-of-1` | `48 / 206` | **23.30%** | 24.23% | 1.375 s | **120.45** | 116.85 | 0.0576 | 0.0130 |
| `Combined_All_63` | 63 | `1-of-1` | `49 / 206` | **23.79%** | 24.74% | 1.50 s | **53.57** | 47.41 | 0.0555 | 0.0166 |
| `Baseline_18` | 18 | `2-of-3` | `27 / 206` | **13.11%** | 14.06% | 0.75 s | **33.12** | 33.23 | 0.0499 | 0.0155 |
| `Combined_All_63` | 63 | `2-of-3` | `12 / 206` | **5.83%** | 5.41% | 1.625 s | **8.77** | 7.97 | 0.0224 | 0.0166 |

- **Other Models:** `ExtraTrees` remained hyper-conservative (`2.91%` sensitivity at `3.90 FA/hr` on `Combined_All_63`), while `LogisticRegression` remained hyper-aggressive (`89.32%` sensitivity at `884.70 FA/hr` on `Combined_All_63`).

---

## 3. Nested Inner-LOSO Operating-Point Evaluation (`operating_point_results.csv`)

Using strict participant-independent inner-LOSO selection across `(rule, threshold, k-of-n)`:

| Target FA Cap | Feature Set | Achieved? | Warned / Elig | Ep Sens (%) | Macro Sens (%) | Median Lead | FA / hour | Macro FA/hr |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **< 50 FA/hr** | `Baseline_18` | Yes | `27 / 206` | 13.11% | 14.06% | 0.75 s | 41.88 | 39.87 |
| **< 50 FA/hr** | **`Combined_All_63`** | **Yes** | **`38 / 206`** | **18.45%** | **19.87%** | **1.50 s** | **45.13** | **38.04** |
| **< 20 FA/hr** | `Baseline_18` | Yes | `11 / 206` | 5.34% | 4.88% | 0.50 s | 14.94 | 16.44 |
| **< 20 FA/hr** | **`Combined_All_63`** | **Yes** | **`25 / 206`** | **12.14%** | **12.22%** | **1.50 s** | **16.23** | **14.48** |
| **< 10 FA/hr** | `Baseline_18` | Yes | `4 / 206` | 1.94% | 1.58% | 0.625 s | 8.44 | 10.43 |
| **< 10 FA/hr** | `Combined_All_63` | No (`10.06`) | `10 / 206` | 4.85% | 5.54% | 1.25 s | 10.06 | 8.66 |

**Key Finding:** At matched false-alarm caps, `Combined_All_63` **more than doubled sensitivity at `< 20 FA/hr`** (`5.34% -> 12.14%`) and **increased sensitivity by `+40.7%` at `< 50 FA/hr`** (`13.11% -> 18.45%`), while doubling/tripling median warning lead time (`1.50 s` vs `0.50–0.75 s`).

---

## 4. Feature-Importance Analysis (`feature_importances.csv`)

Across 8 LOSO folds of `Combined_All_63` Random Forest, **frequency-domain and cross-axis magnitude features ranked among the top predictors**:
1. `freq_fwd_total_ac_energy` (`0.0259`)
2. `base_fwd_mean` (`0.0256`)
3. `base_fwd_std` (`0.0255`)
4. `base_vert_std` (`0.0244`)
5. `freq_fwd_energy_high_gt8hz` (`0.0242`)
7. `freq_vert_freeze_index` (`0.0232`)
8. `cross_mag_std` (`0.0215`)
13. `temp_dmean_fwd` (`0.0189`)

---

## 5. Decision & Recommended Next Research Direction

- **Do richer accelerometer features genuinely improve prediction?** **Yes, measurably on the sensitivity–false-alarm frontier**, particularly for suppressing false positives (`167.85 -> 53.57 FA/hr` uncalibrated; `2.27x` higher sensitivity at `< 20 FA/hr`).
- **Practical Boundary:** Even with 63 engineered features, `12.14%–18.45%` sensitivity at `16–45 FA/hr` remains **insufficient for standalone clinical cueing**.
- **Recommended Next Research Direction:** **Gyroscope integration (6-axis IMU)** with turning-context awareness, rather than further 3-axis accelerometer feature engineering.
