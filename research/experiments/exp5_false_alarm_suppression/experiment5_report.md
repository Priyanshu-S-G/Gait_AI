# Experiment 5 — False-Alarm Suppression & Practical Prediction Optimization Report

> [!NOTE]
> **Historical Root Baseline Snapshot (`2026-11-30`):** Written under the former `prototype/experiments/` path before isolated `runs/` and dataset-hash provenance (`runs/20261202T025644Z_ac7e07`). Core DAPHNET baseline and suppression metrics remain unchanged.

**Date:** 2026-11-30  
**Directory:** `prototype/experiments/exp5_false_alarm_suppression/`  
**Status:** Completed (All LOSO sweeps, nested inner-LOSO selections, chronological threshold calibration, and 5 visualizations generated)

---

## 1. Objective & Baseline Verification

Experiment 5 investigated whether causal post-processing—probability thresholding, temporal warning confirmation ($k$-of-$n$), cooldown gating, and subject-specific threshold calibration—can substantially reduce the `167.85 FA/hr` false-alarm rate of the Experiment 4 baseline (`DAPHNET | left shank [1,2,3] | 64 Hz | 0.5 s window, 0.25 s stride | 3.0 s horizon | 100-tree Random Forest | 8-fold LOSO`).

### Exact Baseline Reproduction Check
Re-running the exact Experiment 4 configuration reproduced all baseline metrics identically:
- **Eligible Episodes:** `206`
- **Advance-Warned Episodes:** `73` (**35.44%** micro sensitivity; **35.90%** macro sensitivity)
- **Median / Mean Warning Lead:** `1.25 s` / `1.377 s`
- **Interval-Union Non-FoG Exposure:** `3.0801 hours`
- **Raw Non-FoG Warning Windows:** `652` $\rightarrow$ **Grouped FA Events:** `517` (**167.85 FA/hr**)
- **Zero-Sensitivity Participants:** `0 / 8` (`7.14%–66.67%`)

---

## 2. Operating-Point Performance (Leakage-Free Nested Inner-LOSO)

To prevent test-set threshold tuning, **nested participant-independent inner-LOSO** selected `(rule, threshold, k, n)` strictly on the 7 training participants for each target FA/hr cap and evaluated on the held-out 8th participant (`nested_loso_operating_points.csv`):

| Target FA Cap | Achieved Out-of-Sample? | Warned / Eligible | Micro Sens (%) | Macro Sens (%) | Median Lead | Post-Proc FA Events | Micro FA/hr | Macro FA/hr | Dominant Inner-Fold Selection |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **< 100 FA/hr** | No (`101.95`) | `41 / 206` | **19.90%** | 21.21% | `1.00 s` | `314` | **101.95** | 95.01 | `P>=0.35 (2/4)` (5 folds), `P>=0.25 (3/3 or 3/4)` |
| **< 50 FA/hr** | **Yes (`42.86`)** | `27 / 206` | **13.11%** | 14.06% | `0.75 s` | `132` | **42.86** | 40.17 | `argmax (2/4)` (6 folds), `argmax (2/3)` (1 fold) |
| **< 20 FA/hr** | **Yes (`15.26`)** | `11 / 206` | **5.34%** | 4.88% | `0.50 s` | `47` | **15.26** | 16.70 | `P>=0.35 (3/4)` (5 folds), `P>=0.35 (3/5)` (2 folds) |
| **< 10 FA/hr** | No (`11.69`) | `4 / 206` | **1.94%** | 1.58% | `0.625 s` | `36` | **11.69** | 12.89 | `P>=0.35 (3/3)` (5 folds) |
| **< 5 FA/hr** | No (`6.17`) | `1 / 206` | **0.49%** | 0.33% | `2.00 s` | `19` | **6.17** | 9.14 | `P>=0.45 (3/3)` / `argmax (3/3)` |

**Key Finding:** Under strict participant-independent LOSO, `< 50 FA/hr` and `< 20 FA/hr` are achievable, whereas **`< 10 FA/hr` and `< 5 FA/hr` could not be reliably met out-of-sample** and collapsed episode sensitivity below `2%`.

---

## 3. Mechanism-by-Mechanism Findings

### 3.1 Probability Thresholding (`threshold_results.csv`)
- Lowering threshold (`P >= 0.20` to `0.30`) lifts sensitivity (`63.59%–91.75%`) but explodes false warnings (`496.41–1,053.52 FA/hr`).
- Raising threshold (`P >= 0.40` to `0.50`) reduces false alarms (`136.36` to `30.52 FA/hr`), but single-window thresholding at `P >= 0.50` collapses sensitivity to **`7.28%`** (`0.50 s` lead). Above `P >= 0.60`, sensitivity drops to **`0.00%`**.

### 3.2 Causal Temporal Confirmation (`temporal_confirmation_results.csv`)
Requiring `k-of-n` positive windows (resetting across recording boundaries and unannotated pauses) consistently outperforms single-window thresholding at matched FA rates:
- **`argmax + 2-of-3`:** Reduces false warnings by **80.3%** (`167.85 -> 33.12 FA/hr`, raw windows `652` $\rightarrow$ `102` events) while retaining **`13.11%` sensitivity** (`27/206`, `0.75 s` median lead)—nearly **double** the sensitivity of `P >= 0.50` (`7.28%`) at virtually the same false-alarm rate (`30.52 FA/hr`).
- **`argmax + 2-of-2`:** Reduces false warnings by **82.2%** (`29.87 FA/hr`, `92` events), `10.68%` sensitivity (`22/206`), `0.625 s` median lead.
- **`P >= 0.35 + 2-of-4`:** Reduces false warnings by **61.5%** (`64.61 FA/hr`), retaining **`20.39%` sensitivity** (`42/206`) and **`1.00 s` median lead**.

### 3.3 Causal Cooldown (`cooldown_results.csv`)
Cooldown merges closely spaced triggers within a recording, **but also suppresses genuine Pre-FoG episodes** if a prior false alarm occurred within `[t - cooldown, t)`:
- On `argmax + 1-of-1`, a `10.0 s` cooldown cuts FA/hr by `48.7%` (`167.85 -> 86.04 FA/hr`), but cuts sensitivity by `41.1%` (`35.44% -> 20.87%`, losing `30` warned episodes).
- On `P >= 0.35 + 2-of-3`, adding a `5.0 s` cooldown lowers FA/hr from `62.01` to `50.65 FA/hr` (`15.53%` sensitivity, `0.75 s` lead).

### 3.4 Participant-Specific Threshold Calibration (`personalization_threshold_results.csv`)
Evaluated separately on the identical chronological purged test suffix (`104` episodes, `1.7796 h`, `5.0 s` purge gap, `2-of-2` confirmation):
- **Target `< 50 FA/hr`:**
  - `B0_global`: `6.73%` micro (`6.14%` macro) sensitivity at `41.58` FA/hr.
  - `B1_first3` (3 calibration episodes): `19.23%` sensitivity, **but overshot the cap (`73.05 FA/hr`)** due to noisy small-sample FA estimation.
  - `B3_first50pct` (50% calibration episodes): **`15.38%` micro (`15.72%` macro) sensitivity** (`0.875 s` lead) at **`37.65` micro (`39.95` macro) FA/hr**—more than doubling sensitivity over global thresholding while reducing false alarms.
- **Target `< 20 FA/hr`:** `B3_first50pct` achieved `7.69%` sensitivity at **`8.99 FA/hr`** (`9.31` macro FA/hr) vs `0.96%` at `18.54 FA/hr` for `B0_global`.

### 3.5 Participant-Level Consistency (`participant_breakdown.csv`)
False-alarm suppression improved FA/hr across **8/8 participants**, e.g., under `argmax + 2-of-3`:
- `S06` dropped from `352.66` to `82.75 FA/hr` (`10.0%` sens).
- `S09` dropped from `114.35` to `12.99 FA/hr` (`48.15%` sens).
- `S02` dropped from `117.45` to `6.18 FA/hr` (`21.05%` sens).
However, **consistency of sensitivity worsened**: `S05` (`22.22% -> 0.00%`) and `S08` (`7.14% -> 0.00%`) lost all advance warnings under `2-of-3` confirmation.

---

## 4. Recommended Configuration & Honest Assessment

### Recommended Configuration
- **Pipeline:** `DAPHNET left shank [1,2,3]` $\rightarrow$ `0.5 s` window (`0.25 s` stride) $\rightarrow$ `18` statistical features $\rightarrow$ `100-tree Random Forest` $\rightarrow$ **Nested-LOSO `argmax + 2-of-3` causal confirmation** (or `argmax + 2-of-4` for `< 50 FA/hr` nested operating point).
- **Quantified Trade-Off (`argmax + 2-of-3` vs Experiment 4 Baseline):**
  - **False-Warning Reduction:** **-80.3%** (`167.85 -> 33.12 FA/hr`; `517 -> 102` events).
  - **Sensitivity Retained:** **`13.11%`** (`27/206` episodes vs `73/206` baseline; `-22.33 pp`).
  - **Warning Lead Sacrificed:** `-0.50 s` median lead (`1.25 s -> 0.75 s`).
  - **Computational Cost:** Adds only a 3-element integer ring buffer (`O(1)` memory/compute) on top of the `0.0076 ms/window` Random Forest inference, making the logic trivially edge-compatible.
- **Practical Boundary:** Even after an **80% reduction** in false alarms, `33.12 FA/hr` (~0.55 false alarms/minute) alongside `13.11%` sensitivity is **not clinically sufficient** for standalone closed-loop cueing. Future gains require richer sensing (e.g., 6-axis IMU gyroscope / turning-context gating) or sequence models rather than post-processing alone.

---

## 5. Visualizations Generated
- `plot_sensitivity_vs_fa.png`
- `plot_sensitivity_vs_threshold.png`
- `plot_lead_time_distributions.png`
- `plot_participant_performance.png`
- `plot_baseline_vs_postprocessing.png`
