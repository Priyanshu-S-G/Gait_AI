# Experiment 9 — Robustness & Statistical Validation Report

> [!NOTE]
> **Historical Pre-Decoupled Snapshot (`2026-11-30`):** Generated under legacy inline retraining prior to switching Exp 9's default mode to decoupled saved-prediction analysis (`analyze_from_saved_predictions()`). For the latest decoupled run consuming `Exp 7` (`20261201T171804Z_62901f`) and repaired `Exp 8` (`20261201T171820Z_32c43f`), see `research/experiments/exp9_robustness_validation/runs/20261201T172357Z_d16ea9/` ($\Delta$ Sens `+8.51 pp` `[-4.76, +20.00]`, $\Delta$ FA `+52.55` `[-9.80, +111.22]`).

**Date:** 2026-11-30  
**Comparison:** `Exp7_D` (`D_AccGyro_Turning_132`) vs. `Exp8_C` (`C_TwoStage_Hierarchical`) on FoG-STAR (`ankleL` 6-axis, `60 Hz`, `16-fold LOSO`, `89` eligible episodes, `0.4704 h` exposure).

---

## 1. Paired Participant-Cluster Bootstrap (`exp9_bootstrap_results.csv`, `n=1000`)

| Mode | `Exp7_D` Sens 95% CI | `Exp8_C` Sens 95% CI | $\Delta$ Sens (pp) [95% CI] | `Exp7_D` FA/hr 95% CI | `Exp8_C` FA/hr 95% CI | $\Delta$ FA/hr [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1-of-1`** | `[19.18, 39.77]` | `[27.68, 45.98]` | **`+8.51` `[-4.76, +20.00]`** | `[119.29, 393.40]` | `[183.59, 397.49]` | **`+48.27` `[-11.48, +104.65]`** |
| **`2-of-3`** | `[0.00, 8.13]` | `[2.78, 13.73]` | **`+4.31` `[0.00, +8.79]`** | `[8.65, 95.79]` | `[13.71, 90.46]` | **`+0.37` `[-13.96, +19.31]`** |

**Statistical Conclusion:** Under `1-of-1`, the 95% paired bootstrap CI for $\Delta$ Sensitivity (`[-4.76, +20.00] pp`) **includes zero**, so the point-estimate gain (`28.09% -> 37.08%`) is **not statistically significant** at $\alpha = 0.05$ and is accompanied by a `+48.27 FA/hr` mean increase.

---

## 2. Activity-Normalized False-Alarm Analysis (`exp9_activity_normalized.csv`)

| Model | Activity | Exposure (h) | Raw FA Windows | Grouped FA Events | FA / Activity-Hour |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Exp7_D` | Straight Walk (`1`) | 0.3631 | 61 | 54 | **148.71** |
| `Exp8_C` | Straight Walk (`1`) | 0.3631 | 84 | 73 | **201.03** |
| `Exp7_D` | Right Turn (`6`) | 0.0508 | 30 | 23 | **453.08** |
| `Exp8_C` | Right Turn (`6`) | 0.0508 | 31 | 25 | **492.48** |
| `Exp7_D` | Left Turn (`7`) | 0.0655 | 64 | 36 | **549.73** |
| `Exp8_C` | Left Turn (`7`) | 0.0655 | 51 | 37 | **565.01** |

- Turning (`453–565 FA/activity-hour`) exhibits a **~2.7–3.7x higher false-alarm rate per activity-hour** than straight walking (`149–201 FA/activity-hour`).
- `Exp8_C` did **not** reduce turning FA/activity-hour and increased straight-walking FA/activity-hour (`148.71 -> 201.03`).

---

## 3. Participant-Level & Lead-Time Summary

- **Participant-Level (`exp9_participant_comparison.csv`):** `7 / 16` improved sensitivity, `3 / 16` worsened (`FS_01, FS_03, FS_13`), and `6 / 16` were unchanged (including `0%` sensitivity in `FS_17` and `FS_20`). False alarms increased in `11 / 16` participants under `Exp8_C`.
- **Lead-Time (`exp9_leadtime_analysis.csv`):** All advance warnings were strictly `> 0.0 s` (`Exp7_D`: median `2.50 s`, IQR `0.25 s`, range `0.25–2.50 s`; `Exp8_C`: median `2.50 s`, IQR `0.25 s`, range `0.50–2.50 s`).

---

## 4. Final Verdict

**Experiment 8's two-stage hierarchical model (`Exp8_C`) does NOT provide a statistically significant or practically superior improvement over `Exp7_D`**. Its sensitivity gain (`+8.51 pp`, 95% CI `[-4.76, +20.00]`) is not statistically significant, it increases straight-walking false alarms (`148.71 -> 201.03 FA/act-hr`), and neither model achieves clinically usable false-alarm rates.
