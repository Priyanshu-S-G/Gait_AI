# Experiment 8 — Turning-Aware False-Alarm Suppression Report

> [!NOTE]
> **Historical Pre-Repair Snapshot (`2026-11-30`):** Records historical outputs prior to fixing Config C's all-zero `prob_prefog` export, asymmetric CI plotting, and extraction-cache provenance chaining. Latest extraction-chained run outputs live in `research/experiments/exp8_turning_aware/runs/20261201T171820Z_32c43f/` (`C_TwoStage_Hierarchical`: `304/304` non-zero `prob_prefog`, `37.08%`, `291.23 FA/hr` at `1-of-1`; `8.99%`, `46.77 FA/hr` at `2-of-3`). Historical tables below remain untouched.

**Date:** 2026-11-30  
**Dataset:** FoG-STAR (`60 Hz`, `ankleL` 6-axis IMU, `16` manifestors, `89` usable episodes at `3.0 s` horizon, `0.4704 h` valid walking/turning exposure)  
**Evaluation:** 16-fold LOSO, identical eligible episodes and exposure across all configurations, 95% participant-cluster bootstrap CIs (`n=1000`), zero held-out threshold tuning.

---

## 1. Main Results (`exp8_results.csv`)

| Configuration | Mode | Warned / Elig | Ep Sens (%) [95% CI] | Median Lead | FA / hour [95% CI] | Macro Sens (%) | Macro FA/hr | Pre-FoG F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Baseline_B_Gyro_63` | `1-of-1` | `28 / 89` | **31.46%** [22.9, 41.6] | 1.50 s | **297.61** [154.3, 523.8] | 37.09% | 261.37 | 0.0759 |
| `A_Baseline_D_AccGyro_Turning_132` | `1-of-1` | `25 / 89` | **28.09%** [19.2, 39.8] | 2.50 s | **240.21** [119.3, 393.4] | 34.74% | 189.05 | 0.0734 |
| `B_TurningContext_Features` | `1-of-1` | `22 / 89` | **24.72%** [15.9, 35.4] | 2.50 s | **229.58** [122.0, 363.2] | 30.85% | 187.03 | 0.0635 |
| **`C_TwoStage_Hierarchical`** | **`1-of-1`** | **`32 / 89`** | **35.96%** [26.4, 44.7] | **2.50 s** | **293.36** [185.8, 400.1] | **37.01%** | **267.70** | **0.0875** |
| `D_TurningConditioned_Logic` | `1-of-1` | `40 / 89` | **44.94%** [33.3, 60.0] | 2.25 s | **395.39** [211.9, 618.2] | 52.71% | 341.94 | 0.1102 |
| `A_Baseline_D_AccGyro_Turning_132` | `2-of-3` | `4 / 89` | 4.49% [0.0, 8.6] | 2.25 s | 46.77 [8.6, 92.7] | 2.53% | 29.93 | 0.0355 |
| **`C_TwoStage_Hierarchical`** | **`2-of-3`** | **`8 / 89`** | **8.99%** [2.9, 14.4] | **2.25 s** | **46.77** [13.2, 90.5] | **5.11%** | **33.86** | **0.0488** |

---

## 2. Activity-Specific False-Alarm Breakdown (`exp8_activity_fa_breakdown.csv`)

| Configuration | Straight Walk (`act=1`) | Right Turn (`act=6`) | Left Turn (`act=7`) | Turning FA Share (%) |
| :--- | :---: | :---: | :---: | :---: |
| `A_Baseline_B_Gyro_63` | 83 | 34 | 88 | 59.51% |
| `A_Baseline_D_AccGyro_Turning_132` | 61 | 30 | 64 | 60.65% |
| `B_TurningContext_Features` | 57 | 32 | 57 | 60.96% |
| **`C_TwoStage_Hierarchical`** | **86** | **29** | **52** | **48.50%** |
| `D_TurningConditioned_Logic` | 110 | 57 | 132 | 63.21% |

---

## 3. Key Findings & Honest Assessment

1. **Two-Stage Hierarchical Routing (`C_TwoStage_Hierarchical`) Improves the Frontier:** Separating straight-walking and turning Random Forests via a causal Stage-1 turning classifier increased `1-of-1` sensitivity (`28.09% -> 35.96%`, `2.50 s` lead), **doubled `2-of-3` sensitivity** (`4.49% -> 8.99%`) at the exact same `46.77 FA/hr`, and reduced turning-associated false-warning share from `60.65%` to `48.50%`.
2. **Left Turns Dominate Turning False Alarms:** Across all configurations, left turns (`activity == 7`) produced ~1.8–2.6x more raw false warnings than right turns (`activity == 6`).
3. **Wide Uncertainty Intervals & Clinical Boundary:** Due to FoG-STAR's short `0.4704 h` walking/turning exposure, 95% bootstrap CIs are wide (`13.2–90.5 FA/hr` for `C_TwoStage_Hierarchical 2-of-3`). Neither `293.36 FA/hr` (`1-of-1`) nor `8.99%` sensitivity (`2-of-3`) is clinically usable.
