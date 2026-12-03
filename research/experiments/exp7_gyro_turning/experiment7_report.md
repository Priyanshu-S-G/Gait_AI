# Experiment 7 — Gyroscope Integration & Turning-Aware Prediction Report

> [!NOTE]
> **Historical Root Baseline Snapshot (`2026-11-30`):** Generated prior to isolated feature extraction and run-scoped reporting. For the latest real-data extraction-chained run report, see [`runs/20261201T171804Z_62901f/reports/experiment7_report.md`](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp7_gyro_turning/runs/20261201T171804Z_62901f/reports/experiment7_report.md) (consuming extraction run `20261201T171720Z_b4c428`).

**Date:** 2026-11-30  
**Dataset:** FoG-STAR (`60 Hz`, `ankleL` 6-axis IMU, `16` manifestors, `89` usable episodes at `3.0 s` horizon, `0.4704 h` valid walking/turning exposure)  
**Architecture:** Strictly separated `exp7_feature_extraction.py` -> `exp7_evaluate.py` -> `exp7_report.py`. Zero held-out threshold tuning; zero ground-truth `activity` label leakage.

---

## 1. Main Results (`exp7_results.csv`)

| Feature Set | # Feats | Model | Mode | Warned / Elig | Ep Sens (%) | Macro Sens (%) | Median Lead | FA / hour | Pre-FoG F1 | Inf (ms/win) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Acc_63` | 63 | `RandomForest` | `1-of-1` | `16 / 89` | **17.98%** | 17.03% | 1.875 s | **214.70** | 0.0431 | 0.0348 |
| `B_Gyro_63` | 63 | `RandomForest` | `1-of-1` | `28 / 89` | **31.46%** | 37.09% | 1.500 s | **297.61** | 0.0759 | 0.0359 |
| `C_AccGyro_126` | 126 | `RandomForest` | `1-of-1` | `14 / 89` | **15.73%** | 23.90% | 1.000 s | **212.58** | 0.0340 | 0.0352 |
| `D_AccGyro_Turning_132` | 132 | `RandomForest` | `1-of-1` | `25 / 89` | **28.09%** | 34.74% | **2.500 s** | **240.21** | 0.0734 | 0.0371 |
| `A_Acc_63` | 63 | `RandomForest` | `2-of-3` | `2 / 89` | 2.25% | 1.03% | 1.375 s | 40.39 | 0.0093 | 0.0348 |
| `B_Gyro_63` | 63 | `RandomForest` | `2-of-3` | `7 / 89` | 7.87% | 10.69% | 1.000 s | 97.79 | 0.0304 | 0.0359 |
| `D_AccGyro_Turning_132` | 132 | `RandomForest` | `2-of-3` | `4 / 89` | 4.49% | 2.53% | 2.250 s | 46.77 | 0.0355 | 0.0371 |
| `D_AccGyro_Turning_132` | 132 | `LogisticRegression` | `1-of-1` | `79 / 89` | 88.76% | 87.36% | 2.500 s | 1398.76 | **0.2483** | 0.0011 |

---

## 2. Key Findings

1. **Gyroscope Outperforms Accelerometer Alone:** On `RandomForest (1-of-1)`, `B_Gyro_63` increased episode sensitivity by **`+75%` relative** over `A_Acc_63` (`31.46%` vs `17.98%`; macro `37.09%` vs `17.03%`), though with higher false alarms (`297.61` vs `214.70 FA/hr`).
2. **Causal Turning Proxies Rescue 6-Axis Integration:** Naive concatenation (`C_AccGyro_126`) diluted Random Forest sensitivity (`15.73%`), whereas adding the 6 causal turning-proxy features (`D_AccGyro_Turning_132`) restored sensitivity to **`28.09%`** (`34.74%` macro) with the longest median lead (**`2.50 s`**) and lifted `LogisticRegression` Pre-FoG F1 to **`0.2483`** while reducing its false alarms by `14.7%`.
3. **Turning Dominates False Alarms (`exp7_activity_fa_breakdown.csv`):** Post-hoc analysis shows `59.5%–65.3%` of Random Forest raw false-warning windows under gyroscope/6-axis models occur during turning (`activity in {6, 7}`), confirming that turning kinematics are the primary confounder.
4. **Practical Boundary:** Even with 6-axis IMU + causal turning proxies, uncalibrated `FA/hr` (`212–298/hr` at `1-of-1`; `40–98/hr` at `2-of-3` with `<8%` sensitivity) remains too high for standalone clinical cueing on FoG-STAR's short `0.47 h` gait exposure.
