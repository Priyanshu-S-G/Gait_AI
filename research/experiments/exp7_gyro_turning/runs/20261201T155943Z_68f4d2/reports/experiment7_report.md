# Experiment 7 — Gyroscope Integration & Turning-Aware Prediction Report

**Run ID:** `20261201T155943Z_68f4d2`  
**Source Cache:** `C:\Users\Priyanshu\ML projects\gait-ai\research\experiments\exp7_gyro_turning\features_exp7.npz` (`sha256=a85b503cb7e3c0c2bc791fea691f8673508ff02aa8435e88007b80d2e665ca8a`)  
**Code Revision:** `source-sha256:0b39eee5adc30066`

## 1. Results Table (`exp7_results.csv`)

| Feature Set | # Feats | Model | Mode | Warned / Elig | Ep Sens (%) | Macro Sens (%) | Median Lead | FA / hour | Pre-FoG F1 | Inf (ms/win) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Acc_63` | 63 | `RandomForest` | `single_window_1of1` | 16 / 89 | 17.98% | 17.03% | 1.875 s | 214.70 | 0.0431 | 0.11908 |
| `A_Acc_63` | 63 | `RandomForest` | `causal_2of3` | 2 / 89 | 2.25% | 1.03% | 1.375 s | 40.39 | 0.0093 | 0.11908 |
| `A_Acc_63` | 63 | `ExtraTrees` | `single_window_1of1` | 1 / 89 | 1.12% | 0.51% | 2.000 s | 17.01 | 0.0040 | 0.11138 |
| `A_Acc_63` | 63 | `ExtraTrees` | `causal_2of3` | 0 / 89 | 0.00% | 0.00% | N/A | 0.00 | 0.0000 | 0.11138 |
| `A_Acc_63` | 63 | `LogisticRegression` | `single_window_1of1` | 71 / 89 | 79.78% | 79.62% | 2.000 s | 1602.83 | 0.1648 | 0.00297 |
| `A_Acc_63` | 63 | `LogisticRegression` | `causal_2of3` | 57 / 89 | 64.04% | 62.89% | 1.750 s | 909.83 | 0.1600 | 0.00297 |
| `B_Gyro_63` | 63 | `RandomForest` | `single_window_1of1` | 28 / 89 | 31.46% | 37.09% | 1.500 s | 297.61 | 0.0759 | 0.10567 |
| `B_Gyro_63` | 63 | `RandomForest` | `causal_2of3` | 7 / 89 | 7.87% | 10.69% | 1.000 s | 97.79 | 0.0304 | 0.10567 |
| `B_Gyro_63` | 63 | `ExtraTrees` | `single_window_1of1` | 5 / 89 | 5.62% | 12.15% | 0.500 s | 93.53 | 0.0265 | 0.10567 |
| `B_Gyro_63` | 63 | `ExtraTrees` | `causal_2of3` | 2 / 89 | 2.25% | 1.41% | 1.750 s | 10.63 | 0.0140 | 0.10567 |
| `B_Gyro_63` | 63 | `LogisticRegression` | `single_window_1of1` | 79 / 89 | 88.76% | 84.88% | 2.250 s | 1590.08 | 0.1934 | 0.00282 |
| `B_Gyro_63` | 63 | `LogisticRegression` | `causal_2of3` | 64 / 89 | 71.91% | 71.52% | 2.000 s | 882.20 | 0.1923 | 0.00282 |
| `C_AccGyro_126` | 126 | `RandomForest` | `single_window_1of1` | 14 / 89 | 15.73% | 23.90% | 1.000 s | 212.58 | 0.0340 | 0.10903 |
| `C_AccGyro_126` | 126 | `RandomForest` | `causal_2of3` | 1 / 89 | 1.12% | 6.67% | 0.250 s | 63.77 | 0.0038 | 0.10903 |
| `C_AccGyro_126` | 126 | `ExtraTrees` | `single_window_1of1` | 0 / 89 | 0.00% | 0.00% | N/A | 21.26 | 0.0020 | 0.10844 |
| `C_AccGyro_126` | 126 | `ExtraTrees` | `causal_2of3` | 0 / 89 | 0.00% | 0.00% | N/A | 0.00 | 0.0000 | 0.10844 |
| `C_AccGyro_126` | 126 | `LogisticRegression` | `single_window_1of1` | 80 / 89 | 89.89% | 83.98% | 2.000 s | 1658.10 | 0.2000 | 0.00323 |
| `C_AccGyro_126` | 126 | `LogisticRegression` | `causal_2of3` | 64 / 89 | 71.91% | 69.21% | 1.750 s | 909.83 | 0.2001 | 0.00323 |
| `D_AccGyro_Turning_132` | 132 | `RandomForest` | `single_window_1of1` | 25 / 89 | 28.09% | 34.74% | 2.500 s | 240.21 | 0.0734 | 0.11466 |
| `D_AccGyro_Turning_132` | 132 | `RandomForest` | `causal_2of3` | 4 / 89 | 4.49% | 2.53% | 2.250 s | 46.77 | 0.0355 | 0.11466 |
| `D_AccGyro_Turning_132` | 132 | `ExtraTrees` | `single_window_1of1` | 0 / 89 | 0.00% | 0.00% | N/A | 23.38 | 0.0020 | 0.11498 |
| `D_AccGyro_Turning_132` | 132 | `ExtraTrees` | `causal_2of3` | 0 / 89 | 0.00% | 0.00% | N/A | 2.13 | 0.0000 | 0.11498 |
| `D_AccGyro_Turning_132` | 132 | `LogisticRegression` | `single_window_1of1` | 79 / 89 | 88.76% | 82.36% | 2.500 s | 1430.65 | 0.2492 | 0.00323 |
| `D_AccGyro_Turning_132` | 132 | `LogisticRegression` | `causal_2of3` | 69 / 89 | 77.53% | 72.87% | 2.250 s | 790.79 | 0.2500 | 0.00323 |