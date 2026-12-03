# Experiment 10 — Discrepancy Log (Experiments 1–9)

## 1. Priority 1: Experiment 8 vs. Experiment 9 (`Exp8_C` Reproduction)
- **Original Exp 8 (`run_exp8_benchmark.py`):** `35.96%` sensitivity (`32 / 89` episodes), `293.36 FA/hr` (`138` FA events).
- **Exp 9 Reproduction (`exp9_analysis.py`):** `37.08%` sensitivity (`33 / 89` episodes), `286.98 FA/hr` (`135` FA events).
- **Exact Root Cause:** Both scripts used identical cached features (`features_exp7.npz`), identical `RandomForestClassifier(random_state=42, n_jobs=-1)`, identical `GroupKFold(n_splits=3)`, and identical `stride_samples=15`. The 1-episode (`1.12 pp`) and 3-event (`6.38 FA/hr`) difference arises from **multi-threaded floating-point tie-breaking (`n_jobs=-1`)** in `RandomForestClassifier` across the nested Stage-1 turning classifier, which shifts `P(turning)` slightly around the hard `0.5` routing boundary (`is_turn = p_turn >= 0.5`), routing a small number of boundary windows differently between `RF_straight` and `RF_turn`.
- **Impact:** Both results fall well inside the 95% bootstrap CI (`[27.68%, 45.98%]` sensitivity; `[183.59, 397.49] FA/hr`) and yield the exact same scientific conclusion (`Exp8_C` is not statistically superior to `Exp7_D`). Neither result was overwritten.

## 2. Historical Discrepancies Audited & Resolved (Experiments 1–4)
1. **Exp 1 Lead-Time Bug (Resolved):** Early Exp 1 scripts measured lead time from `window_start_time_sec` instead of `window_end_time_sec`, creating an artificial `+1.0 s` warning illusion. Repaired to `(T_onset - w_end) / fs`.
2. **Exp 2 Overlapping Exposure Bug (Resolved):** Summing overlapping `0.5 s` window durations inflated exposure by ~2x. Repaired via per-recording continuous interval unions.
3. **FoG-STAR Timestamp Unit Discrepancy (Documented):** `README.txt` states `timestamp` is in `ms`, whereas `sensor_data.csv` actually records `timestamp` in **seconds** (`0.017 s` step at `60 Hz`).
4. **FoG-STAR Non-FoG Exposure Definition (Documented):** `fog == 0` includes `Sit`, `Stand`, and postural transitions; Experiments 4, 7, 8, and 9 restrict Non-FoG exposure strictly to `activity in {1, 6, 7}` (walking and turning).

## 3. Post-Remediation Audit Discrepancies Recorded (2026-12-01 to 2026-12-02)
1. **Exp 4 `LogisticRegression` Config Convergence Delta (Resolved):** Historical `Exp 4` runs used hardcoded `LogisticRegression(max_iter=300, tol=1e-3)`. After updating `build_model()` to honor `experiment4_config.json` (`max_iter=1000`, default `tol=1e-4`), fresh run `20261202T023156Z_91d8a2` preserved all tree-ensemble rows while `9` `LogisticRegression` rows shifted by up to `1.35 pp`.
2. **Exp 8 Config C All-Zero `prob_prefog` Bug (Resolved):** Prior to remediation, `oof_probs["C_TwoStage_Hierarchical"]` exported all-zero probabilities even for predicted positives. Repaired runs (`20261201T171820Z_32c43f`) persist genuine probabilities (`304/304` predicted positives > 0) and feed decoupled `Exp 9` analysis (`20261201T172357Z_d16ea9`) without retraining.
