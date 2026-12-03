# Gait Guard AI — Complete ML Research Execution Report (Experiments 1–10)

**Timestamp:** `2026-12-02T08:37+05:30` (`2026-12-02T03:07Z` UTC)  
**Scope:** End-to-end execution, validation, provenance verification, and historical comparison across all ten experiments (`Exp 1`–`Exp 10`) under `research/experiments/`.

---

## 1. Executive Summary & Protected Artifacts

All outstanding ML experiments (`Exp 1` live training, `Exp 2`, `Exp 3`, `Exp 4` complete 96-row grid + cross-dataset check, `Exp 5` rerun with provenance, `Exp 6` rerun with provenance) completed cleanly in isolated run directories, paired with the already-validated real-data extraction/evaluation chain (`Exp 7`–`Exp 9`) and audited via `Exp 10`.

- **Protected Historical Artifacts (Unchanged):** SHA-256 verification confirmed byte-for-byte preservation of:
  - [features_exp7.npz](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp7_gyro_turning/features_exp7.npz) (`a85b503cb7e3c0c2`)
  - [meta_exp7.csv](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp7_gyro_turning/meta_exp7.csv) (`5b3b7d58804ed411`)
  - [exp8_results.csv](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp8_turning_aware/exp8_results.csv) (`45174011583ab8fe`)
  - [reproducibility_matrix.csv](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp10_reproducibility_audit/reproducibility_matrix.csv) (`228b90b7f0a9663b`)
- **Shared Raw Dataset Digests Recorded in Manifests:**
  - `daphnet_dataset` (`17` files under `prototype/data/daphnet/dataset_fog_release/dataset`): aggregate SHA-256 prefix `d04eb8322b40b63a`
  - `fogstar_sensor` (`prototype/data/FoG-star/sensor_data.csv`): SHA-256 prefix `888875133fef386a`

---

## 2. Experiment-by-Experiment Execution Matrix

| Exp | Status | Latest Completed Run Directory | Verified Inputs & Provenance | Key Observed Metrics |
|---|---|---|---|---|
| **Exp 1** | Completed (fresh training) | `research/experiments/outputs/runs/20261202T022525Z_79c5b0` | `daphnet_dataset` (`d04eb8322b40b63a`), `outputs_valid=True`, `inputs_valid=True` | **1s LOSO:** `0/236` (`0.0%`, `15.11 FA/hr`, `4` onset-coincident); **2s LOSO:** `5/223` (`2.24%`, `1.00s` lead, `35.65 FA/hr`); **Holdout:** `0.0%` (`1s`), `2.44%` (`2s`). |
| **Exp 2** | Completed (full benchmark) | `research/experiments/exp2_highres/runs/20261202T022625Z_3fd369` | `daphnet_dataset` (`d04eb8322b40b63a`), `outputs_valid=True`, `inputs_valid=True` | **1s LOSO:** `0/236` (`0.0%`, `8.74 FA/hr`); **2s LOSO:** `24/223` (`10.76%`, `57.35 FA/hr`); **3s LOSO:** `73/206` (`35.44%`, `167.85 FA/hr`, `1.25s` median lead). |
| **Exp 3** | Completed (full sweep) | `research/experiments/exp3_personalization/runs/20261202T022827Z_e1b7cc` | `daphnet_dataset` (`d04eb8322b40b63a`), `outputs_valid=True`, `inputs_valid=True` | **3s Purged Chronological Split (`102` test eps, `1.7722 h`):** `B0` `37.25%` (`180.01 FA/hr`), `B1` `34.31%` (`148.97`), `B2` `35.29%` (`155.18`), `B3` `40.20%` (`156.31 FA/hr`, `1.50s` lead). |
| **Exp 4** | Completed (96-row grid + cross-dataset) | `research/experiments/exp4_dataset_window_benchmark/runs/20261202T023156Z_91d8a2` | `config` (`9cf5dbd166488a87`), `daphnet_dataset` (`d04eb8322b40b63a`), `fogstar_sensor` (`888875133fef386a`), `outputs_valid=True`, `inputs_valid=True` | **0.5s / 3s RF:** DAPHNET `35.44%` (`73/206`, `167.85 FA/hr`), FoG-STAR `25.84%` (`23/89`, `397.52 FA/hr`). Zero-shot 60 Hz mag transfer yields high FAs (`76.47`–`2080.32 FA/hr` at `2s`). |
| **Exp 5** | Completed (rerun with provenance) | `research/experiments/exp5_false_alarm_suppression/runs/20261202T025644Z_ac7e07` | `config`, `daphnet_dataset` (`d04eb8322b40b63a`), `outputs_valid=True`, `inputs_valid=True` | Baseline match (`206` / `73` / `35.44%` / `167.85 FA/hr`). Nested inner-LOSO caps: `<50`: `13.11%` (`42.86 FA/hr`, `0.75s` lead); `<20`: `5.34%` (`15.26 FA/hr`, `0.50s`); `<10`: `1.94%` (`11.69 FA/hr`). |
| **Exp 6** | Completed (rerun with provenance) | `research/experiments/exp6_feature_engineering/runs/20261202T030036Z_d0f2c7` | `config`, `daphnet_dataset` (`d04eb8322b40b63a`), `outputs_valid=True`, `inputs_valid=True` | Extracted `52,974` windows (`63.13s`); `Baseline_18 RF` matches Exp 4 (`matches=True`). `Combined_All_63 RF`: `23.79%` (`53.57 FA/hr`) at `1of1`; `5.83%` (`8.77 FA/hr`) at `2of3`; Nested `<20` cap `12.14%` (`16.23 FA/hr`). |
| **Exp 7A (Extract)** | Validated (reused real-data run) | `research/experiments/exp7_gyro_turning/runs/20261201T171720Z_b4c428` | `fogstar_sensor` (`888875133fef386a`), `outputs_valid=True`, `inputs_valid=True` | `11,687` windows across `16` manifestors, `65` recordings, `89` pre-FoG episodes; SHA-256 & arrays match historical cache byte-for-byte. |
| **Exp 7B/C (Eval & Report)** | Validated (reused real-data run) | `research/experiments/exp7_gyro_turning/runs/20261201T171804Z_62901f` | `features_exp7`, `meta_exp7`, `extraction_provenance`, `extraction_manifest`, `outputs_valid=True` | `D_AccGyro_Turning_132_RandomForest.csv`: `28.09%` (`25/89`), `240.21 FA/hr`, `2.50s` median lead (`1of1`). |
| **Exp 8** | Validated (reused real-data run) | `research/experiments/exp8_turning_aware/runs/20261201T171820Z_32c43f` | `config`, `features_exp7`, `meta_exp7`, `extraction_provenance`, `extraction_manifest`, `outputs_valid=True` | `C_TwoStage_Hierarchical.csv`: `304/304` non-zero predicted-positive `prob_prefog`; `37.08%` (`33/89`, CI `[27.68, 45.98]`), `291.23 FA/hr` (`1of1`); `8.99%` (`8/89`), `46.77 FA/hr` (`causal_2of3`). |
| **Exp 9** | Validated (reused decoupled run) | `research/experiments/exp9_robustness_validation/runs/20261201T172357Z_d16ea9` | `exp7_predictions`, `exp8_predictions` (`models_retrained=False`), `outputs_valid=True` | `Exp8_C` vs `Exp7_D`: `delta_sens = +8.51 pp` (CI `[-4.76, +20.00]`), `delta_fa = +52.55 FA/hr` (CI `[-9.80, +111.22]`) at `1of1`; `+4.31 pp` (`[0.00, +8.79]`) at `causal_2of3`. |
| **Exp 10** | Completed (fresh live audit) | `research/experiments/exp10_reproducibility_audit/audit_runs/20261202T030603393655Z_fc3c9f` | Audits all live runs across Exp 1–9 (`models_retrained=False`) | **All 9 experiments (`Exp 1`–`Exp 9`):** `latest_run_status=completed`, `manifest_hashes_valid=True`, `manifest_inputs_valid=True`, `dataset_provenance_recorded=True`, `Exp 7` & `Exp 8` predictions schema-valid & recomputed. |

---

## 3. Historical vs. Fresh Comparison & Explanation of Differences

1. **Exact Reproduction (`Exp 1`, `Exp 2`, `Exp 3`, `Exp 5`, `Exp 6`, `Exp 7`):**
   - `Exp 1`, `Exp 2`, `Exp 3`, `Exp 5`, `Exp 6`, and `Exp 7` matched their historical sensitivity, false-alarm, episode, and exposure metrics across all evaluated horizons and budgets.
2. **Explained Difference in `Exp 4` (`9` of `96` rows):**
   - Across `RandomForest`, `ExtraTrees`, and `HistGradientBoosting` (`87` rows total including unsupported `2.0s` / `1.0s`), results matched historical `benchmark_results.csv`.
   - Exactly **`9` rows**—all **`LogisticRegression`**—shifted slightly (maximum absolute sensitivity difference **`1.35 pp`**, e.g., DAPHNET `0.25s/2.0s`: `88.34%` → `89.69%`; FoG-STAR `1.0s/3.0s`: `55.06%` → `56.18%`).
   - **Cause:** The repaired `build_model()` now honors `experiment4_config.json` (`max_iter=1000`, default `tol=1e-4`), whereas the historical run used a hardcoded `max_iter=300, tol=1e-3`.
3. **Explained Difference in `Exp 8` (`Config C` probability & boundary counts):**
   - Historical `exp8_turning_aware` runs suffered from all-zero `prob_prefog` on `C_TwoStage_Hierarchical`; the fresh run emits genuine probabilities (`304/304` predicted positives > 0, max `0.919241`), while minor tree tie-breaking near `P(turn) = 0.5` under `n_jobs=-1` accounts for slight variance (`291.23` vs `289.11 FA/hr` at `1of1`; `8.99%` vs `10.11%` at `2of3`).

---

## 4. Remaining Limitations

1. **Non-Clinical Retrospective Performance:** Even with richer 63-feature representations (`Exp 6`: `12.14%` sensitivity at `16.23 FA/hr` under nested `<20 FA/hr`), `5.0s`-purged personalization (`Exp 3`: `40.20%` at `156.31 FA/hr`), and turning-aware two-stage routing on FoG-STAR (`Exp 8`/`Exp 9`: non-significant `+8.51 pp` CI `[-4.76, +20.00]`), advance prediction sensitivity at low false-alarm caps remains insufficient for standalone clinical deployment.
2. **Single-Environment Execution:** `Exp 10` keeps `independent_reproduction_claimed = "No"` across `Exp 1`–`Exp 9` because all runs were executed within the same workspace/environment rather than by an independent external lab.
3. **Dataset & Exposure Constraints:** DAPHNET lacks gyroscope channels (`Exp 7`/`Exp 8` inapplicable), and FoG-STAR valid gait/turning non-FoG exposure totals only `0.4704 h` across `16` manifestors (`89` episodes), widening bootstrap confidence intervals.
