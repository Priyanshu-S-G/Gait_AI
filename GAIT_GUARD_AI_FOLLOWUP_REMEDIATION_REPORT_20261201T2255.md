# Gait Guard AI — Follow-Up Remediation & Verification Report

**Timestamp:** `2026-12-01T22:55+05:30` (`2026-12-01T17:25Z` UTC)  
**Scope:** Targeted remediation of Exp 8 asymmetric bootstrap CI plotting, real-data Exp 7 extraction → Exp 7 evaluation → Exp 8 provenance handoff, dataset input hashing across Exp 1–6, Exp 10 manifest/status/metric recomputation fixes, `DEPENDENCY_GRAPH.md` corrections, and regression/smoke validation.

---

## 1. Exact Changes Implemented

### 1.1 Exp 8 Asymmetric Bootstrap CI Plotting
- **[run_exp8_benchmark.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp8_turning_aware/run_exp8_benchmark.py)**
  - Added `plot_exp8_tradeoff_ci()` and replaced `ax.errorbar(...)` with direct interval rendering between `[ci_low, ci_high]` bounds (vertical/horizontal interval lines, end caps, dotted connector when a percentile bound lies outside the point estimate, and scatter markers) so one-sided bootstrap CIs never raise negative error-bar `ValueError`.
  - Chained `extraction_provenance.json` and `manifest.json` from `--cache-dir` into `start_run()` and `write_run_manifest()` when present.

### 1.2 Dataset Provenance & Directory Hashing
- **[run_manager.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/run_manager.py)**
  - Added `sha256_dir()` and updated `write_run_manifest()` `inputs` inventory so directories compute deterministic aggregate SHA-256 digests, `file_count`, `size_bytes`, and per-file SHA-256 entries alongside single-file inputs.
- **Experiment Dataset Input Wiring (`start_run()` + `write_run_manifest()`):**
  - **[prefog_baseline.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/prefog_baseline.py)**: Added `inputs={"daphnet_dataset": DATA_DIR}` to live Exp 1 runs (`--from-saved` already hashes saved prediction CSVs and source JSON).
  - **[prefog_exp2_highres.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp2_highres/prefog_exp2_highres.py)**: Added `inputs={"daphnet_dataset": DATA_DIR}`.
  - **[prefog_exp3_personalization.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp3_personalization/prefog_exp3_personalization.py)**: Added `inputs={"daphnet_dataset": exp2.DATA_DIR}`.
  - **[run_exp4_benchmark.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp4_dataset_window_benchmark/run_exp4_benchmark.py)**: Added `"daphnet_dataset": DAPHNET_DIR` alongside `"config"` and `"fogstar_sensor"` across `start_run()`, completed manifest, and failed manifest.
  - **[run_exp5_benchmark.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp5_false_alarm_suppression/run_exp5_benchmark.py)**: Added `"daphnet_dataset": DAPHNET_DIR` alongside `"config"`.
  - **[run_exp6_benchmark.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp6_feature_engineering/run_exp6_benchmark.py)**: Added `"daphnet_dataset": DAPHNET_DIR` alongside `"config"`.
  - **[exp7_evaluate.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp7_gyro_turning/exp7_evaluate.py)**: Chains `"extraction_provenance"` and `"extraction_manifest"` into `inputs` when present inside `--cache-dir`.

### 1.3 Exp 10 Strict Manifest Validation, Run Status Surfacing & Exact Recomputation
- **[exp10_audit.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/exp10_reproducibility_audit/exp10_audit.py)**
  - Added `validate_manifest_outputs()` validating **every** declared `outputs` entry strictly (no filter skipping malformed entries; rejects non-dicts, missing `"path"`, non-64-hex `"sha256"`, missing files, `size_bytes` mismatches, or SHA-256 mismatches).
  - Added `validate_manifest_inputs()` validating declared file/directory input hashes and surfacing `manifest_inputs_valid` and `dataset_provenance_recorded`.
  - Updated `discover_latest_runs()` and `build_live_evidence_audit()` to sort runs by `(created_utc, dir_name)` and surface `latest_run_id` and `latest_run_status` separately from `latest_completed_run_id` (plus warning in `evidence_classification` when the latest run did not complete).
  - Replaced `pred_files[-1]` selection with explicit Exp 9-paired targets (`primary_predictions`: `D_AccGyro_Turning_132_RandomForest.csv` for Exp 7 and `C_TwoStage_Hierarchical.csv` for Exp 8) and added column `recomputed_prediction_files`.

### 1.4 Dependency Documentation & New Tests
- **[DEPENDENCY_GRAPH.md](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/DEPENDENCY_GRAPH.md)**: Removed inaccurate `prototype/src` dependency claims, updated Mermaid edges to distinguish dataset reads vs Python imports vs artifact handoffs, and fixed Exp 2/Exp 3 run paths (`exp2_highres/runs/`, `exp3_personalization/runs/`).
- **[test_regression_fixes.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/tests/test_regression_fixes.py)**: Added `test_exp8_asymmetric_one_sided_bootstrap_ci_plot`, `test_dataset_provenance_directory_hashing_and_runner_wiring`, and `test_exp10_strict_manifest_status_and_exact_prediction_recomputation`.
- **[test_smoke_pipeline.py](file:///c:/Users/Priyanshu/ML%20projects/gait-ai/research/experiments/tests/test_smoke_pipeline.py)**: Updated Stage 3 smoke assertions to verify `manifest_inputs_valid`, `dataset_provenance_recorded`, and exact `recomputed_prediction_files` (`D_AccGyro_Turning_132_RandomForest.csv` and `C_TwoStage_Hierarchical.csv`).

---

## 2. Test & Static Verification Results

| Check | Scope | Result |
|---|---|---|
| `.\prototype\.venv\Scripts\python.exe -m compileall -q research/experiments` | All Python modules under `research/experiments/` | Exited `0` |
| `.\prototype\.venv\Scripts\python.exe -m unittest discover -t . -s research/experiments -p "test_*.py" -v` | Unit, path, package import, regression, and synthetic Exp 7 → Exp 8 → Exp 9 → Exp 10 E2E smoke test | **`Ran 41 tests in 29.711s — OK`** (`0` failures, `0` errors, `0` skips) |
| `.\prototype\.venv\Scripts\python.exe -m unittest discover -s prototype/tests -p "test_prefog_*.py" -v` | Prototype causal evaluation baseline tests | **`Ran 43 tests in 1.077s — OK`** (`0` failures, `0` errors, `0` skips) |
| Protected artifact SHA-256 check | `features_exp7.npz`, `meta_exp7.csv`, `exp8_results.csv`, `reproducibility_matrix.csv` | **Matched `True`** (`a85b503cb7e3c0c2`, `5b3b7d58804ed411`, `45174011583ab8fe`, `228b90b7f0a9663b`) |

---

## 3. Real-Data Exp 7 Extraction → Evaluation → Exp 8 → Exp 9 → Exp 10 Handoff

1. **Isolated Real-Data Feature Extraction (`Exp7_Feature_Extraction`)**
   - Run dir: `research/experiments/exp7_gyro_turning/runs/20261201T171720Z_b4c428`
   - Extracted `11,687` windows (`16` participants, `65` recordings, `89` pre-FoG episodes) from `prototype/data/FoG-star/sensor_data.csv` (`dataset_sha256: 888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477`).
   - Verified `manifest.json` outputs (`True`), inputs (`inputs_valid: True`, `dataset_provenance_recorded: True`), `extraction_provenance.json`, row alignment (`11687 == 11687`), array equality (`True` across all 6 `.npz` arrays vs root cache), and exact SHA-256 digests (`features_sha256: a85b503cb7e3c0c2...`, `meta_sha256: 5b3b7d58804ed411...`).
2. **Exp 7 Evaluation & Report (`--cache-dir ...20261201T171720Z_b4c428`)**
   - Run dir: `research/experiments/exp7_gyro_turning/runs/20261201T171804Z_62901f` (report written under `reports/`)
   - Manifest inputs record `features_exp7`, `meta_exp7`, `extraction_provenance` (`08d55e948875111d`), and `extraction_manifest` (`2c3e836fb35a744e`).
3. **Exp 8 Benchmark (`--cache-dir ...20261201T171720Z_b4c428`)**
   - Run dir: `research/experiments/exp8_turning_aware/runs/20261201T171820Z_32c43f`
   - Manifest inputs record `config`, `features_exp7`, `meta_exp7`, `extraction_provenance`, and `extraction_manifest`; `plot_exp8_tradeoff_ci.png` generated via `plot_exp8_tradeoff_ci()`.
   - `C_TwoStage_Hierarchical` verified `304/304` non-zero `prob_prefog` for predicted positives (`max = 0.919241`), achieving `37.08%` sensitivity (`33/89`, 95% CI `[27.68, 45.98]`) and `291.23 FA/hr` (CI `[191.10, 400.10]`) at `single_window_1of1`, and `8.99%` (`8/89`) / `46.77 FA/hr` at `causal_2of3`.
4. **Exp 9 Decoupled Analysis**
   - Run dir: `research/experiments/exp9_robustness_validation/runs/20261201T172357Z_d16ea9` (`models_retrained=False`)
   - Paired comparison (`Exp7_D` vs `Exp8_C`): `delta_sens_mean_pp = 8.51` (CI `[-4.76, 20.00]`) and `delta_fa_mean_hr = 52.55` (CI `[-9.80, 111.22]`) at `1of1`; `4.31` pp (`[0.00, 8.79]`) and `0.37 FA/hr` (`[-13.96, 19.31]`) at `causal_2of3`.
5. **Exp 10 Live Evidence Audit**
   - Audit dir: `research/experiments/exp10_reproducibility_audit/audit_runs/20261201T172423869019Z_9373f0` (`models_retrained=False`)
   - Verified `Exp 7` (`D_AccGyro_Turning_132_RandomForest.csv: sens=28.09%, FA/hr=240.21`), `Exp 8` (`C_TwoStage_Hierarchical.csv: sens=37.08%, FA/hr=291.23`), and `Exp 9` with `manifest_hashes_valid=True`, `manifest_inputs_valid=True`, `dataset_provenance_recorded=True`.

---

## 4. Remaining Limitations

1. **Pre-Edit Stage 4 Exp 5 / Exp 6 Run Manifests on Disk:** The earlier Stage 4 runs (`20261201T160616Z_b08c45` for Exp 5, `20261201T161013Z_0682ce` for Exp 6) ran prior to adding `daphnet_dataset` input wiring, so Exp 10 accurately reports `dataset_provenance_recorded=False` for those two existing runs (`Exp 5` and `Exp 6` source runners are now updated and regression-tested, and were not re-executed to avoid unrelated full reruns).
2. **Unexecuted Heavy Benchmarks (`Exp 2`, `Exp 3`, `Exp 4`, live `Exp 1`):** Full training sweeps for Exp 1 (live), Exp 2, Exp 3, and Exp 4 were not run (`Exp 10` reports `Exp 2–4` as `runs_found=0` / `Historical files present (no fresh run executed)`). Their dataset provenance wiring in `start_run()` / `write_run_manifest()` was verified via unit tests and static checks rather than full runtime execution.
3. **Tree Thread Nondeterminism (`Exp 8` `n_jobs=-1`):** Minor boundary count shifts (`304` vs `308` positive predictions and `46.77` vs `53.14 FA/hr` under `causal_2of3` in Config C) reflect known `n_jobs=-1` thread tie-breaking near the `0.5` probability threshold unless `--n-jobs 1` is passed.
4. **Independent External Reproduction:** `independent_reproduction_claimed` remains `"No"` across Exp 1–9 in Exp 10.
