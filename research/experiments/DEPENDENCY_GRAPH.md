# Gait Guard AI — Experiment Dependency Graph & Data Contracts

This document maps the actual module imports, dataset inputs, configuration authority, manifest provenance, and isolated run outputs across **Experiments 1–10** under `research/experiments/`.

---

## 1. Execution Dependency DAG

```mermaid
flowchart TD
    DAPH["DAPHNET Raw Files under prototype/data/daphnet/... (64 Hz, left shank)"]
    FSTAR["FoG-STAR sensor_data.csv under prototype/data/FoG-star/ (60 Hz, ankleL)"]
    INIT["Historical initial_outputs/ (read-only for Exp 1 --from-saved)"]

    SHARED["Shared Infrastructure (shared/paths, shared/model_utils, run_manager, prediction_schema)"]

    E1["Exp 1: DAPHNET Baseline (research/experiments/outputs/runs/)"]
    E2["Exp 2: High-Res 0.5s Windowing (exp2_highres/runs/)"]
    E3["Exp 3: Chronological Personalization (exp3_personalization/runs/)"]
    E4["Exp 4: Cross-Dataset & Window Benchmark (exp4_dataset_window_benchmark/runs/)"]
    E5["Exp 5: False-Alarm Suppression (exp5_false_alarm_suppression/runs/)"]
    E6["Exp 6: Feature Engineering (exp6_feature_engineering/runs/)"]

    E7EXT["Exp 7A: Gyro/Turning Extraction (exp7_gyro_turning/runs/<extract_id>/)"]
    E7EVAL["Exp 7B: 16-Fold FoG-STAR Eval (exp7_gyro_turning/runs/<eval_id>/)"]
    E7REP["Exp 7C: Run Report Generator (<eval_dir>/reports/)"]

    E8["Exp 8: Turning-Aware Hierarchical Eval (exp8_turning_aware/runs/<run_id>/)"]
    E9["Exp 9: Decoupled Paired Analysis (exp9_robustness_validation/runs/<run_id>/)"]
    E10["Exp 10: Reproducibility & Live Audit (exp10_reproducibility_audit/audit_runs/)"]

    SHARED -.-> E1
    SHARED -.-> E2
    SHARED -.-> E3
    SHARED -.-> E4
    SHARED -.-> E5
    SHARED -.-> E6
    SHARED -.-> E7EXT
    SHARED -.-> E7EVAL
    SHARED -.-> E7REP
    SHARED -.-> E8
    SHARED -.-> E9
    SHARED -.-> E10

    DAPH --> E1
    INIT -.->|"Optional: --from-saved"| E1
    DAPH --> E2
    DAPH --> E3
    E2 -->|"Code import: audit & window helpers"| E3

    DAPH --> E4
    FSTAR --> E4
    DAPH --> E5
    E4 -->|"Code import: pipeline & build_model"| E5
    DAPH --> E6
    E4 -->|"Code import: pipeline & build_model"| E6
    E5 -->|"Code import: apply_causal_postprocessing & nested_inner_loso_select"| E6

    FSTAR --> E7EXT
    E4 -->|"Code import: window/run helpers"| E7EXT
    E6 -->|"Code import: freq/cross-axis features"| E7EXT

    E7EXT -->|"Artifact handoff: --cache-dir (npz, meta, provenance, manifest)"| E7EVAL
    E4 -->|"Code import: build_model"| E7EVAL
    E5 -->|"Code import: apply_causal_postprocessing"| E7EVAL
    E7EVAL -->|"--run-dir <eval_dir>"| E7REP

    E7EXT -->|"Artifact handoff: --cache-dir (npz, meta, provenance, manifest)"| E8
    E4 -->|"Code import: build_model"| E8
    E5 -->|"Code import: apply_causal_postprocessing"| E8

    E7EVAL -->|"Artifact handoff: D_AccGyro_Turning_132_RandomForest.csv"| E9
    E8 -->|"Artifact handoff: C_TwoStage_Hierarchical.csv"| E9

    E1 -.-> E10
    E2 -.-> E10
    E3 -.-> E10
    E4 -.-> E10
    E5 -.-> E10
    E6 -.-> E10
    E7EVAL -.->|"Validates manifest + recomputes D CSV"| E10
    E8 -.->|"Validates manifest + recomputes C CSV"| E10
    E9 -.-> E10
```

> **Note on `prototype/`:** Experiments 1–10 do **not** import Python modules from `prototype/src/`. Only `shared/paths.py` references `prototype/data/...` as the raw dataset location.

---

## 2. Shared Infrastructure Contracts

| Module | Responsibility | Key Invariants Enforced |
|---|---|---|
| `shared/paths.py` | Repo root, `prototype/data/` dataset discovery, and Exp 7 cache path resolution | Non-mutating, CWD-independent lookup via workspace markers |
| `shared/model_utils.py` | Class-safe positive probability extraction & single-class fold handling | Indexes `clf.classes_` for `positive_class=1`; never assumes `[:, 1]`; provides `SingleClassFallback` |
| `run_manager.py` | Isolated run dirs, source fingerprinting, and atomic manifests | Allocates `<exp_dir>/runs/<UTC_timestamp>_<uuid6>/`; validates `require_run_dir()` via resolved parent; computes SHA-256 hashes for both file and directory inputs (`sha256_file`, `sha256_dir`) plus all declared outputs |
| `prediction_schema.py` | Prediction table contract & paired alignment verification | Enforces `BASE_PREDICTION_COLUMNS` + `TURNING_PREDICTION_COLUMNS` when required, rejects all-zero `prob_prefog` alongside predicted positives (`allow_all_zero_prob=False`), checks sample-rate/timestamp coherence, and validates paired alignment across `y_true`, `fog_episode_id`, `fold_id`, and timestamps |

---

## 3. Experiment-by-Experiment Code Imports, Manifest Inputs & Output Locations

| Experiment | Canonical Entrypoint | Actual Module Imports | Manifest `inputs` Recorded | Authoritative Config | Output Run Location |
|---|---|---|---|---|---|
| **Exp 1** | `python -m research.experiments.prefog_baseline [--from-saved]` | `shared.paths`, `run_manager` | Live: `daphnet_dataset` (dir hash) <br>`--from-saved`: `loso_1s`, `loso_2s`, `source_json` | Inline / CLI args | `research/experiments/outputs/runs/<run_id>/` (leaves `initial_outputs/` read-only) |
| **Exp 2** | `python -m research.experiments.exp2_highres.prefog_exp2_highres` | `shared.paths`, `run_manager` | `daphnet_dataset` (dir hash over 17 `.txt` files) | Inline constants (`1.0s`, `2.0s`, `3.0s`) | `research/experiments/exp2_highres/runs/<run_id>/` |
| **Exp 3** | `python -m research.experiments.exp3_personalization.prefog_exp3_personalization` | `exp2_highres.prefog_exp2_highres`, `shared.paths`, `run_manager` | `daphnet_dataset` (dir hash) | Inline constants (`B0`–`B3`, `5.0s / 320 samples` purge) | `research/experiments/exp3_personalization/runs/<run_id>/` |
| **Exp 4** | `python -m research.experiments.exp4_dataset_window_benchmark.run_exp4_benchmark` | `exp4_pipeline`, `shared.paths`, `run_manager` | `config`, `daphnet_dataset`, `fogstar_sensor` | `experiment4_config.json` | `research/experiments/exp4_dataset_window_benchmark/runs/<run_id>/` |
| **Exp 5** | `python -m research.experiments.exp5_false_alarm_suppression.run_exp5_benchmark` | `exp4_pipeline`, `exp5_pipeline`, `shared.paths`, `shared.model_utils`, `run_manager` | `config`, `daphnet_dataset` | `experiment5_config.json` | `research/experiments/exp5_false_alarm_suppression/runs/<run_id>/` |
| **Exp 6** | `python -m research.experiments.exp6_feature_engineering.run_exp6_benchmark` | `exp4_pipeline`, `exp5_pipeline`, `run_exp5_benchmark`, `exp6_pipeline`, `shared.paths`, `shared.model_utils`, `run_manager` | `config`, `daphnet_dataset` | `experiment6_config.json` | `research/experiments/exp6_feature_engineering/runs/<run_id>/` |
| **Exp 7A (Extract)** | `python -m research.experiments.exp7_gyro_turning.exp7_feature_extraction [--output-dir PATH]` | `exp4_pipeline`, `exp6_pipeline`, `shared.paths`, `run_manager` | `fogstar_sensor` | Inline `extraction_cfg` (`exp7_v1.1`) | `research/experiments/exp7_gyro_turning/runs/<extract_id>/` (`features_exp7.npz`, `meta_exp7.csv`, `extraction_provenance.json`, `manifest.json`) |
| **Exp 7B (Eval)** | `python -m research.experiments.exp7_gyro_turning.exp7_evaluate [--cache-dir PATH] [--n-jobs N]` | `exp4_pipeline`, `exp5_pipeline`, `prediction_schema`, `shared.model_utils`, `shared.paths`, `run_manager` | `features_exp7`, `meta_exp7`, + `extraction_provenance` & `extraction_manifest` when present | Inline FoG-STAR 60 Hz / 3.0s spec | `research/experiments/exp7_gyro_turning/runs/<eval_id>/predictions/*.csv` + summary CSVs + `manifest.json` |
| **Exp 7C (Report)** | `python -m research.experiments.exp7_gyro_turning.exp7_report --run-dir PATH` | `run_manager.require_run_dir` | `<eval_dir>/manifest.json` & `<eval_dir>/exp7_results.csv` | Uses run outputs only | `<eval_dir>/reports/experiment7_report.md` + PNG plots |
| **Exp 8** | `python -m research.experiments.exp8_turning_aware.run_exp8_benchmark [--cache-dir PATH] [--n-jobs N]` | `exp4_pipeline`, `exp5_pipeline`, `exp8_pipeline`, `prediction_schema`, `shared.model_utils`, `shared.paths`, `run_manager` | `config`, `features_exp7`, `meta_exp7`, + `extraction_provenance` & `extraction_manifest` when present | `experiment8_config.json` | `research/experiments/exp8_turning_aware/runs/<run_id>/predictions/*.csv` + CSVs + plots + `manifest.json` |
| **Exp 9** | `python -m research.experiments.exp9_robustness_validation.exp9_analysis --exp7-pred PATH --exp8-pred PATH [--sampling-rate-hz 60.0]` | Default: `prediction_schema`, `exp4_pipeline` / `exp5_pipeline` eval helpers, `run_manager` (`--reproduce-legacy` also uses `exp8_pipeline`, `run_exp8_benchmark`, `model_utils`) | `exp7_predictions`, `exp8_predictions` | `experiment9_config.json` | `research/experiments/exp9_robustness_validation/runs/<run_id>/` |
| **Exp 10** | `python -m research.experiments.exp10_reproducibility_audit.exp10_audit` | `prediction_schema`, `run_manager`, `shared.paths`, `exp5_pipeline.apply_causal_postprocessing` | Reads historical outputs & all `<exp>/runs/*/manifest.json` | `experiment10_config.json` | `research/experiments/exp10_reproducibility_audit/audit_runs/<run_id>/` |

---

## 4. Schema & Verification Chain

1. **Extraction → Evaluation Cache Chain (`Exp 7A -> Exp 7B & Exp 8`)**:
   - Passing `--cache-dir <extract_dir>` avoids reading the historical root cache (`features_exp7.npz`, `meta_exp7.csv`), validates array-vs-CSV length parity (`11,687` windows across `16` manifestors), opens `.npz` archives in context managers, and chains both `extraction_provenance.json` and `manifest.json` hashes into downstream run manifests.
2. **Paired Prediction Contract (`Exp 7B & Exp 8 -> Exp 9 -> Exp 10`)**:
   - `Exp 9` validates schema & alignment between `Exp 7` (`D_AccGyro_Turning_132_RandomForest.csv`) and `Exp 8` (`C_TwoStage_Hierarchical.csv`) with zero retraining in default mode.
   - `Exp 10` strictly validates every declared `outputs` and `inputs` entry in `manifest.json` (failing on malformed or missing entries), separates `latest_run_id`/`latest_run_status` from `latest_completed_run_id`, and explicitly recomputes metrics on the exact Exp 9-paired artifacts (`D_AccGyro_Turning_132_RandomForest.csv` for Exp 7 and `C_TwoStage_Hierarchical.csv` for Exp 8), recording `recomputed_prediction_files`.
