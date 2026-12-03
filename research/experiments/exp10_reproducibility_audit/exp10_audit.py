"""
Experiment 10 — Reproducibility and Final Evidence Audit Script
Zero model training. Audits Experiments 1-9 historical artifacts AND discovers
latest executed runs (`runs/*/manifest.json`), validates prediction schemas, and
recomputes metrics from saved predictions where available without conflating
file presence with independent reproduction.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional
import datetime
import hashlib
import json
import os
import platform
import sys
import uuid
import pandas as pd

from research.experiments.prediction_schema import validate_prediction_df
from research.experiments.run_manager import compute_source_fingerprint, sha256_dir
from research.experiments.shared.paths import EXPERIMENTS_ROOT, get_repo_root

EXP10_DIR = Path(__file__).resolve().parent
EXPS_DIR = EXPERIMENTS_ROOT
ROOT_DIR = get_repo_root(Path(__file__))


EXPECTED = {
    1: [(ROOT_DIR / "research/experiments/initial_outputs/prefog_experiment_report.md")],
    2: [(EXPS_DIR / "exp2_highres/prefog_exp2_highres.py"), (EXPS_DIR / "exp2_highres/metrics_summary.json")],
    3: [(EXPS_DIR / "exp3_personalization/prefog_exp3_personalization.py"), (EXPS_DIR / "exp3_personalization/metrics_summary.json")],
    4: [(EXPS_DIR / "exp4_dataset_window_benchmark/exp4_pipeline.py"), (EXPS_DIR / "exp4_dataset_window_benchmark/benchmark_results.csv")],
    5: [(EXPS_DIR / "exp5_false_alarm_suppression/exp5_pipeline.py"), (EXPS_DIR / "exp5_false_alarm_suppression/nested_loso_operating_points.csv")],
    6: [(EXPS_DIR / "exp6_feature_engineering/exp6_pipeline.py"), (EXPS_DIR / "exp6_feature_engineering/feature_comparison.csv")],
    7: [(EXPS_DIR / "exp7_gyro_turning/exp7_evaluate.py"), (EXPS_DIR / "exp7_gyro_turning/exp7_results.csv")],
    8: [(EXPS_DIR / "exp8_turning_aware/run_exp8_benchmark.py"), (EXPS_DIR / "exp8_turning_aware/exp8_results.csv")],
    9: [(EXPS_DIR / "exp9_robustness_validation/exp9_analysis.py"), (EXPS_DIR / "exp9_robustness_validation/exp9_bootstrap_results.csv")],
}

EXPERIMENT_SPECS: Dict[int, Dict[str, Any]] = {
    1: {"dir": EXPS_DIR / "outputs", "source": [EXPS_DIR / "prefog_baseline.py"], "config": [], "historical": [EXPS_DIR / "initial_outputs/metrics_summary.json", EXPS_DIR / "initial_outputs/prefog_experiment_report.md"]},
    2: {"dir": EXPS_DIR / "exp2_highres", "source": [EXPS_DIR / "exp2_highres/prefog_exp2_highres.py"], "config": [], "historical": [EXPS_DIR / "exp2_highres/metrics_summary.json"]},
    3: {"dir": EXPS_DIR / "exp3_personalization", "source": [EXPS_DIR / "exp3_personalization/prefog_exp3_personalization.py"], "config": [], "historical": [EXPS_DIR / "exp3_personalization/metrics_summary.json"]},
    4: {"dir": EXPS_DIR / "exp4_dataset_window_benchmark", "source": [EXPS_DIR / "exp4_dataset_window_benchmark/exp4_pipeline.py", EXPS_DIR / "exp4_dataset_window_benchmark/run_exp4_benchmark.py"], "config": [EXPS_DIR / "exp4_dataset_window_benchmark/experiment4_config.json"], "historical": [EXPS_DIR / "exp4_dataset_window_benchmark/benchmark_results.csv"]},
    5: {"dir": EXPS_DIR / "exp5_false_alarm_suppression", "source": [EXPS_DIR / "exp5_false_alarm_suppression/exp5_pipeline.py", EXPS_DIR / "exp5_false_alarm_suppression/run_exp5_benchmark.py"], "config": [EXPS_DIR / "exp5_false_alarm_suppression/experiment5_config.json"], "historical": [EXPS_DIR / "exp5_false_alarm_suppression/nested_loso_operating_points.csv"]},
    6: {"dir": EXPS_DIR / "exp6_feature_engineering", "source": [EXPS_DIR / "exp6_feature_engineering/exp6_pipeline.py", EXPS_DIR / "exp6_feature_engineering/run_exp6_benchmark.py"], "config": [EXPS_DIR / "exp6_feature_engineering/experiment6_config.json"], "historical": [EXPS_DIR / "exp6_feature_engineering/feature_comparison.csv"]},
    7: {"dir": EXPS_DIR / "exp7_gyro_turning", "source": [EXPS_DIR / "exp7_gyro_turning/exp7_feature_extraction.py", EXPS_DIR / "exp7_gyro_turning/exp7_evaluate.py", EXPS_DIR / "exp7_gyro_turning/exp7_report.py"], "config": [], "historical": [EXPS_DIR / "exp7_gyro_turning/exp7_results.csv"], "primary_predictions": ["D_AccGyro_Turning_132_RandomForest.csv"]},
    8: {"dir": EXPS_DIR / "exp8_turning_aware", "source": [EXPS_DIR / "exp8_turning_aware/exp8_pipeline.py", EXPS_DIR / "exp8_turning_aware/run_exp8_benchmark.py"], "config": [EXPS_DIR / "exp8_turning_aware/experiment8_config.json"], "historical": [EXPS_DIR / "exp8_turning_aware/exp8_results.csv"], "primary_predictions": ["C_TwoStage_Hierarchical.csv"]},
    9: {"dir": EXPS_DIR / "exp9_robustness_validation", "source": [EXPS_DIR / "exp9_robustness_validation/exp9_analysis.py"], "config": [EXPS_DIR / "exp9_robustness_validation/experiment9_config.json"], "historical": [EXPS_DIR / "exp9_robustness_validation/exp9_bootstrap_results.csv"]},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_evidence_matrix() -> pd.DataFrame:
    """Inventory artifact presence only; does not claim recomputation or retraining."""
    rows = []
    for number, paths in EXPECTED.items():
        present = [p for p in paths if p.is_file()]
        missing = [str(p.relative_to(ROOT_DIR)) for p in paths if not p.is_file()]
        rows.append({
            "experiment": f"Exp {number}",
            "evidence_level": "Files present" if not missing else "Unavailable / unverified",
            "expected_files": len(paths),
            "present_files": len(present),
            "missing_files": "; ".join(missing),
            "internal_consistency": "Not checked",
            "metrics_recomputed_from_predictions": "No",
            "reproduced_by_retraining": "No",
            "leakage_status": "Not inferred from file presence",
            "timestamp_status": "Not checked",
            "checks_executed": "Expected artifact existence only",
        })
    return pd.DataFrame(rows)


def _is_valid_sha256_hex(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(ch in "0123456789abcdef" for ch in val.lower())
    )


def validate_manifest_outputs(manifest: Any) -> bool:
    """Strictly validates every declared output entry in manifest.json; malformed entries fail."""
    if not isinstance(manifest, dict):
        return False
    outs = manifest.get("outputs")
    if not isinstance(outs, dict) or len(outs) == 0:
        return False
    for key, entry in outs.items():
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            return False
        path_str = entry.get("path")
        expected_sha = entry.get("sha256")
        if not isinstance(path_str, str) or not path_str or not _is_valid_sha256_hex(expected_sha):
            return False
        p = Path(path_str)
        if not p.is_file():
            return False
        if "size_bytes" in entry:
            sz = entry.get("size_bytes")
            if not isinstance(sz, int) or isinstance(sz, bool) or sz != p.stat().st_size:
                return False
        if sha256_file(p) != expected_sha.lower():
            return False
    return True


def validate_manifest_inputs(manifest: Any) -> Dict[str, bool]:
    """Validates declared manifest input entries and whether non-config dataset provenance exists."""
    if not isinstance(manifest, dict):
        return {"inputs_valid": False, "dataset_provenance_recorded": False}
    ins = manifest.get("inputs")
    if not isinstance(ins, dict) or len(ins) == 0:
        return {"inputs_valid": False, "dataset_provenance_recorded": False}
    for key, entry in ins.items():
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            return {"inputs_valid": False, "dataset_provenance_recorded": False}
        if entry.get("exists") is not True:
            return {"inputs_valid": False, "dataset_provenance_recorded": False}
        path_str = entry.get("path")
        expected_sha = entry.get("sha256")
        if not isinstance(path_str, str) or not path_str or not _is_valid_sha256_hex(expected_sha):
            return {"inputs_valid": False, "dataset_provenance_recorded": False}
        p = Path(path_str)
        kind = entry.get("kind")
        if kind == "directory" or (kind is None and p.is_dir()):
            if not p.is_dir():
                return {"inputs_valid": False, "dataset_provenance_recorded": False}
            if sha256_dir(p)["sha256"] != expected_sha.lower():
                return {"inputs_valid": False, "dataset_provenance_recorded": False}
        else:
            if not p.is_file() or sha256_file(p) != expected_sha.lower():
                return {"inputs_valid": False, "dataset_provenance_recorded": False}
    has_non_config = any(k != "config" for k in ins.keys())
    return {"inputs_valid": True, "dataset_provenance_recorded": has_non_config}


def discover_latest_runs(exp_num: int) -> Dict[str, Any]:
    """Discovers executed runs under <exp_dir>/runs/ and selects the latest and latest-completed manifests."""
    spec = EXPERIMENT_SPECS[exp_num]
    runs_dir = Path(spec["dir"]) / "runs"
    if not runs_dir.is_dir():
        return {
            "runs_found": 0,
            "latest_run": None,
            "latest_run_id": "none",
            "latest_run_status": "no_runs_recorded",
            "latest_completed_run": None,
            "status": "no_runs_recorded",
        }

    run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], key=lambda d: d.name)
    if not run_dirs:
        return {
            "runs_found": 0,
            "latest_run": None,
            "latest_run_id": "none",
            "latest_run_status": "no_runs_recorded",
            "latest_completed_run": None,
            "status": "no_runs_recorded",
        }

    parsed_infos = []
    for rd in run_dirs:
        mp = rd / "manifest.json"
        m = None
        if mp.is_file():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                m = {"status": "corrupt_manifest"}
        created_key = ""
        if isinstance(m, dict) and isinstance(m.get("created_utc"), str):
            created_key = m["created_utc"]
        parsed_infos.append({
            "run_dir": rd,
            "run_id": rd.name,
            "manifest": m,
            "status": (m or {}).get("status", "unmanifested") if isinstance(m, dict) else "corrupt_manifest",
            "_sort_key": (created_key, rd.name),
        })

    parsed_infos.sort(key=lambda x: x["_sort_key"])
    completed = [info for info in parsed_infos if info["status"] == "completed"]
    latest_info = parsed_infos[-1]
    return {
        "runs_found": len(parsed_infos),
        "latest_run": latest_info,
        "latest_run_id": latest_info["run_id"],
        "latest_run_status": latest_info["status"],
        "latest_completed_run": completed[-1] if completed else None,
        "status": latest_info["status"],
    }


def build_live_evidence_audit() -> pd.DataFrame:
    """
    Audits live repository state per experiment, strictly distinguishing source/config presence,
    historical artifacts, latest run status vs latest completed run/manifest, schema validation,
    and exact Exp9-paired saved-prediction recomputation without conflating file presence with reproduction.
    """
    from research.experiments.exp5_false_alarm_suppression.exp5_pipeline import apply_causal_postprocessing

    rows: List[Dict[str, Any]] = []
    for num, spec in EXPERIMENT_SPECS.items():
        src_ok = all(Path(p).is_file() for p in spec["source"])
        cfg_paths = spec["config"]
        cfg_ok = all(Path(p).is_file() for p in cfg_paths) if cfg_paths else "N/A (inline config)"
        hist_ok = all(Path(p).is_file() for p in spec["historical"])
        run_info = discover_latest_runs(num)
        comp = run_info["latest_completed_run"]

        latest_run_id = run_info["latest_run_id"]
        latest_run_status = run_info["latest_run_status"]
        latest_id = comp["run_id"] if comp else "none"
        manifest_valid = False
        inputs_valid = False
        dataset_provenance = False
        pred_valid = "No predictions"
        recomputed = "No"
        recomputed_files: List[str] = []
        recomputed_summary = ""

        if comp and isinstance(comp["manifest"], dict):
            m = comp["manifest"]
            manifest_valid = validate_manifest_outputs(m)
            in_check = validate_manifest_inputs(m)
            inputs_valid = in_check["inputs_valid"]
            dataset_provenance = in_check["dataset_provenance_recorded"]

            pred_dir = Path(comp["run_dir"]) / "predictions"
            pred_files = sorted(pred_dir.glob("*.csv")) if pred_dir.is_dir() else []
            if pred_files:
                all_schema_ok = True
                schema_err = ""
                for pf in pred_files:
                    try:
                        df_p = pd.read_csv(pf)
                        validate_prediction_df(df_p, require_turning_cols=(num == 8), allow_all_zero_prob=False)
                    except Exception as exc:
                        all_schema_ok = False
                        schema_err = f"{pf.name}: {exc}"
                        break
                pred_valid = "Yes" if all_schema_ok else f"Failed ({schema_err})"
                if all_schema_ok:
                    target_names = spec.get("primary_predictions")
                    if target_names:
                        targets = [pred_dir / name for name in target_names]
                        missing_targets = [t.name for t in targets if not t.is_file()]
                        if missing_targets:
                            targets = []
                            recomputed_summary = f"Missing expected target prediction file(s): {', '.join(missing_targets)}"
                    else:
                        targets = pred_files

                    summaries = []
                    for pf in targets:
                        df_sample = pd.read_csv(pf)
                        if "fog_onset_sec" in df_sample.columns and "window_start_sec" in df_sample.columns:
                            raw_w = (df_sample["y_pred"].to_numpy() == 1).astype(int)
                            meta_sub = df_sample.copy()
                            meta_sub["actual_class"] = df_sample["y_true"].to_numpy()
                            rec = apply_causal_postprocessing(meta_sub, raw_w, k=1, n=1, cooldown_sec=0.0, stride_samples=15)
                            recomputed_files.append(pf.name)
                            summaries.append(f"{pf.name}: sens={rec['episode_sensitivity_pct']}%, FA/hr={rec['false_warnings_per_hour']}")
                    if recomputed_files:
                        recomputed = "Yes"
                        recomputed_summary = "; ".join(summaries)

        if run_info["runs_found"] == 0:
            ev_class = "Historical files present (no fresh run executed)" if (src_ok and hist_ok) else "Unavailable / incomplete"
        elif comp is None:
            ev_class = f"Latest run did not complete ({latest_run_status})"
        else:
            if recomputed == "Yes":
                base_cls = "Run manifest valid & metrics recomputed from saved predictions" if manifest_valid else "Metrics recomputed (manifest output validation failed)"
            elif manifest_valid:
                base_cls = "Executed run manifest & output hashes valid"
            else:
                base_cls = "Executed run present (manifest verification failed)"
            if latest_run_id != latest_id:
                ev_class = f"{base_cls} (warning: latest run {latest_run_id} status={latest_run_status})"
            else:
                ev_class = base_cls

        rows.append({
            "experiment": f"Exp {num}",
            "source_code_exists": src_ok,
            "config_exists": cfg_ok,
            "historical_outputs_exist": hist_ok,
            "runs_found": run_info["runs_found"],
            "latest_run_id": latest_run_id,
            "latest_run_status": latest_run_status,
            "latest_completed_run_id": latest_id,
            "manifest_hashes_valid": manifest_valid,
            "manifest_inputs_valid": inputs_valid,
            "dataset_provenance_recorded": dataset_provenance,
            "predictions_schema_valid": pred_valid,
            "metrics_recomputed_from_predictions": recomputed,
            "recomputed_prediction_files": "; ".join(recomputed_files) if recomputed_files else "none",
            "recomputed_summary": recomputed_summary,
            "independent_reproduction_claimed": "No",
            "evidence_classification": ev_class,
        })
    return pd.DataFrame(rows)


def build_artifact_manifest() -> pd.DataFrame:
    records = []
    for number, paths in EXPECTED.items():
        for path in paths:
            exists = path.is_file()
            records.append({
                "experiment": f"Exp {number}",
                "path": str(path.relative_to(ROOT_DIR)),
                "exists": exists,
                "size_bytes": path.stat().st_size if exists else "unavailable",
                "sha256": sha256_file(path) if exists else "unavailable",
            })
    return pd.DataFrame(records)


def build_run_metadata(output_dir: Path, *, metrics_recomputed: bool = False) -> dict:
    fp = compute_source_fingerprint([EXPS_DIR])
    return {
        "audit": "Exp10 artifact and live-run evidence audit",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "code_revision": fp["short_id"],
        "source_fingerprint": fp,
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "metrics_recomputed_from_saved_predictions": metrics_recomputed,
        "models_retrained": False,
        "output_artifacts": {
            p.name: sha256_file(p) for p in output_dir.iterdir() if p.is_file() and p.name != "run_metadata.json"
        },
    }


def create_output_dir() -> Path:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = EXP10_DIR / "audit_runs" / f"{stamp}_{uuid.uuid4().hex[:6]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def build_master_table() -> pd.DataFrame:
    rows = [
        {
            "experiment": "Exp 1",
            "research_question": "Baseline 1.0 s non-overlapping single-sensor FoG prediction",
            "dataset": "DAPHNET",
            "participants": "8 manifestors (LOSO) + S08/S09 holdout",
            "eligible_episodes": "236 (1s) / 223 (2s)",
            "nonfog_exposure_h": "3.18 (1s) / 3.11 (2s)",
            "sensor": "Left shank 3-axis acc [1,2,3], 64 Hz",
            "model": "RandomForest (100 trees, balanced)",
            "window_stride": "1.0 s / 1.0 s",
            "horizon": "1.0 s, 2.0 s",
            "event_sensitivity_pct": "0.00% (1s) / 2.24% (2s)",
            "fa_per_hour": "15.11 (1s) / 35.65 (2s)",
            "median_lead_sec": "N/A (1s) / 1.00 s (2s)",
            "validation": "8-fold LOSO + Holdout",
            "limitations": "1.0 s window too coarse; 0% advance warning at 1s horizon",
        },
        {
            "experiment": "Exp 2",
            "research_question": "Does 0.5 s / 0.25 s stride improve early FoG prediction?",
            "dataset": "DAPHNET",
            "participants": "8 manifestors (LOSO) + S08/S09 holdout",
            "eligible_episodes": "236 (1s) / 223 (2s) / 206 (3s)",
            "nonfog_exposure_h": "3.20 (1s) / 3.14 (2s) / 3.08 (3s)",
            "sensor": "Left shank 3-axis acc [1,2,3], 64 Hz",
            "model": "RandomForest (100 trees, balanced)",
            "window_stride": "0.5 s / 0.25 s",
            "horizon": "1.0 s, 2.0 s, 3.0 s",
            "event_sensitivity_pct": "0.00% (1s) / 10.76% (2s) / 35.44% (3s)",
            "fa_per_hour": "8.74 (1s) / 57.35 (2s) / 167.85 (3s)",
            "median_lead_sec": "N/A / 0.75 s / 1.25 s",
            "validation": "8-fold LOSO + Holdout",
            "limitations": "High FA/hr (167.85/h at 3s); S08=0% in holdout",
        },
        {
            "experiment": "Exp 3",
            "research_question": "Does unweighted target calibration improve prediction?",
            "dataset": "DAPHNET",
            "participants": "8 manifestors (purged chronological split)",
            "eligible_episodes": "117 (1s) / 111 (2s) / 102 (3s)",
            "nonfog_exposure_h": "1.83 (1s) / 1.80 (2s) / 1.77 (3s)",
            "sensor": "Left shank 3-axis acc [1,2,3], 64 Hz",
            "model": "RandomForest (100 trees, balanced)",
            "window_stride": "0.5 s / 0.25 s",
            "horizon": "1.0 s, 2.0 s, 3.0 s",
            "event_sensitivity_pct": "3s: 37.25% (B0) -> 40.20% (B3) [Macro: 40.59% -> 41.37%]",
            "fa_per_hour": "3s: 180.01 (B0) -> 156.31 (B3) [Macro: 168.06 -> 165.09]",
            "median_lead_sec": "3s: 1.38 s (B0) -> 1.50 s (B3)",
            "validation": "5.0 s purged chronological suffix (B0-B3)",
            "limitations": "Diluted target influence; heterogeneous participant gains/regressions",
        },
        {
            "experiment": "Exp 4",
            "research_question": "Window-size & model-family benchmark across DAPHNET & FoG-STAR",
            "dataset": "DAPHNET (64 Hz) & FoG-STAR (60 Hz) [separate]",
            "participants": "8 (DAPHNET) / 16 (FoG-STAR)",
            "eligible_episodes": "206 (DAPHNET 3s) / 89 (FoG-STAR 3s)",
            "nonfog_exposure_h": "3.08 (DAPHNET) / 0.47 (FoG-STAR)",
            "sensor": "Left shank/ankle 3-axis acc",
            "model": "LR, RF, ET, HGB",
            "window_stride": "0.25s, 0.5s, 1.0s, 2.0s (50% overlap)",
            "horizon": "1.0 s, 2.0 s, 3.0 s",
            "event_sensitivity_pct": "DAPHNET 0.5s/3s RF: 35.44%; FoG-STAR: 25.84%",
            "fa_per_hour": "DAPHNET RF: 167.85; FoG-STAR RF: 397.52",
            "median_lead_sec": "1.25 s (DAPHNET) / 1.00 s (FoG-STAR)",
            "validation": "8-fold / 16-fold LOSO + harmonized 60Hz mag check",
            "limitations": "Direct pooling invalid; zero-shot transfer fails (415-723 FA/hr)",
        },
        {
            "experiment": "Exp 5",
            "research_question": "Can causal post-processing suppress false alarms practically?",
            "dataset": "DAPHNET",
            "participants": "8 manifestors",
            "eligible_episodes": "206",
            "nonfog_exposure_h": "3.0801",
            "sensor": "Left shank 3-axis acc [1,2,3], 64 Hz",
            "model": "RandomForest + causal k-of-n / thresholds / cooldown",
            "window_stride": "0.5 s / 0.25 s",
            "horizon": "3.0 s",
            "event_sensitivity_pct": "argmax+2/3: 13.11%; Nested <50: 13.11%; Nested <20: 5.34%",
            "fa_per_hour": "argmax+2/3: 33.12; Nested <50: 42.86; Nested <20: 15.26",
            "median_lead_sec": "0.75 s (2/3) / 0.50 s (<20)",
            "validation": "8-fold LOSO + Nested Inner-LOSO + 5s-purged calibration",
            "limitations": "<10 FA/hr not reliably achievable; S05/S08 drop to 0% under 2/3",
        },
        {
            "experiment": "Exp 6",
            "research_question": "Do richer causal acc features improve the prediction signal?",
            "dataset": "DAPHNET",
            "participants": "8 manifestors",
            "eligible_episodes": "206",
            "nonfog_exposure_h": "3.0801",
            "sensor": "Left shank 3-axis acc [1,2,3], 64 Hz",
            "model": "RF, ET, LR (18 -> 63 features)",
            "window_stride": "0.5 s / 0.25 s",
            "horizon": "3.0 s",
            "event_sensitivity_pct": "Combined_63 RF 1/1: 23.79%; Nested <20: 12.14%",
            "fa_per_hour": "Combined_63 RF 1/1: 53.57; Nested <20: 16.23",
            "median_lead_sec": "1.50 s",
            "validation": "8-fold LOSO + Nested Inner-LOSO",
            "limitations": "Doubles <20 FA/hr sensitivity (5.34->12.14%) but still not clinical",
        },
        {
            "experiment": "Exp 7",
            "research_question": "Does 6-axis gyroscope + turning-proxy integration improve FoG-STAR?",
            "dataset": "FoG-STAR (DAPHNET unsupported: 0 gyro)",
            "participants": "16 manifestors",
            "eligible_episodes": "89",
            "nonfog_exposure_h": "0.4704",
            "sensor": "ankleL 6-axis IMU (acc+gyro), 60 Hz",
            "model": "RF, ET, LR (63 / 126 / 132 features)",
            "window_stride": "0.5 s / 0.25 s",
            "horizon": "3.0 s",
            "event_sensitivity_pct": "Acc63: 17.98%; Gyro63: 31.46%; AccGyroTurn132: 28.09%",
            "fa_per_hour": "Acc63: 214.70; Gyro63: 297.61; AccGyroTurn132: 240.21",
            "median_lead_sec": "1.875 s / 1.500 s / 2.500 s",
            "validation": "16-fold LOSO",
            "limitations": "Short 0.47 h exposure; 59.5-65.3% of raw FA occur during turns",
        },
        {
            "experiment": "Exp 8",
            "research_question": "Can two-stage turning-aware routing suppress turning false alarms?",
            "dataset": "FoG-STAR",
            "participants": "16 manifestors",
            "eligible_episodes": "89",
            "nonfog_exposure_h": "0.4704",
            "sensor": "ankleL 6-axis IMU, 60 Hz",
            "model": "RF Two-Stage Hierarchical (Exp8_C) vs Exp7_D",
            "window_stride": "0.5 s / 0.25 s",
            "horizon": "3.0 s",
            "event_sensitivity_pct": "Exp8_C 1/1: 35.96% [26.4, 44.7]; 2/3: 8.99%",
            "fa_per_hour": "Exp8_C 1/1: 293.36 [185.8, 400.1]; 2/3: 46.77",
            "median_lead_sec": "2.50 s (1/1) / 2.25 s (2/3)",
            "validation": "16-fold LOSO + 1000x Bootstrap CIs",
            "limitations": "Wide CIs; n_jobs=-1 thread tie-breaking near P(turn)=0.5",
        },
        {
            "experiment": "Exp 9",
            "research_question": "Is Exp8_C statistically superior to Exp7_D?",
            "dataset": "FoG-STAR",
            "participants": "16 manifestors",
            "eligible_episodes": "89",
            "nonfog_exposure_h": "0.4704",
            "sensor": "ankleL 6-axis IMU, 60 Hz",
            "model": "Paired comparison: Exp8_C vs Exp7_D",
            "window_stride": "0.5 s / 0.25 s",
            "horizon": "3.0 s",
            "event_sensitivity_pct": "Delta = +8.51 pp (95% CI: [-4.76, +20.00] pp)",
            "fa_per_hour": "Delta = +48.27 FA/h (95% CI: [-11.48, +104.65])",
            "median_lead_sec": "2.50 s (both)",
            "validation": "1000x Paired Participant-Cluster Bootstrap",
            "limitations": "Not statistically significant; turning has 2.7-3.7x higher FA/act-hr",
        },
    ]
    return pd.DataFrame(rows)


def main():
    output_dir = create_output_dir()
    df_master = build_master_table()
    df_evidence = build_evidence_matrix()
    df_live = build_live_evidence_audit()
    df_master.to_csv(output_dir / "historical_master_table_copy.csv", index=False)
    df_evidence.to_csv(output_dir / "evidence_matrix.csv", index=False)
    df_live.to_csv(output_dir / "live_run_evidence_audit.csv", index=False)
    build_artifact_manifest().to_csv(output_dir / "artifact_manifest.csv", index=False)
    any_recomputed = bool((df_live["metrics_recomputed_from_predictions"] == "Yes").any())
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(build_run_metadata(output_dir, metrics_recomputed=any_recomputed), stream, indent=2)
    print(f"Generated artifact & live-run evidence audit at {output_dir}; models_retrained=False.", flush=True)
    return output_dir


if __name__ == "__main__":
    main()
