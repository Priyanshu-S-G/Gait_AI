"""
Experiment 4 — Automated Benchmark Runner
Executes:
  1. Independent DAPHNET LOSO benchmark (8 manifestors, 64 Hz, left shank [1,2,3])
  2. Independent FoG-STAR LOSO benchmark (16 manifestors, 60 Hz, ankleL acc)
  3. Harmonized orientation-invariant Cross-Dataset transfer check (60 Hz, vector magnitude in g)
Outputs:
  - benchmark_results.csv
  - participant_breakdown.csv
  - raw_fold_results.json
  - cross_dataset_results.csv
"""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import (
    load_daphnet_recordings,
    load_fogstar_recordings,
    extract_windows_from_recordings,
    build_model,
    evaluate_predictions,
)
from research.experiments.run_manager import start_run, write_run_manifest
from research.experiments.shared.paths import DAPHNET_DIR, FOGSTAR_SENSOR_FILE

OUT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = OUT_DIR / "experiment4_config.json"


def run_loso_for_dataset(
    dataset_name: str,
    recordings: list,
    window_cfg: dict,
    horizon_sec: float,
    model_names: list,
    random_state: int = 42,
    models_cfg: dict = None,
):
    """Extracts features once per (dataset, window_sec, horizon_sec) and evaluates all models via LOSO."""
    w_sec = window_cfg["window_sec"]
    if dataset_name == "DAPHNET":
        w_samp = window_cfg["daphnet_window_samples"]
        s_samp = window_cfg["daphnet_stride_samples"]
    else:
        w_samp = window_cfg["fogstar_window_samples"]
        s_samp = window_cfg["fogstar_stride_samples"]

    # Check structural validity: causal window must fit inside horizon for advance warning
    if w_sec > horizon_sec:
        rows = []
        for m in model_names:
            rows.append({
                "dataset": dataset_name,
                "window_sec": w_sec,
                "window_samples": w_samp,
                "stride_samples": s_samp,
                "horizon_sec": horizon_sec,
                "model": m,
                "status": "UNSUPPORTED_WINDOW_EXCEEDS_HORIZON",
                "eligible_episodes": 0,
                "warned_episodes": 0,
                "onset_coincident_only": 0,
                "episode_sensitivity_pct": np.nan,
                "macro_sensitivity_pct": np.nan,
                "lead_time_median_sec": np.nan,
                "lead_time_mean_sec": np.nan,
                "nonfog_exposure_hours": np.nan,
                "grouped_false_warnings": np.nan,
                "false_warnings_per_hour": np.nan,
                "macro_fa_per_hour": np.nan,
                "prefog_window_precision": np.nan,
                "prefog_window_recall": np.nan,
                "prefog_window_f1": np.nan,
                "macro_f1": np.nan,
                "train_time_sec": np.nan,
                "inference_ms_per_window": np.nan,
            })
        return rows, [], []

    X, y, subj_arr, meta_df, stats = extract_windows_from_recordings(
        recordings, w_samp, s_samp, horizon_sec, use_magnitude_only=False
    )
    participants = sorted(np.unique(subj_arr).tolist())

    summary_rows = []
    participant_rows = []
    fold_logs = []

    for model_name in model_names:
        all_preds = np.zeros(len(y), dtype=int)
        total_train_sec = 0.0
        total_inf_sec = 0.0
        total_test_windows = 0

        for test_sub in participants:
            test_mask = (subj_arr == test_sub)
            train_mask = ~test_mask
            X_tr, y_tr = X[train_mask], y[train_mask]
            X_te, y_te = X[test_mask], y[test_mask]

            # Ensure training fold has all classes needed
            clf = build_model(
                model_name,
                random_state=random_state,
                model_params=(models_cfg or {}).get(model_name),
            )
            t0 = time.perf_counter()
            clf.fit(X_tr, y_tr)
            total_train_sec += (time.perf_counter() - t0)

            t1 = time.perf_counter()
            y_hat = clf.predict(X_te)
            total_inf_sec += (time.perf_counter() - t1)
            total_test_windows += len(X_te)

            all_preds[test_mask] = y_hat

            sub_metrics = evaluate_predictions(meta_df.iloc[test_mask], y_hat)
            p_row = {
                "dataset": dataset_name,
                "window_sec": w_sec,
                "horizon_sec": horizon_sec,
                "model": model_name,
                "participant_id": test_sub,
                **sub_metrics,
            }
            participant_rows.append(p_row)
            fold_logs.append(p_row)

        pooled = evaluate_predictions(meta_df, all_preds)
        # Macro averages across participants with >=1 eligible episode / >0 exposure
        sub_df = pd.DataFrame([r for r in participant_rows if r["model"] == model_name and r["dataset"] == dataset_name and r["window_sec"] == w_sec and r["horizon_sec"] == horizon_sec])
        valid_sens = sub_df[sub_df["eligible_episodes"] > 0]["episode_sensitivity_pct"]
        valid_fa = sub_df[sub_df["nonfog_exposure_hours"] > 0]["false_warnings_per_hour"]
        macro_sens = round(float(valid_sens.mean()), 2) if not valid_sens.empty else np.nan
        macro_fa = round(float(valid_fa.mean()), 2) if not valid_fa.empty else np.nan
        inf_ms_per_win = round(1000.0 * total_inf_sec / total_test_windows, 5) if total_test_windows > 0 else np.nan

        summary_rows.append({
            "dataset": dataset_name,
            "window_sec": w_sec,
            "window_samples": w_samp,
            "stride_samples": s_samp,
            "horizon_sec": horizon_sec,
            "model": model_name,
            "status": "EVALUATED",
            **pooled,
            "macro_sensitivity_pct": macro_sens,
            "macro_fa_per_hour": macro_fa,
            "train_time_sec": round(total_train_sec, 3),
            "inference_ms_per_window": inf_ms_per_win,
        })

    return summary_rows, participant_rows, fold_logs


def _resample_daphnet_to_60hz_g(daphnet_recs: list) -> list:
    """Resamples DAPHNET recordings from 64 Hz to 60 Hz and converts mg to g for magnitude harmonization."""
    harmonized = []
    for rec in daphnet_recs:
        acc_g = rec["acc"] / 1000.0
        n_old = len(acc_g)
        dur = n_old / 64.0
        n_new = int(np.floor(dur * 60.0))
        t_old = np.linspace(0, dur, n_old, endpoint=False)
        t_new = np.linspace(0, dur, n_new, endpoint=False)
        acc_60 = np.column_stack([np.interp(t_new, t_old, acc_g[:, c]) for c in range(3)])
        idx_nearest = np.clip(np.round(t_new * 64.0).astype(int), 0, n_old - 1)
        harmonized.append({
            "dataset": "DAPHNET_60Hz",
            "participant_id": rec["participant_id"],
            "recording_id": rec["recording_id"],
            "fs": 60.0,
            "acc": acc_60,
            "fog_mask": rec["fog_mask"][idx_nearest],
            "valid_nonfog_mask": rec["valid_nonfog_mask"][idx_nearest],
            "invalid_mask": rec["invalid_mask"][idx_nearest],
        })
    return harmonized


def run_cross_dataset_harmonized(
    daphnet_recs: list,
    fogstar_recs: list,
    random_state: int = 42,
    models_cfg: dict = None,
) -> list:
    """
    Tests zero-shot cross-dataset generalization using orientation-invariant 3D acceleration magnitude (g)
    at 60 Hz, 0.5 s window (30 samples, stride 15), across 2.0 s and 3.0 s horizons.
    """
    daph_60 = _resample_daphnet_to_60hz_g(daphnet_recs)
    results = []
    for horizon_sec in [2.0, 3.0]:
        Xd, yd, _, metad, _ = extract_windows_from_recordings(daph_60, 30, 15, horizon_sec, use_magnitude_only=True)
        Xf, yf, _, metaf, _ = extract_windows_from_recordings(fogstar_recs, 30, 15, horizon_sec, use_magnitude_only=True)

        for model_name in ["RandomForest", "ExtraTrees", "HistGradientBoosting", "LogisticRegression"]:
            m_params = (models_cfg or {}).get(model_name)
            # Direction 1: Train DAPHNET -> Test FoG-STAR
            clf1 = build_model(model_name, random_state=random_state, model_params=m_params)
            clf1.fit(Xd, yd)
            pred_f = clf1.predict(Xf)
            m1 = evaluate_predictions(metaf, pred_f)
            results.append({
                "train_dataset": "DAPHNET (60Hz mag)",
                "test_dataset": "FoG-STAR (60Hz mag)",
                "window_sec": 0.5,
                "horizon_sec": horizon_sec,
                "model": model_name,
                **m1,
            })

            # Direction 2: Train FoG-STAR -> Test DAPHNET
            clf2 = build_model(model_name, random_state=random_state, model_params=m_params)
            clf2.fit(Xf, yf)
            pred_d = clf2.predict(Xd)
            m2 = evaluate_predictions(metad, pred_d)
            results.append({
                "train_dataset": "FoG-STAR (60Hz mag)",
                "test_dataset": "DAPHNET (60Hz mag)",
                "window_sec": 0.5,
                "horizon_sec": horizon_sec,
                "model": model_name,
                **m2,
            })
    return results


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    run_dir = start_run(
        OUT_DIR,
        experiment_id="Exp4_Dataset_Window_Benchmark",
        config=cfg,
        entrypoint="research.experiments.exp4_dataset_window_benchmark.run_exp4_benchmark",
        inputs={"config": CONFIG_PATH, "daphnet_dataset": DAPHNET_DIR, "fogstar_sensor": FOGSTAR_SENSOR_FILE},
    )
    saved_outputs = []

    models_cfg = cfg["models"]
    model_names = list(models_cfg.keys())
    window_configs = cfg["window_configs"]
    horizons = cfg["horizons_sec"]
    seed = cfg["random_state"]

    try:
        print("Loading DAPHNET recordings...")
        daphnet_recs = load_daphnet_recordings()
        print(f"Loaded {len(daphnet_recs)} DAPHNET recordings.")

        print("Loading FoG-STAR recordings...")
        fogstar_recs = load_fogstar_recordings()
        print(f"Loaded {len(fogstar_recs)} FoG-STAR task segments.")

        all_summary = []
        all_participant = []
        all_folds = []

        for dataset_name, recs in [("DAPHNET", daphnet_recs), ("FoG-STAR", fogstar_recs)]:
            for w_cfg in window_configs:
                for h_sec in horizons:
                    print(f"Running {dataset_name} | window={w_cfg['window_sec']}s | horizon={h_sec}s ...", flush=True)
                    s_rows, p_rows, f_logs = run_loso_for_dataset(
                        dataset_name, recs, w_cfg, h_sec, model_names, random_state=seed, models_cfg=models_cfg
                    )
                    all_summary.extend(s_rows)
                    all_participant.extend(p_rows)
                    all_folds.extend(f_logs)
                    pd.DataFrame(all_summary).to_csv(run_dir / "benchmark_results.csv", index=False)
                    pd.DataFrame(all_participant).to_csv(run_dir / "participant_breakdown.csv", index=False)

        sum_p = run_dir / "benchmark_results.csv"
        part_p = run_dir / "participant_breakdown.csv"
        fold_p = run_dir / "raw_fold_results.json"
        cross_p = run_dir / "cross_dataset_results.csv"
        pd.DataFrame(all_summary).to_csv(sum_p, index=False)
        pd.DataFrame(all_participant).to_csv(part_p, index=False)
        with open(fold_p, "w", encoding="utf-8") as f:
            json.dump(all_folds, f, indent=2)

        print("Running harmonized orientation-invariant Cross-Dataset check...")
        cross_rows = run_cross_dataset_harmonized(
            daphnet_recs, fogstar_recs, random_state=seed, models_cfg=models_cfg
        )
        pd.DataFrame(cross_rows).to_csv(cross_p, index=False)
        saved_outputs.extend([sum_p, part_p, fold_p, cross_p])

        write_run_manifest(
            run_dir,
            experiment_id="Exp4_Dataset_Window_Benchmark",
            config=cfg,
            inputs={"config": CONFIG_PATH, "daphnet_dataset": DAPHNET_DIR, "fogstar_sensor": FOGSTAR_SENSOR_FILE},
            outputs=saved_outputs,
            stages=["load_datasets", "loso_benchmark", "cross_dataset_harmonized"],
            status="completed",
            entrypoint="research.experiments.exp4_dataset_window_benchmark.run_exp4_benchmark",
        )
        print("Experiment 4 completed successfully!")
    except Exception as exc:
        write_run_manifest(
            run_dir,
            experiment_id="Exp4_Dataset_Window_Benchmark",
            config=cfg,
            inputs={"config": CONFIG_PATH, "daphnet_dataset": DAPHNET_DIR, "fogstar_sensor": FOGSTAR_SENSOR_FILE},
            outputs=[p for p in saved_outputs if p.is_file()],
            stages=["failed"],
            status="failed",
            error=repr(exc),
            entrypoint="research.experiments.exp4_dataset_window_benchmark.run_exp4_benchmark",
        )
        raise


if __name__ == "__main__":
    main()
