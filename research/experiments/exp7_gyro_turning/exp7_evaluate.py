"""
Experiment 7 — Step 2: Pure Model Evaluation (16-Fold LOSO on FoG-STAR)
Reads cached features_exp7.npz and meta_exp7.csv.
No threshold tuning on held-out participants.
"""
import argparse
import json
import time
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import build_model
from research.experiments.exp5_false_alarm_suppression.exp5_pipeline import apply_causal_postprocessing
from research.experiments.prediction_schema import validate_prediction_df
from research.experiments.run_manager import start_run, write_run_manifest
from research.experiments.shared.model_utils import SingleClassFallback, extract_class_probabilities
from research.experiments.shared.paths import get_exp7_cache_paths

EXP7_DIR = Path(__file__).resolve().parent


def main(
    cache_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
    n_jobs: Optional[int] = None,
) -> Path:
    if cache_dir is not None:
        feat_path = Path(cache_dir) / "features_exp7.npz"
        meta_path = Path(cache_dir) / "meta_exp7.csv"
    else:
        feat_path, meta_path = get_exp7_cache_paths()

    feature_sets = ["A_Acc_63", "B_Gyro_63", "C_AccGyro_126", "D_AccGyro_Turning_132"]
    models = ["RandomForest", "ExtraTrees", "LogisticRegression"]
    eval_cfg = {
        "dataset": "FoG-STAR",
        "sampling_rate_hz": 60.0,
        "horizon_sec": 3.0,
        "stride_samples": 15,
        "feature_sets": feature_sets,
        "models": models,
        "random_state": 42,
        "n_jobs": n_jobs if n_jobs is not None else -1,
        "cache_dir": str(feat_path.parent),
    }

    exp7_inputs = {"features_exp7": feat_path, "meta_exp7": meta_path}
    if (feat_path.parent / "extraction_provenance.json").is_file():
        exp7_inputs["extraction_provenance"] = feat_path.parent / "extraction_provenance.json"
    if (feat_path.parent / "manifest.json").is_file():
        exp7_inputs["extraction_manifest"] = feat_path.parent / "manifest.json"

    run_dir = start_run(
        EXP7_DIR,
        experiment_id="Exp7_Gyro_Turning",
        config=eval_cfg,
        entrypoint="research.experiments.exp7_gyro_turning.exp7_evaluate",
        inputs=exp7_inputs,
        run_id=run_id,
    )
    pred_dir = run_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    saved_outputs = []

    try:
        with np.load(feat_path, allow_pickle=False) as data:
            y = data["y"]
            subj_arr = data["subj"]
            feature_arrays = {fs_name: data[fs_name] for fs_name in feature_sets}
        meta_df = pd.read_csv(meta_path)
        if len(y) != len(meta_df) or len(subj_arr) != len(meta_df):
            raise ValueError(f"Cache misalignment: y={len(y)}, subj={len(subj_arr)}, meta={len(meta_df)}")
        participants = sorted(np.unique(subj_arr).tolist())

        results_rows = []
        part_rows = []
        act_rows = []
        raw_fold_logs = []

        for fs_name in feature_sets:
            X = feature_arrays[fs_name]
            for model_name in models:
                print(f"Evaluating 16-fold LOSO: {fs_name} | {model_name} ...", flush=True)
                argmax_preds = np.zeros(len(y), dtype=int)
                probs_prefog = np.zeros(len(y), dtype=float)
                train_sec = 0.0
                inf_sec = 0.0

                for test_sub in participants:
                    te_mask = (subj_arr == test_sub)
                    tr_mask = ~te_mask
                    m_params = {"n_jobs": eval_cfg["n_jobs"]} if model_name in ("RandomForest", "ExtraTrees") else None
                    y_tr = y[tr_mask]
                    t0 = time.perf_counter()
                    if len(np.unique(y_tr)) < 2:
                        clf = SingleClassFallback(int(y_tr[0]) if len(y_tr) > 0 else 0)
                    else:
                        clf = build_model(model_name, random_state=42, model_params=m_params)
                        clf.fit(X[tr_mask], y_tr)
                    train_sec += (time.perf_counter() - t0)

                    t1 = time.perf_counter()
                    argmax_preds[te_mask] = clf.predict(X[te_mask])
                    probs_prefog[te_mask] = extract_class_probabilities(clf, X[te_mask], positive_class=1)
                    inf_sec += (time.perf_counter() - t1)

                cfg_id = f"{fs_name}_{model_name}"
                df_pred = pd.DataFrame({
                    "y_true": y,
                    "y_pred": argmax_preds,
                    "prob_prefog": np.round(probs_prefog, 6),
                    "participant_id": meta_df["participant_id"],
                    "recording_id": meta_df["recording_id"],
                    "window_start_sample": meta_df["window_start_sample"],
                    "window_end_sample": meta_df["window_end_sample"],
                    "window_start_sec": meta_df["window_start_sec"],
                    "window_end_sec": meta_df["window_end_sec"],
                    "fog_onset_sec": meta_df["fog_onset_sec"],
                    "fog_episode_id": meta_df["fog_episode_id"].fillna(""),
                    "activity_code": meta_df["activity_code"],
                    "dataset": "FoG-STAR",
                    "sampling_rate_hz": 60.0,
                    "horizon_sec": 3.0,
                    "fold_id": meta_df["participant_id"],
                    "config_id": cfg_id,
                })
                validate_prediction_df(df_pred, require_turning_cols=False, expected_fs_hz=60.0)
                p_file = pred_dir / f"{cfg_id}.csv"
                df_pred.to_csv(p_file, index=False)
                saved_outputs.append(p_file)

                argmax_warn = (argmax_preds == 1).astype(int)
                inf_ms_win = round(1000.0 * inf_sec / len(y), 5)

                for mode_name, k, n in [("single_window_1of1", 1, 1), ("causal_2of3", 2, 3)]:
                    res = apply_causal_postprocessing(meta_df, argmax_warn, k=k, n=n, cooldown_sec=0.0, stride_samples=15)

                    sub_sens, sub_fa = [], []
                    for sub, sub_g in meta_df.groupby("participant_id", sort=False):
                        idx = sub_g.index.to_numpy()
                        sres = apply_causal_postprocessing(sub_g, argmax_warn[idx], k=k, n=n, cooldown_sec=0.0, stride_samples=15)
                        if sres["eligible_episodes"] > 0:
                            sub_sens.append(sres["episode_sensitivity_pct"])
                        if sres["nonfog_exposure_hours"] > 0:
                            sub_fa.append(sres["false_warnings_per_hour"])
                        s_clean = {k_: v for k_, v in sres.items() if k_ != "lead_times_sec"}
                        if model_name == "RandomForest" and mode_name == "single_window_1of1":
                            part_rows.append({"feature_set": fs_name, "model": model_name, "mode": mode_name, "participant_id": sub, **s_clean})
                        raw_fold_logs.append({"feature_set": fs_name, "model": model_name, "mode": mode_name, "participant_id": sub, **sres})

                    nf_mask = (meta_df["actual_class"].to_numpy() == 0)
                    nf_act = meta_df.loc[nf_mask, "activity_code"].to_numpy()
                    nf_warn = argmax_warn[nf_mask]
                    straight_fa = int(np.sum((nf_act == 1) & (nf_warn == 1)))
                    turn_fa = int(np.sum(np.isin(nf_act, [6, 7]) & (nf_warn == 1)))
                    if mode_name == "single_window_1of1":
                        act_rows.append({
                            "feature_set": fs_name,
                            "model": model_name,
                            "raw_fa_straight_walk": straight_fa,
                            "raw_fa_turning": turn_fa,
                            "turning_fa_share_pct": round(100.0 * turn_fa / max(1, straight_fa + turn_fa), 2),
                        })

                    r_clean = {k_: v for k_, v in res.items() if k_ != "lead_times_sec"}
                    results_rows.append({
                        "feature_set": fs_name,
                        "n_features": X.shape[1],
                        "model": model_name,
                        "post_processing": mode_name,
                        **r_clean,
                        "macro_sensitivity_pct": round(float(np.mean(sub_sens)), 2) if sub_sens else np.nan,
                        "macro_fa_per_hour": round(float(np.mean(sub_fa)), 2) if sub_fa else np.nan,
                        "train_time_sec": round(train_sec, 2),
                        "inference_ms_per_window": inf_ms_win,
                    })

        for fname, df_out in [
            ("exp7_results.csv", pd.DataFrame(results_rows)),
            ("exp7_participant_breakdown.csv", pd.DataFrame(part_rows)),
            ("exp7_activity_fa_breakdown.csv", pd.DataFrame(act_rows)),
        ]:
            out_p = run_dir / fname
            df_out.to_csv(out_p, index=False)
            saved_outputs.append(out_p)
        raw_p = run_dir / "raw_fold_results.json"
        with open(raw_p, "w", encoding="utf-8") as f:
            json.dump(raw_fold_logs, f, indent=2)
        saved_outputs.append(raw_p)
        write_run_manifest(
            run_dir,
            experiment_id="Exp7_Gyro_Turning",
            config=eval_cfg,
            inputs=exp7_inputs,
            outputs=saved_outputs,
            stages=["model_training", "prediction_persistence", "metric_calculation"],
            status="completed",
            entrypoint="research.experiments.exp7_gyro_turning.exp7_evaluate",
        )
        print(f"Experiment 7 evaluation completed successfully in {run_dir}!", flush=True)
        return run_dir
    except Exception as exc:
        write_run_manifest(
            run_dir,
            experiment_id="Exp7_Gyro_Turning",
            config=eval_cfg,
            inputs=exp7_inputs,
            outputs=[p for p in saved_outputs if p.is_file()],
            stages=["failed"],
            status="failed",
            error=repr(exc),
            entrypoint="research.experiments.exp7_gyro_turning.exp7_evaluate",
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment 7 Evaluation")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()
    main(cache_dir=args.cache_dir, run_id=args.run_id, n_jobs=args.n_jobs)
