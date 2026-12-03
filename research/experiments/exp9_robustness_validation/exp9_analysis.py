"""
Experiment 9 — Robustness and Statistical Validation of Turning-Aware FoG Prediction
Compares Exp7 D (D_AccGyro_Turning_132) vs Exp8 C (C_TwoStage_Hierarchical) across:
  A. Participant-level paired comparison
  B. Recording-level robustness
  C. Activity-normalized false-alarm analysis (Straight=1, RightTurn=6, LeftTurn=7)
  D. Paired participant-cluster bootstrap (n=1000, 95% CIs on delta)
  E. Lead-time distribution analysis (median, IQR, range, strictly > 0)
  F. Robustness audit & plots

Supports:
  1. Decoupled saved-artifact analysis: ``analyze_from_saved_predictions(exp7_pred_path, exp8_pred_path)``
  2. Explicit opt-in legacy retraining comparison: ``--reproduce-legacy`` (writes to isolated run dir)
"""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import (
    build_model,
    compute_interval_union_sec,
    group_false_warnings,
)
from research.experiments.exp5_false_alarm_suppression.exp5_pipeline import apply_causal_postprocessing
from research.experiments.exp8_turning_aware.exp8_pipeline import (
    fit_stage2_subset_rf,
    load_exp7_cached,
    train_turning_classifier,
)
from research.experiments.exp8_turning_aware.run_exp8_benchmark import compute_stage2_routed_predictions
from research.experiments.prediction_schema import validate_prediction_df, verify_paired_alignment
from research.experiments.run_manager import require_run_dir, start_run, write_run_manifest
from research.experiments.shared.model_utils import extract_class_probabilities
from research.experiments.shared.paths import EXPERIMENTS_ROOT

EXP9_DIR = Path(__file__).resolve().parent
EXP8_DIR = EXPERIMENTS_ROOT / "exp8_turning_aware"
CONFIG_PATH = EXP9_DIR / "experiment9_config.json"


def _load_config() -> Dict[str, Any]:
    if CONFIG_PATH.is_file():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {"stride_samples": 15, "n_bootstrap": 1000, "random_state": 42}


def _compute_and_write_paired_outputs(
    meta_df: pd.DataFrame,
    pred_d: np.ndarray,
    pred_c: np.ndarray,
    run_dir: Path,
    *,
    stride_samples: int = 15,
    n_bootstrap: int = 1000,
    seed: int = 42,
    onset_available: bool = True,
) -> list[Path]:
    """Runs sections A-F paired analysis and writes all artifacts into ``run_dir``."""
    participants = sorted(meta_df["participant_id"].unique().tolist())
    saved_outputs: list[Path] = []

    # A. Participant-level paired comparison (1-of-1)
    part_rows = []
    for sub in participants:
        sub_g = meta_df[meta_df["participant_id"] == sub]
        idx = sub_g.index.to_numpy()
        rd = apply_causal_postprocessing(sub_g, pred_d[idx], k=1, n=1, cooldown_sec=0.0, stride_samples=stride_samples)
        rc = apply_causal_postprocessing(sub_g, pred_c[idx], k=1, n=1, cooldown_sec=0.0, stride_samples=stride_samples)
        dsens = rc["episode_sensitivity_pct"] - rd["episode_sensitivity_pct"]
        dfa = rc["false_warnings_per_hour"] - rd["false_warnings_per_hour"]
        status = "improved" if dsens > 0 else ("worsened" if dsens < 0 else "unchanged")
        part_rows.append({
            "participant_id": sub,
            "eligible_episodes": rd["eligible_episodes"],
            "exp7_D_warned": rd["warned_episodes"],
            "exp8_C_warned": rc["warned_episodes"],
            "exp7_D_sens_pct": rd["episode_sensitivity_pct"],
            "exp8_C_sens_pct": rc["episode_sensitivity_pct"],
            "delta_sens_pp": round(dsens, 2),
            "exp7_D_fa_hr": rd["false_warnings_per_hour"],
            "exp8_C_fa_hr": rc["false_warnings_per_hour"],
            "delta_fa_hr": round(dfa, 2),
            "sensitivity_status": status,
        })
    df_part = pd.DataFrame(part_rows)
    p_part = run_dir / "exp9_participant_comparison.csv"
    df_part.to_csv(p_part, index=False)
    saved_outputs.append(p_part)

    # B. Recording-level robustness
    rec_rows = []
    for rec_id, rec_g in meta_df.groupby("recording_id", sort=False):
        idx = rec_g.index.to_numpy()
        rd = apply_causal_postprocessing(rec_g, pred_d[idx], k=1, n=1, cooldown_sec=0.0, stride_samples=stride_samples)
        rc = apply_causal_postprocessing(rec_g, pred_c[idx], k=1, n=1, cooldown_sec=0.0, stride_samples=stride_samples)
        rec_rows.append({
            "recording_id": rec_id,
            "participant_id": rec_g["participant_id"].iloc[0],
            "eligible_episodes": rd["eligible_episodes"],
            "exp7_D_warned": rd["warned_episodes"],
            "exp8_C_warned": rc["warned_episodes"],
            "exp7_D_fa_events": rd["post_processing_fa_events"],
            "exp8_C_fa_events": rc["post_processing_fa_events"],
            "exposure_hours": rd["nonfog_exposure_hours"],
        })
    p_rec = run_dir / "exp9_recording_breakdown.csv"
    pd.DataFrame(rec_rows).to_csv(p_rec, index=False)
    saved_outputs.append(p_rec)

    # C. Activity-normalized false-alarm analysis (if activity_code is present)
    df_act = pd.DataFrame()
    if "activity_code" in meta_df.columns and "window_start_sec" in meta_df.columns:
        act_rows = []
        nf_df = meta_df[meta_df["actual_class"] == 0].copy()
        for act_code, act_name in [(1, "Straight_Walk"), (6, "Right_Turn"), (7, "Left_Turn")]:
            sub_nf = nf_df[nf_df["activity_code"] == act_code]
            exp_sec = 0.0
            for _, rg in sub_nf.groupby("recording_id", sort=False):
                exp_sec += compute_interval_union_sec(
                    rg["window_start_sec"].to_numpy(), rg["window_end_sec"].to_numpy()
                )
            exp_h = exp_sec / 3600.0
            idx = sub_nf.index.to_numpy()

            for mname, preds in [("Exp7_D", pred_d), ("Exp8_C", pred_c)]:
                raw_fa = int(np.sum(preds[idx] == 1)) if len(idx) > 0 else 0
                fa_df = sub_nf[preds[idx] == 1] if len(idx) > 0 else sub_nf
                grp_fa = group_false_warnings(fa_df, gap_sec=0.0)
                act_rows.append({
                    "model": mname,
                    "activity_code": act_code,
                    "activity_name": act_name,
                    "activity_exposure_hours": round(exp_h, 4),
                    "raw_fa_windows": raw_fa,
                    "grouped_fa_events": grp_fa,
                    "fa_per_activity_hour": round(grp_fa / exp_h, 2) if exp_h > 0 else 0.0,
                })
        df_act = pd.DataFrame(act_rows)
        p_act = run_dir / "exp9_activity_normalized.csv"
        df_act.to_csv(p_act, index=False)
        saved_outputs.append(p_act)

    # D. Paired participant-cluster bootstrap (identical resamples for both models)
    boot_rows = []
    rng = np.random.default_rng(seed)
    n_subs = len(participants)
    for mode_name, k, n in [("single_window_1of1", 1, 1), ("causal_2of3", 2, 3)]:
        sd_m, sc_m = {}, {}
        for sub in participants:
            sub_g = meta_df[meta_df["participant_id"] == sub]
            idx = sub_g.index.to_numpy()
            sd_m[sub] = apply_causal_postprocessing(sub_g, pred_d[idx], k=k, n=n, cooldown_sec=0.0, stride_samples=stride_samples)
            sc_m[sub] = apply_causal_postprocessing(sub_g, pred_c[idx], k=k, n=n, cooldown_sec=0.0, stride_samples=stride_samples)

        d_sens, c_sens, delta_sens = [], [], []
        d_fa, c_fa, delta_fa = [], [], []
        for _ in range(n_bootstrap):
            samp = rng.choice(participants, size=n_subs, replace=True)
            te = sum(sd_m[s]["eligible_episodes"] for s in samp)
            th = sum(sd_m[s]["nonfog_exposure_hours"] for s in samp)
            wd = sum(sd_m[s]["warned_episodes"] for s in samp)
            wc = sum(sc_m[s]["warned_episodes"] for s in samp)
            fd = sum(sd_m[s]["post_processing_fa_events"] for s in samp)
            fc = sum(sc_m[s]["post_processing_fa_events"] for s in samp)

            sd_v = 100.0 * wd / te if te > 0 else 0.0
            sc_v = 100.0 * wc / te if te > 0 else 0.0
            fd_v = fd / th if th > 0 else 0.0
            fc_v = fc / th if th > 0 else 0.0
            d_sens.append(sd_v); c_sens.append(sc_v); delta_sens.append(sc_v - sd_v)
            d_fa.append(fd_v); c_fa.append(fc_v); delta_fa.append(fc_v - fd_v)

        boot_rows.append({
            "mode": mode_name,
            "exp7_D_sens_ci95": f"[{np.percentile(d_sens, 2.5):.2f}, {np.percentile(d_sens, 97.5):.2f}]",
            "exp8_C_sens_ci95": f"[{np.percentile(c_sens, 2.5):.2f}, {np.percentile(c_sens, 97.5):.2f}]",
            "delta_sens_mean_pp": round(float(np.mean(delta_sens)), 2),
            "delta_sens_ci95": f"[{np.percentile(delta_sens, 2.5):.2f}, {np.percentile(delta_sens, 97.5):.2f}]",
            "exp7_D_fa_ci95": f"[{np.percentile(d_fa, 2.5):.2f}, {np.percentile(d_fa, 97.5):.2f}]",
            "exp8_C_fa_ci95": f"[{np.percentile(c_fa, 2.5):.2f}, {np.percentile(c_fa, 97.5):.2f}]",
            "delta_fa_mean_hr": round(float(np.mean(delta_fa)), 2),
            "delta_fa_ci95": f"[{np.percentile(delta_fa, 2.5):.2f}, {np.percentile(delta_fa, 97.5):.2f}]",
        })
    p_boot = run_dir / "exp9_bootstrap_results.csv"
    pd.DataFrame(boot_rows).to_csv(p_boot, index=False)
    saved_outputs.append(p_boot)

    # E. Lead-time analysis (strictly > 0.0 s from genuine fog_onset_sec only)
    lead_rows = []
    for mname, preds in [("Exp7_D", pred_d), ("Exp8_C", pred_c)]:
        if not onset_available:
            lead_rows.append({
                "model": mname,
                "status": "unavailable (missing fog_onset_sec)",
                "n_advance_warned": 0,
                "median_sec": np.nan,
                "q25_sec": np.nan,
                "q75_sec": np.nan,
                "iqr_sec": np.nan,
                "min_sec": np.nan,
                "max_sec": np.nan,
            })
            continue
        res = apply_causal_postprocessing(meta_df, preds, k=1, n=1, cooldown_sec=0.0, stride_samples=stride_samples)
        lts = np.array(res["lead_times_sec"], dtype=float)
        if len(lts) > 0:
            assert np.all(lts > 0.0), "All advance warnings must have strictly positive lead time!"
            lead_rows.append({
                "model": mname,
                "status": "ok",
                "n_advance_warned": int(len(lts)),
                "median_sec": round(float(np.median(lts)), 3),
                "q25_sec": round(float(np.percentile(lts, 25)), 3),
                "q75_sec": round(float(np.percentile(lts, 75)), 3),
                "iqr_sec": round(float(np.percentile(lts, 75) - np.percentile(lts, 25)), 3),
                "min_sec": round(float(np.min(lts)), 3),
                "max_sec": round(float(np.max(lts)), 3),
            })
        else:
            lead_rows.append({
                "model": mname,
                "status": "no_advance_warnings",
                "n_advance_warned": 0,
                "median_sec": np.nan,
                "q25_sec": np.nan,
                "q75_sec": np.nan,
                "iqr_sec": np.nan,
                "min_sec": np.nan,
                "max_sec": np.nan,
            })
    p_lead = run_dir / "exp9_leadtime_analysis.csv"
    pd.DataFrame(lead_rows).to_csv(p_lead, index=False)
    saved_outputs.append(p_lead)

    # F. Plots
    if not df_part.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        x = np.arange(len(df_part))
        ax1.bar(x, df_part["delta_sens_pp"], color=["#2ca02c" if v > 0 else ("#d62728" if v < 0 else "#7f7f7f") for v in df_part["delta_sens_pp"]])
        ax1.axhline(0, color="black", linewidth=0.8)
        ax1.set_xticks(x); ax1.set_xticklabels(df_part["participant_id"], rotation=45, fontsize=7.5)
        ax1.set_ylabel("Δ Sensitivity (pp): Exp8 C − Exp7 D")
        ax1.set_title("Per-Participant Sensitivity Difference")
        ax1.grid(axis="y", alpha=0.25)

        ax2.bar(x, df_part["delta_fa_hr"], color=["#2ca02c" if v < 0 else "#d62728" for v in df_part["delta_fa_hr"]])
        ax2.axhline(0, color="black", linewidth=0.8)
        ax2.set_xticks(x); ax2.set_xticklabels(df_part["participant_id"], rotation=45, fontsize=7.5)
        ax2.set_ylabel("Δ FA/hour: Exp8 C − Exp7 D")
        ax2.set_title("Per-Participant False-Alarm Difference")
        ax2.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p_diff = run_dir / "plot_exp9_paired_diff.png"
        fig.savefig(p_diff, dpi=200)
        plt.close(fig)
        saved_outputs.append(p_diff)

    if not df_act.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        acts = ["Straight_Walk", "Right_Turn", "Left_Turn"]
        d_vals = [df_act[(df_act["model"] == "Exp7_D") & (df_act["activity_name"] == a)]["fa_per_activity_hour"].values[0] for a in acts]
        c_vals = [df_act[(df_act["model"] == "Exp8_C") & (df_act["activity_name"] == a)]["fa_per_activity_hour"].values[0] for a in acts]
        xa = np.arange(len(acts))
        ax.bar(xa - 0.18, d_vals, width=0.35, label="Exp7 D (D_AccGyro_Turning_132)")
        ax.bar(xa + 0.18, c_vals, width=0.35, label="Exp8 C (Two-Stage Hierarchical)")
        ax.set_xticks(xa); ax.set_xticklabels(acts)
        ax.set_ylabel("Grouped False Alarms per Activity-Hour")
        ax.set_title("Activity-Normalized False-Alarm Rate (FoG-STAR)")
        ax.legend(); ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p_act_plot = run_dir / "plot_exp9_activity_normalized.png"
        fig.savefig(p_act_plot, dpi=200)
        plt.close(fig)
        saved_outputs.append(p_act_plot)

    return saved_outputs


def analyze_from_saved_predictions(
    exp7_pred_path: Path,
    exp8_pred_path: Path,
    output_dir: Optional[Path] = None,
    *,
    sampling_rate_hz: Optional[float] = None,
) -> Path:
    """
    Decoupled Exp9 analysis: consumes persisted Exp7 D and Exp8 C prediction artifacts
    without retraining any upstream models. Validates schema & full paired alignment,
    derives timestamps without hardcoding 60 Hz or fabricating missing onsets, runs paired
    bootstrap + recording/activity/lead-time breakdowns, and writes outputs + manifest.json
    into an isolated run directory.
    """
    cfg = _load_config()
    stride_samples = int(cfg.get("stride_samples", 15))
    n_bootstrap = int(cfg.get("n_bootstrap", 1000))
    seed = int(cfg.get("random_state", 42))

    df_d = pd.read_csv(exp7_pred_path)
    df_c = pd.read_csv(exp8_pred_path)
    validate_prediction_df(df_d, require_turning_cols=False, expected_fs_hz=sampling_rate_hz)
    validate_prediction_df(df_c, require_turning_cols=True, expected_fs_hz=sampling_rate_hz)
    verify_paired_alignment(df_d, df_c, require_distinct_configs=True)

    run_cfg = {
        **cfg,
        "mode": "from_saved_predictions",
        "exp7_pred_path": str(exp7_pred_path),
        "exp8_pred_path": str(exp8_pred_path),
        "sampling_rate_hz": sampling_rate_hz,
    }
    if output_dir is None:
        run_dir = start_run(
            EXP9_DIR,
            experiment_id="Exp9_Robustness_Validation",
            config=run_cfg,
            entrypoint="research.experiments.exp9_robustness_validation.exp9_analysis",
            inputs={"exp7_predictions": Path(exp7_pred_path), "exp8_predictions": Path(exp8_pred_path)},
        )
    else:
        run_dir = require_run_dir(output_dir, EXP9_DIR)

    try:
        pred_d = (df_d["y_pred"].to_numpy() == 1).astype(int)
        pred_c = (df_c["y_pred"].to_numpy() == 1).astype(int)

        meta_df = df_d[[
            "participant_id", "recording_id", "fog_episode_id",
            "window_start_sample", "window_end_sample", "window_end_sec",
        ]].copy()
        meta_df["actual_class"] = df_d["y_true"].to_numpy()

        # Derive window_start_sec explicitly without silently hardcoding 60.0 Hz
        if "window_start_sec" in df_d.columns:
            meta_df["window_start_sec"] = df_d["window_start_sec"]
        else:
            fs = sampling_rate_hz
            if fs is None and "sampling_rate_hz" in df_d.columns:
                vals = df_d["sampling_rate_hz"].dropna().unique()
                if len(vals) == 1:
                    fs = float(vals[0])
            if fs is None and "window_end_sample" in df_d.columns:
                ratios = (df_d["window_end_sample"].astype(float) / df_d["window_end_sec"].astype(float)).dropna()
                if not ratios.empty and np.allclose(ratios, ratios.iloc[0], atol=1e-2):
                    fs = float(round(float(ratios.iloc[0]), 4))
            if fs is None or fs <= 0:
                raise ValueError("Cannot derive window_start_sec: provide window_start_sec column or sampling_rate_hz")
            meta_df["window_start_sec"] = meta_df["window_start_sample"].astype(float) / float(fs)

        if "activity_code" in df_d.columns:
            meta_df["activity_code"] = df_d["activity_code"]

        # Never fabricate fog_onset_sec! Handle missing onset data explicitly.
        onset_available = False
        if "fog_onset_sec" in df_d.columns:
            pf_mask = (meta_df["actual_class"] == 1)
            if not pf_mask.any() or df_d.loc[pf_mask, "fog_onset_sec"].notna().all():
                meta_df["fog_onset_sec"] = df_d["fog_onset_sec"]
                onset_available = True
            else:
                meta_df["fog_onset_sec"] = np.nan
        else:
            meta_df["fog_onset_sec"] = np.nan

        saved_outputs = _compute_and_write_paired_outputs(
            meta_df,
            pred_d,
            pred_c,
            run_dir,
            stride_samples=stride_samples,
            n_bootstrap=n_bootstrap,
            seed=seed,
            onset_available=onset_available,
        )
        run_cfg["onset_available"] = onset_available
        write_run_manifest(
            run_dir,
            experiment_id="Exp9_Robustness_Validation",
            config=run_cfg,
            inputs={"exp7_predictions": Path(exp7_pred_path), "exp8_predictions": Path(exp8_pred_path)},
            outputs=saved_outputs,
            stages=["prediction_validation", "paired_comparison", "paired_bootstrap", "leadtime_and_plots"],
            status="completed",
            entrypoint="research.experiments.exp9_robustness_validation.exp9_analysis",
        )
        return run_dir
    except Exception as exc:
        write_run_manifest(
            run_dir,
            experiment_id="Exp9_Robustness_Validation",
            config=run_cfg,
            inputs={"exp7_predictions": Path(exp7_pred_path), "exp8_predictions": Path(exp8_pred_path)},
            outputs=[],
            stages=["failed"],
            status="failed",
            error=repr(exc),
            entrypoint="research.experiments.exp9_robustness_validation.exp9_analysis",
        )
        raise


def reproduce_paired_predictions(*, n_jobs: int = -1):
    """
    Legacy opt-in reproduction helper: retrains Exp7 D and Exp8 C deterministically
    using cached features_exp7.npz and compares against Exp8 saved results.
    Never invoked automatically when saved predictions are provided.
    """
    cfg = _load_config()
    seed = int(cfg.get("random_state", 42))
    stride_samples = int(cfg.get("stride_samples", 15))

    features, y, subj_arr, meta_df = load_exp7_cached()
    act_arr = meta_df["activity_code"].to_numpy()
    X_132 = features["D_AccGyro_Turning_132"]
    participants = sorted(np.unique(subj_arr).tolist())
    n_win = len(y)

    pred_exp7_d = np.zeros(n_win, dtype=int)
    pred_exp8_c = np.zeros(n_win, dtype=int)

    for test_sub in participants:
        te_mask = (subj_arr == test_sub)
        tr_mask = ~te_mask

        clf_d = build_model("RandomForest", random_state=seed, model_params={"n_jobs": n_jobs})
        clf_d.fit(X_132[tr_mask], y[tr_mask])
        pred_exp7_d[te_mask] = (clf_d.predict(X_132[te_mask]) == 1).astype(int)

        clf_turn = train_turning_classifier(X_132[tr_mask], act_arr[tr_mask], random_state=seed, n_jobs=n_jobs)
        p_turn_te = extract_class_probabilities(clf_turn, X_132[te_mask], positive_class=1)

        p_turn_tr = np.zeros(int(tr_mask.sum()), dtype=float)
        gkf = GroupKFold(n_splits=3)
        X_tr_132 = X_132[tr_mask]
        act_tr = act_arr[tr_mask]
        subj_tr = subj_arr[tr_mask]
        for in_tr, in_val in gkf.split(X_tr_132, act_tr, subj_tr):
            c_in = train_turning_classifier(X_tr_132[in_tr], act_tr[in_tr], random_state=seed, n_jobs=n_jobs)
            p_turn_tr[in_val] = extract_class_probabilities(c_in, X_tr_132[in_val], positive_class=1)

        is_turn_tr = (p_turn_tr >= 0.5)
        clf_str = fit_stage2_subset_rf(
            X_tr_132[~is_turn_tr], y[tr_mask][~is_turn_tr], X_tr_132, y[tr_mask],
            random_state=seed, n_jobs=n_jobs,
        )
        clf_trn = fit_stage2_subset_rf(
            X_tr_132[is_turn_tr], y[tr_mask][is_turn_tr], X_tr_132, y[tr_mask],
            random_state=seed, n_jobs=n_jobs,
        )
        pred_c, _ = compute_stage2_routed_predictions(clf_str, clf_trn, X_132[te_mask], (p_turn_te >= 0.5))
        pred_exp8_c[te_mask] = pred_c

    r_d = apply_causal_postprocessing(meta_df, pred_exp7_d, k=1, n=1, cooldown_sec=0.0, stride_samples=stride_samples)
    r_c = apply_causal_postprocessing(meta_df, pred_exp8_c, k=1, n=1, cooldown_sec=0.0, stride_samples=stride_samples)
    exp8_saved = pd.read_csv(EXP8_DIR / "exp8_results.csv")
    saved_d = exp8_saved[
        (exp8_saved["configuration"] == "A_Baseline_D_AccGyro_Turning_132")
        & (exp8_saved["post_processing"] == "single_window_1of1")
    ]
    saved_c = exp8_saved[
        (exp8_saved["configuration"] == "C_TwoStage_Hierarchical")
        & (exp8_saved["post_processing"] == "single_window_1of1")
    ]
    if len(saved_d) != 1 or len(saved_c) != 1:
        raise AssertionError("Expected exactly one saved Exp7_D baseline and Exp8_C result")
    d_ref, c_ref = saved_d.iloc[0], saved_c.iloc[0]
    c_sens_delta = abs(r_c["episode_sensitivity_pct"] - float(c_ref["episode_sensitivity_pct"]))
    c_fa_delta = abs(r_c["false_warnings_per_hour"] - float(c_ref["false_warnings_per_hour"]))
    print(
        f"Legacy reproduction check: Exp7_D={r_d['episode_sensitivity_pct']}% ({r_d['false_warnings_per_hour']} FA/h, "
        f"ref={d_ref['episode_sensitivity_pct']}%/{d_ref['false_warnings_per_hour']}), "
        f"Exp8_C={r_c['episode_sensitivity_pct']}% ({r_c['false_warnings_per_hour']} FA/h, "
        f"deltas={c_sens_delta:.2f} pp/{c_fa_delta:.2f} FA/h).",
        flush=True,
    )
    return meta_df, pred_exp7_d, pred_exp8_c


def main():
    parser = argparse.ArgumentParser(description="Experiment 9 Paired Robustness Validation")
    parser.add_argument("--exp7-pred", type=Path, default=None, help="Path to persisted Exp7 D prediction CSV")
    parser.add_argument("--exp8-pred", type=Path, default=None, help="Path to persisted Exp8 C prediction CSV")
    parser.add_argument("--output-dir", type=Path, default=None, help="Existing unique run directory under exp9/runs/")
    parser.add_argument("--sampling-rate-hz", type=float, default=None)
    parser.add_argument("--reproduce-legacy", action="store_true", help="Explicit opt-in legacy retraining from Exp7 cache")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    if args.exp7_pred is not None or args.exp8_pred is not None:
        if args.exp7_pred is None or args.exp8_pred is None:
            raise ValueError("Both --exp7-pred and --exp8-pred must be supplied together")
        run_dir = analyze_from_saved_predictions(
            args.exp7_pred, args.exp8_pred, args.output_dir, sampling_rate_hz=args.sampling_rate_hz
        )
        print(f"Experiment 9 saved-prediction analysis completed in {run_dir}!", flush=True)
        return

    if not args.reproduce_legacy:
        raise RuntimeError(
            "Refusing to silently retrain upstream Exp7/Exp8 models. Supply --exp7-pred and --exp8-pred "
            "for decoupled analysis, or pass --reproduce-legacy explicitly."
        )

    cfg = _load_config()
    run_dir = start_run(
        EXP9_DIR,
        experiment_id="Exp9_Robustness_Validation_LegacyRepro",
        config={**cfg, "mode": "reproduce_legacy", "n_jobs": args.n_jobs},
        entrypoint="research.experiments.exp9_robustness_validation.exp9_analysis",
    )
    meta_df, pred_d, pred_c = reproduce_paired_predictions(n_jobs=args.n_jobs)
    saved_outputs = _compute_and_write_paired_outputs(
        meta_df,
        pred_d,
        pred_c,
        run_dir,
        stride_samples=int(cfg.get("stride_samples", 15)),
        n_bootstrap=int(cfg.get("n_bootstrap", 1000)),
        seed=int(cfg.get("random_state", 42)),
        onset_available=True,
    )
    write_run_manifest(
        run_dir,
        experiment_id="Exp9_Robustness_Validation_LegacyRepro",
        config={**cfg, "mode": "reproduce_legacy", "n_jobs": args.n_jobs},
        outputs=saved_outputs,
        stages=["reproduce_predictions", "paired_comparison", "paired_bootstrap", "leadtime_and_plots"],
        status="completed",
        entrypoint="research.experiments.exp9_robustness_validation.exp9_analysis",
    )
    print(f"Experiment 9 legacy reproduction completed in {run_dir}!", flush=True)


if __name__ == "__main__":
    main()
