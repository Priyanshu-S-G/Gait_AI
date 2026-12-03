"""
Experiment 8 — Turning-Aware False-Alarm Suppression Benchmark Runner
Reads experiment8_config.json authoritatively, evaluates configured models (A, B, C, D)
via 16-fold LOSO on FoG-STAR (1-of-1 and 2-of-3), computes participant-cluster bootstrap CIs,
saves validated prediction artifacts (including Stage-2 routed Config C probabilities), and
writes isolated run manifests.
"""
import argparse
import json
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import build_model
from research.experiments.exp5_false_alarm_suppression.exp5_pipeline import apply_causal_postprocessing
from research.experiments.exp8_turning_aware.exp8_pipeline import (
    load_exp7_cached,
    train_turning_classifier,
    fit_stage2_subset_rf,
    bootstrap_ci,
    activity_fa_breakdown,
)
from research.experiments.prediction_schema import validate_prediction_df
from research.experiments.run_manager import start_run, write_run_manifest
from research.experiments.shared.model_utils import (
    extract_class_probabilities,
    predict_positive_and_prob,
)
from research.experiments.shared.paths import get_exp7_cache_paths

EXP8_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP8_DIR / "experiment8_config.json"


def compute_stage2_routed_predictions(
    clf_straight,
    clf_turn,
    X_te: np.ndarray,
    is_turn_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes Config C binary predictions (preserving exact argmax == 1 routing semantics)
    AND genuine continuous P(Pre-FoG | active routed Stage-2 classifier).
    """
    n_te = len(X_te)
    pred_c_te = np.zeros(n_te, dtype=int)
    prob_c_te = np.zeros(n_te, dtype=float)

    if np.any(~is_turn_te):
        p_bin, p_prob = predict_positive_and_prob(clf_straight, X_te[~is_turn_te], positive_class=1)
        pred_c_te[~is_turn_te] = p_bin
        prob_c_te[~is_turn_te] = p_prob
    if np.any(is_turn_te):
        p_bin, p_prob = predict_positive_and_prob(clf_turn, X_te[is_turn_te], positive_class=1)
        pred_c_te[is_turn_te] = p_bin
        prob_c_te[is_turn_te] = p_prob
    return pred_c_te, prob_c_te


def plot_exp8_tradeoff_ci(s1: pd.DataFrame, out_path: Path) -> Path:
    """
    Plots Sensitivity (%) vs False Warnings per Hour with 95% percentile bootstrap
    intervals drawn directly from [ci_low, ci_high] bounds so asymmetric or one-sided
    bootstrap intervals never produce negative errorbar magnitudes.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])
    for idx, (_, r) in enumerate(s1.iterrows()):
        color = colors[idx % len(colors)]
        fa_pt = float(r["false_warnings_per_hour"])
        sens_pt = float(r["episode_sensitivity_pct"])
        fa_lo = float(r["fa_ci_95_low"])
        fa_hi = float(r["fa_ci_95_high"])
        sens_lo = float(r["sens_ci_95_low"])
        sens_hi = float(r["sens_ci_95_high"])

        if np.isfinite(fa_lo) and np.isfinite(fa_hi):
            fa_l, fa_h = min(fa_lo, fa_hi), max(fa_lo, fa_hi)
            # Subtle dashed span if point estimate lies outside percentile CI bounds
            if fa_pt < fa_l or fa_pt > fa_h:
                ax.plot([min(fa_pt, fa_l), max(fa_pt, fa_h)], [sens_pt, sens_pt], color=color, linestyle=":", linewidth=1.0, alpha=0.6)
            ax.plot([fa_l, fa_h], [sens_pt, sens_pt], color=color, linewidth=1.6, alpha=0.85)
            ax.plot([fa_l, fa_h], [sens_pt, sens_pt], linestyle="None", marker="|", markersize=7, color=color, alpha=0.85)

        if np.isfinite(sens_lo) and np.isfinite(sens_hi):
            s_l, s_h = min(sens_lo, sens_hi), max(sens_lo, sens_hi)
            if sens_pt < s_l or sens_pt > s_h:
                ax.plot([fa_pt, fa_pt], [min(sens_pt, s_l), max(sens_pt, s_h)], color=color, linestyle=":", linewidth=1.0, alpha=0.6)
            ax.plot([fa_pt, fa_pt], [s_l, s_h], color=color, linewidth=1.6, alpha=0.85)
            ax.plot([fa_pt, fa_pt], [s_l, s_h], linestyle="None", marker="_", markersize=7, color=color, alpha=0.85)

        ax.scatter([fa_pt], [sens_pt], color=color, s=55, zorder=4)
        ax.annotate(
            str(r["configuration"]).replace("_", " "),
            (fa_pt, sens_pt),
            fontsize=8,
            xytext=(5, 5),
            textcoords="offset points",
        )

    ax.set_xlabel("False Warnings per Hour (with 95% Bootstrap CI)")
    ax.set_ylabel("Episode Sensitivity (%) (with 95% Bootstrap CI)")
    ax.set_title("Experiment 8: Turning-Aware False-Alarm Suppression (FoG-STAR 16-Fold LOSO)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main(
    cache_dir: Optional[Path] = None,
    run_id: Optional[str] = None,
    n_jobs: Optional[int] = None,
) -> Path:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seed = int(cfg.get("random_state", 42))
    n_boot = int(cfg.get("n_bootstrap", 1000))
    eff_n_jobs = int(n_jobs if n_jobs is not None else cfg.get("n_jobs", -1))
    turn_threshold = float(cfg.get("turning_threshold", 0.5))
    cond_turn_prob_thresh = float(cfg.get("config_d_turn_prob_threshold", 0.35))
    stride_samples = int(cfg.get("stride_samples", 15))
    configured_cfgs = cfg.get("configurations", [
        "A_Baseline_B_Gyro_63",
        "A_Baseline_D_AccGyro_Turning_132",
        "B_TurningContext_Features",
        "C_TwoStage_Hierarchical",
        "D_TurningConditioned_Logic",
    ])

    if cache_dir is not None:
        feat_path = Path(cache_dir) / "features_exp7.npz"
        meta_path = Path(cache_dir) / "meta_exp7.csv"
    else:
        feat_path, meta_path = get_exp7_cache_paths()

    eff_cfg = {
        **cfg,
        "random_state": seed,
        "n_bootstrap": n_boot,
        "n_jobs": eff_n_jobs,
        "turning_threshold": turn_threshold,
        "config_d_turn_prob_threshold": cond_turn_prob_thresh,
        "stride_samples": stride_samples,
        "cache_dir": str(feat_path.parent),
    }

    exp8_inputs = {"config": CONFIG_PATH, "features_exp7": feat_path, "meta_exp7": meta_path}
    if (feat_path.parent / "extraction_provenance.json").is_file():
        exp8_inputs["extraction_provenance"] = feat_path.parent / "extraction_provenance.json"
    if (feat_path.parent / "manifest.json").is_file():
        exp8_inputs["extraction_manifest"] = feat_path.parent / "manifest.json"

    run_dir = start_run(
        EXP8_DIR,
        experiment_id="Exp8_Turning_Aware",
        config=eff_cfg,
        entrypoint="research.experiments.exp8_turning_aware.run_exp8_benchmark",
        inputs=exp8_inputs,
        run_id=run_id,
    )
    pred_dir = run_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    saved_outputs = []

    try:
        features, y, subj_arr, meta_df = load_exp7_cached(cache_dir=cache_dir)
        act_arr = meta_df["activity_code"].to_numpy()
        participants = sorted(np.unique(subj_arr).tolist())

        X_gyro = features["B_Gyro_63"]
        X_132 = features["D_AccGyro_Turning_132"]
        n_win = len(y)

        oof_raw = {name: np.zeros(n_win, dtype=int) for name in configured_cfgs}
        oof_probs = {name: np.zeros(n_win, dtype=float) for name in configured_cfgs}
        oof_p_turn = np.zeros(n_win, dtype=float)

        need_turning = any(
            c in configured_cfgs
            for c in ("B_TurningContext_Features", "C_TwoStage_Hierarchical", "D_TurningConditioned_Logic")
        )
        need_d_base = (
            "A_Baseline_D_AccGyro_Turning_132" in configured_cfgs
            or "D_TurningConditioned_Logic" in configured_cfgs
        )

        for test_sub in participants:
            te_mask = (subj_arr == test_sub)
            tr_mask = ~te_mask

            if "A_Baseline_B_Gyro_63" in configured_cfgs:
                clf_g = build_model("RandomForest", random_state=seed, model_params={"n_jobs": eff_n_jobs})
                clf_g.fit(X_gyro[tr_mask], y[tr_mask])
                pred_g_te, prob_g_te = predict_positive_and_prob(clf_g, X_gyro[te_mask], positive_class=1)
                oof_raw["A_Baseline_B_Gyro_63"][te_mask] = pred_g_te
                oof_probs["A_Baseline_B_Gyro_63"][te_mask] = prob_g_te

            pred_d_te = prob_d_te = None
            if need_d_base:
                clf_d = build_model("RandomForest", random_state=seed, model_params={"n_jobs": eff_n_jobs})
                clf_d.fit(X_132[tr_mask], y[tr_mask])
                pred_d_te, prob_d_te = predict_positive_and_prob(clf_d, X_132[te_mask], positive_class=1)
                if "A_Baseline_D_AccGyro_Turning_132" in configured_cfgs:
                    oof_raw["A_Baseline_D_AccGyro_Turning_132"][te_mask] = pred_d_te
                    oof_probs["A_Baseline_D_AccGyro_Turning_132"][te_mask] = prob_d_te

            if need_turning:
                clf_turn = train_turning_classifier(
                    X_132[tr_mask], act_arr[tr_mask], random_state=seed, n_jobs=eff_n_jobs
                )
                p_turn_te = extract_class_probabilities(clf_turn, X_132[te_mask], positive_class=1)
                oof_p_turn[te_mask] = p_turn_te

                p_turn_tr = np.zeros(int(tr_mask.sum()), dtype=float)
                X_tr_132 = X_132[tr_mask]
                act_tr = act_arr[tr_mask]
                subj_tr = subj_arr[tr_mask]
                n_splits = min(3, max(1, int(np.unique(subj_tr).size)))
                if n_splits >= 2:
                    gkf = GroupKFold(n_splits=n_splits)
                    for in_tr, in_val in gkf.split(X_tr_132, act_tr, subj_tr):
                        c_in = train_turning_classifier(
                            X_tr_132[in_tr], act_tr[in_tr], random_state=seed, n_jobs=eff_n_jobs
                        )
                        p_turn_tr[in_val] = extract_class_probabilities(c_in, X_tr_132[in_val], positive_class=1)

                if "B_TurningContext_Features" in configured_cfgs:
                    X_tr_b = np.column_stack([X_tr_132, p_turn_tr])
                    X_te_b = np.column_stack([X_132[te_mask], p_turn_te])
                    clf_b = build_model("RandomForest", random_state=seed, model_params={"n_jobs": eff_n_jobs})
                    clf_b.fit(X_tr_b, y[tr_mask])
                    pred_b_te, prob_b_te = predict_positive_and_prob(clf_b, X_te_b, positive_class=1)
                    oof_raw["B_TurningContext_Features"][te_mask] = pred_b_te
                    oof_probs["B_TurningContext_Features"][te_mask] = prob_b_te

                if "C_TwoStage_Hierarchical" in configured_cfgs:
                    is_turn_tr = (p_turn_tr >= turn_threshold)
                    clf_c_str = fit_stage2_subset_rf(
                        X_tr_132[~is_turn_tr], y[tr_mask][~is_turn_tr], X_tr_132, y[tr_mask],
                        random_state=seed, n_jobs=eff_n_jobs,
                    )
                    clf_c_trn = fit_stage2_subset_rf(
                        X_tr_132[is_turn_tr], y[tr_mask][is_turn_tr], X_tr_132, y[tr_mask],
                        random_state=seed, n_jobs=eff_n_jobs,
                    )
                    is_turn_te = (p_turn_te >= turn_threshold)
                    pred_c_te, prob_c_te = compute_stage2_routed_predictions(
                        clf_c_str, clf_c_trn, X_132[te_mask], is_turn_te
                    )
                    oof_raw["C_TwoStage_Hierarchical"][te_mask] = pred_c_te
                    oof_probs["C_TwoStage_Hierarchical"][te_mask] = prob_c_te

                if "D_TurningConditioned_Logic" in configured_cfgs:
                    pred_d_cond = np.where(
                        p_turn_te >= turn_threshold,
                        (prob_d_te >= cond_turn_prob_thresh).astype(int),
                        pred_d_te,
                    )
                    oof_raw["D_TurningConditioned_Logic"][te_mask] = pred_d_cond
                    oof_probs["D_TurningConditioned_Logic"][te_mask] = prob_d_te

        # Diagnostic comparison against documented Exp7 baselines in experiment8_config.json
        baseline_checks = {}
        ref_baselines = cfg.get("baselines", {})
        if "A_Baseline_B_Gyro_63" in oof_raw and "B_Gyro_63_1of1" in ref_baselines:
            res_g = apply_causal_postprocessing(
                meta_df, oof_raw["A_Baseline_B_Gyro_63"], k=1, n=1, cooldown_sec=0.0, stride_samples=stride_samples
            )
            baseline_checks["B_Gyro_63_1of1"] = {
                "expected": ref_baselines["B_Gyro_63_1of1"],
                "observed_sens_pct": res_g["episode_sensitivity_pct"],
                "observed_fa_hr": res_g["false_warnings_per_hour"],
            }
        if "A_Baseline_D_AccGyro_Turning_132" in oof_raw and "D_AccGyro_Turning_132_1of1" in ref_baselines:
            res_d = apply_causal_postprocessing(
                meta_df, oof_raw["A_Baseline_D_AccGyro_Turning_132"], k=1, n=1, cooldown_sec=0.0, stride_samples=stride_samples
            )
            baseline_checks["D_AccGyro_Turning_132_1of1"] = {
                "expected": ref_baselines["D_AccGyro_Turning_132_1of1"],
                "observed_sens_pct": res_d["episode_sensitivity_pct"],
                "observed_fa_hr": res_d["false_warnings_per_hour"],
            }
        b_p = run_dir / "baseline_regression_check.json"
        b_p.write_text(json.dumps(baseline_checks, indent=2), encoding="utf-8")
        saved_outputs.append(b_p)

        summary_rows, part_rows, act_rows, raw_logs = [], [], [], []
        for cfg_name in configured_cfgs:
            raw_w = oof_raw[cfg_name]
            df_pred = pd.DataFrame({
                "y_true": y,
                "y_pred": raw_w,
                "prob_prefog": np.round(oof_probs[cfg_name], 6),
                "p_turn": np.round(oof_p_turn, 6),
                "pred_turn": (oof_p_turn >= turn_threshold).astype(int),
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
                "config_id": cfg_name,
            })
            validate_prediction_df(df_pred, require_turning_cols=True, allow_all_zero_prob=False, expected_fs_hz=60.0)
            p_file = pred_dir / f"{cfg_name}.csv"
            df_pred.to_csv(p_file, index=False)
            saved_outputs.append(p_file)

            act_bd = activity_fa_breakdown(meta_df, raw_w)
            act_rows.append({"configuration": cfg_name, **act_bd})

            for mode_name, k, n in [("single_window_1of1", 1, 1), ("causal_2of3", 2, 3)]:
                res = apply_causal_postprocessing(meta_df, raw_w, k=k, n=n, cooldown_sec=0.0, stride_samples=stride_samples)
                cis = bootstrap_ci(meta_df, raw_w, k=k, n=n, n_boot=n_boot, seed=seed)

                sub_sens, sub_fa = [], []
                for sub, sub_g in meta_df.groupby("participant_id", sort=False):
                    idx = sub_g.index.to_numpy()
                    sres = apply_causal_postprocessing(sub_g, raw_w[idx], k=k, n=n, cooldown_sec=0.0, stride_samples=stride_samples)
                    if sres["eligible_episodes"] > 0:
                        sub_sens.append(sres["episode_sensitivity_pct"])
                    if sres["nonfog_exposure_hours"] > 0:
                        sub_fa.append(sres["false_warnings_per_hour"])
                    s_clean = {k_: v for k_, v in sres.items() if k_ != "lead_times_sec"}
                    if mode_name == "single_window_1of1":
                        part_rows.append({"configuration": cfg_name, "participant_id": sub, **s_clean})
                    raw_logs.append({"configuration": cfg_name, "mode": mode_name, "participant_id": sub, **sres})

                r_clean = {k_: v for k_, v in res.items() if k_ != "lead_times_sec"}
                summary_rows.append({
                    "configuration": cfg_name,
                    "post_processing": mode_name,
                    **r_clean,
                    "sens_ci_95_low": cis["sens_ci_95"][0],
                    "sens_ci_95_high": cis["sens_ci_95"][1],
                    "fa_ci_95_low": cis["fa_ci_95"][0],
                    "fa_ci_95_high": cis["fa_ci_95"][1],
                    "macro_sensitivity_pct": round(float(np.mean(sub_sens)), 2) if sub_sens else np.nan,
                    "macro_fa_per_hour": round(float(np.mean(sub_fa)), 2) if sub_fa else np.nan,
                })

        df_sum = pd.DataFrame(summary_rows)
        df_act = pd.DataFrame(act_rows)
        for fname, df_out in [
            ("exp8_results.csv", df_sum),
            ("exp8_participant_breakdown.csv", pd.DataFrame(part_rows)),
            ("exp8_activity_fa_breakdown.csv", df_act),
        ]:
            out_p = run_dir / fname
            df_out.to_csv(out_p, index=False)
            saved_outputs.append(out_p)
        raw_p = run_dir / "raw_fold_results.json"
        with open(raw_p, "w", encoding="utf-8") as f:
            json.dump(raw_logs, f, indent=2)
        saved_outputs.append(raw_p)

        s1 = df_sum[df_sum["post_processing"] == "single_window_1of1"]
        if not s1.empty:
            p1 = plot_exp8_tradeoff_ci(s1, run_dir / "plot_exp8_tradeoff_ci.png")
            saved_outputs.append(p1)

        if not df_act.empty:
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            x = np.arange(len(df_act))
            ax.bar(x, df_act["raw_fa_straight_1"], label="Straight Walk (1)")
            ax.bar(x, df_act["raw_fa_right_turn_6"], bottom=df_act["raw_fa_straight_1"], label="Right Turn (6)")
            ax.bar(x, df_act["raw_fa_left_turn_7"], bottom=df_act["raw_fa_straight_1"] + df_act["raw_fa_right_turn_6"], label="Left Turn (7)")
            ax.set_xticks(x)
            ax.set_xticklabels([c.replace("_", "\n") for c in df_act["configuration"]], fontsize=8)
            ax.set_ylabel("Raw Non-FoG False Warning Windows")
            ax.set_title("Experiment 8: False Warnings by Activity (Straight vs Right Turn vs Left Turn)")
            ax.legend()
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            p2 = run_dir / "plot_exp8_activity_fa.png"
            fig.savefig(p2, dpi=200)
            plt.close(fig)
            saved_outputs.append(p2)

        write_run_manifest(
            run_dir,
            experiment_id="Exp8_Turning_Aware",
            config=eff_cfg,
            inputs=exp8_inputs,
            outputs=saved_outputs,
            stages=["model_training", "prediction_persistence", "bootstrap_ci"],
            status="completed",
            entrypoint="research.experiments.exp8_turning_aware.run_exp8_benchmark",
        )
        print(f"Experiment 8 benchmark completed successfully in {run_dir}!", flush=True)
        return run_dir
    except Exception as exc:
        write_run_manifest(
            run_dir,
            experiment_id="Exp8_Turning_Aware",
            config=eff_cfg,
            inputs=exp8_inputs,
            outputs=[p for p in saved_outputs if p.is_file()],
            stages=["failed"],
            status="failed",
            error=repr(exc),
            entrypoint="research.experiments.exp8_turning_aware.run_exp8_benchmark",
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment 8 Benchmark Runner")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()
    main(cache_dir=args.cache_dir, run_id=args.run_id, n_jobs=args.n_jobs)
