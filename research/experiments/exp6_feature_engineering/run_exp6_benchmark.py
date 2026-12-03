"""
Experiment 6 — Predictive Feature Engineering Benchmark Runner
Evaluates 5 feature sets x 3 models x 2 post-processing modes via 8-fold LOSO on DAPHNET,
plus nested inner-LOSO operating points (<50, <20, <10 FA/hr) and feature importance analysis.
"""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import build_model
from research.experiments.exp5_false_alarm_suppression.exp5_pipeline import apply_causal_postprocessing
from research.experiments.exp5_false_alarm_suppression.run_exp5_benchmark import nested_inner_loso_select
from research.experiments.exp6_feature_engineering.exp6_pipeline import (
    extract_all_features_daphnet,
    get_feature_names,
)
from research.experiments.run_manager import start_run, write_run_manifest
from research.experiments.shared.model_utils import extract_class_probabilities
from research.experiments.shared.paths import DAPHNET_DIR

EXP6_DIR = Path(__file__).resolve().parent
CONFIG_PATH = EXP6_DIR / "experiment6_config.json"


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    run_dir = start_run(
        EXP6_DIR,
        experiment_id="Exp6_Feature_Engineering",
        config=cfg,
        entrypoint="research.experiments.exp6_feature_engineering.run_exp6_benchmark",
        inputs={"config": CONFIG_PATH, "daphnet_dataset": DAPHNET_DIR},
    )
    seed = int(cfg.get("random_state", 42))
    exp4_ref = cfg.get("baseline", {}).get("expected_exp4_baseline", {})

    print("Extracting all 63 causal features on DAPHNET (0.5 s / 0.25 s, 3.0 s horizon)...", flush=True)
    t0 = time.perf_counter()
    feature_dict, y, subj_arr, meta_df = extract_all_features_daphnet()
    extract_sec = time.perf_counter() - t0
    n_win = len(y)
    print(f"Extracted {n_win} windows in {extract_sec:.2f}s ({1000.0 * extract_sec / n_win:.4f} ms/window).", flush=True)

    participants = sorted(np.unique(subj_arr).tolist())
    names_map = get_feature_names()
    all_63_names = names_map["base"] + names_map["freq"] + names_map["temp"] + names_map["cross"]

    comparison_rows = []
    part_rows = []
    raw_fold_logs = []
    oof_store = {}  # (feat_set, model_name) -> (argmax_warn, probs_prefog)
    rf_importances = []

    for feat_set in cfg["feature_sets"]:
        X = feature_dict[feat_set]
        for model_name in cfg["models"]:
            print(f"Running 8-fold LOSO: {feat_set} | {model_name} ...", flush=True)
            argmax_preds = np.zeros(n_win, dtype=int)
            probs_prefog = np.zeros(n_win, dtype=float)
            train_sec = 0.0
            inf_sec = 0.0

            for test_sub in participants:
                te_mask = (subj_arr == test_sub)
                tr_mask = ~te_mask
                clf = build_model(model_name, random_state=seed)
                ts0 = time.perf_counter()
                clf.fit(X[tr_mask], y[tr_mask])
                train_sec += (time.perf_counter() - ts0)

                ts1 = time.perf_counter()
                argmax_preds[te_mask] = clf.predict(X[te_mask])
                probs_prefog[te_mask] = extract_class_probabilities(clf, X[te_mask], positive_class=1)
                inf_sec += (time.perf_counter() - ts1)

                if feat_set == "Combined_All_63" and model_name == "RandomForest" and hasattr(clf, "feature_importances_"):
                    rf_importances.append(clf.feature_importances_)

            argmax_warn = (argmax_preds == 1).astype(int)
            oof_store[(feat_set, model_name)] = (argmax_warn, probs_prefog)
            inf_ms_win = round(1000.0 * inf_sec / n_win, 5)

            for mode_name, k, n in [("single_window_1of1", 1, 1), ("causal_2of3", 2, 3)]:
                res = apply_causal_postprocessing(meta_df, argmax_warn, k=k, n=n, cooldown_sec=0.0)
                if feat_set == "Baseline_18" and model_name == "RandomForest" and mode_name == "single_window_1of1":
                    reg_report = {
                        "expected": exp4_ref,
                        "observed": {
                            "eligible_episodes": res["eligible_episodes"],
                            "warned_episodes": res["warned_episodes"],
                            "episode_sensitivity_pct": res["episode_sensitivity_pct"],
                            "false_warnings_per_hour": res["false_warnings_per_hour"],
                        },
                        "matches_expected": (
                            res["eligible_episodes"] == exp4_ref.get("eligible_episodes")
                            and res["warned_episodes"] == exp4_ref.get("warned_episodes")
                            and abs(res["episode_sensitivity_pct"] - exp4_ref.get("episode_sensitivity_pct", -1)) < 0.05
                            and abs(res["false_warnings_per_hour"] - exp4_ref.get("false_warnings_per_hour", -1)) < 0.1
                        ) if exp4_ref else None,
                    }
                    (run_dir / "baseline_regression_check.json").write_text(json.dumps(reg_report, indent=2), encoding="utf-8")
                    print(f"Exp4 baseline comparison (matches={reg_report['matches_expected']}): {reg_report['observed']}", flush=True)

                sub_sens, sub_fa = [], []
                for sub, sub_g in meta_df.groupby("participant_id", sort=False):
                    idx = sub_g.index.to_numpy()
                    sres = apply_causal_postprocessing(sub_g, argmax_warn[idx], k=k, n=n, cooldown_sec=0.0)
                    sub_sens.append(sres["episode_sensitivity_pct"])
                    sub_fa.append(sres["false_warnings_per_hour"])
                    s_clean = {k_: v for k_, v in sres.items() if k_ != "lead_times_sec"}
                    if mode_name == "single_window_1of1" and model_name == "RandomForest":
                        part_rows.append({"feature_set": feat_set, "model": model_name, "mode": mode_name, "participant_id": sub, **s_clean})
                    raw_fold_logs.append({"feature_set": feat_set, "model": model_name, "mode": mode_name, "participant_id": sub, **sres})

                r_clean = {k_: v for k_, v in res.items() if k_ != "lead_times_sec"}
                comparison_rows.append({
                    "feature_set": feat_set,
                    "n_features": X.shape[1],
                    "model": model_name,
                    "post_processing": mode_name,
                    **r_clean,
                    "macro_sensitivity_pct": round(float(np.mean(sub_sens)), 2),
                    "macro_fa_per_hour": round(float(np.mean(sub_fa)), 2),
                    "train_time_sec": round(train_sec, 2),
                    "inference_ms_per_window": inf_ms_win,
                })

    df_comp = pd.DataFrame(comparison_rows)
    df_comp.to_csv(run_dir / "feature_comparison.csv", index=False)
    pd.DataFrame(part_rows).to_csv(run_dir / "participant_breakdown.csv", index=False)
    with open(run_dir / "raw_fold_results.json", "w", encoding="utf-8") as f:
        json.dump(raw_fold_logs, f, indent=2)

    # Feature importance summary for Combined_All_63 RandomForest
    if rf_importances:
        mean_imp = np.mean(rf_importances, axis=0)
        df_imp = pd.DataFrame({"feature": all_63_names, "importance": mean_imp}).sort_values("importance", ascending=False)
    else:
        df_imp = pd.DataFrame(columns=["feature", "importance"])
    df_imp.to_csv(run_dir / "feature_importances.csv", index=False)

    # Operating-point evaluation (<50, <20, <10 FA/hr) via nested inner-LOSO for Baseline_18 vs Combined_All_63 (RandomForest)
    op_rows = []
    candidates = [("argmax", None, k, n, 0.0) for (k, n) in [(1, 1), (2, 2), (2, 3), (3, 3), (3, 4)]]
    for tau in cfg["thresholds"]:
        for (k, n) in [(1, 1), (2, 2), (2, 3), (3, 3), (3, 4)]:
            candidates.append(("prob", tau, k, n, 0.0))

    for fs_name in ["Baseline_18", "Combined_All_63"]:
        if (fs_name, "RandomForest") not in oof_store:
            continue
        aw, pr = oof_store[(fs_name, "RandomForest")]
        n_res = nested_inner_loso_select(meta_df, pr, aw, subj_arr, candidates, cfg["operating_point_fa_caps"])
        for r in n_res:
            op_rows.append({"feature_set": fs_name, "model": "RandomForest", **r})
    pd.DataFrame(op_rows).to_csv(run_dir / "operating_point_results.csv", index=False)

    # Plots
    # 1. Sensitivity vs FA/hr across feature sets (RandomForest)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    rf_1 = df_comp[(df_comp["model"] == "RandomForest") & (df_comp["post_processing"] == "single_window_1of1")]
    rf_2 = df_comp[(df_comp["model"] == "RandomForest") & (df_comp["post_processing"] == "causal_2of3")]
    ax.scatter(rf_1["false_warnings_per_hour"], rf_1["episode_sensitivity_pct"], s=90, marker="o", label="RF Single-Window (1-of-1)")
    ax.scatter(rf_2["false_warnings_per_hour"], rf_2["episode_sensitivity_pct"], s=90, marker="^", label="RF Causal 2-of-3")
    for _, r in rf_1.iterrows():
        ax.annotate(r["feature_set"].replace("Baseline_Plus_", "+").replace("_18", "").replace("_42", "").replace("_27", "").replace("_30", "").replace("_63", ""),
                    (r["false_warnings_per_hour"], r["episode_sensitivity_pct"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    for _, r in rf_2.iterrows():
        ax.annotate(r["feature_set"].replace("Baseline_Plus_", "+").replace("_18", "").replace("_42", "").replace("_27", "").replace("_30", "").replace("_63", ""),
                    (r["false_warnings_per_hour"], r["episode_sensitivity_pct"]), fontsize=8, xytext=(4, -10), textcoords="offset points")
    for cap in [10, 20, 50]:
        ax.axvline(cap, color="gray", linestyle=":", alpha=0.6)
    ax.set_xlabel("False Warnings per Hour")
    ax.set_ylabel("Episode-Level Advance Sensitivity (%)")
    ax.set_title("Experiment 6: Feature Engineering Impact (Random Forest, 8-Fold LOSO)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(run_dir / "plot_sensitivity_vs_fa.png", dpi=200)
    plt.close(fig)

    # 2. Top 20 Feature Importances
    if not df_imp.empty:
        top20 = df_imp.head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8.5, 6.0))
        ax.barh(top20["feature"], top20["importance"], color="#1f77b4")
        ax.set_xlabel("Mean Gini Importance (8-Fold LOSO)")
        ax.set_title("Top 20 Features in Combined_All_63 (Random Forest)")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(run_dir / "plot_feature_importance.png", dpi=200)
        plt.close(fig)

    saved_outputs = sorted(
        p for p in run_dir.iterdir()
        if p.is_file() and p.name not in {"manifest.json", "run_metadata.json", "config_snapshot.json"}
    )
    write_run_manifest(
        run_dir,
        experiment_id="Exp6_Feature_Engineering",
        config=cfg,
        inputs={"config": CONFIG_PATH, "daphnet_dataset": DAPHNET_DIR},
        outputs=saved_outputs,
        stages=["extract_features", "loso_comparison", "feature_importances", "nested_operating_points", "plots"],
        status="completed",
        entrypoint="research.experiments.exp6_feature_engineering.run_exp6_benchmark",
    )
    print("Experiment 6 completed successfully!", flush=True)


if __name__ == "__main__":
    main()

