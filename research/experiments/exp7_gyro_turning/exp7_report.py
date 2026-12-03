"""
Experiment 7 — Step 3: Run-Bound Reporting & Visualization
Consumes outputs exclusively from an explicitly specified evaluation run directory
(never falls back to root-level historical CSVs) and writes reports/plots inside that run directory.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research.experiments.run_manager import require_run_dir

EXP7_DIR = Path(__file__).resolve().parent


def generate_report_for_run(run_dir: Path) -> Path:
    """Generates plots and dynamic Markdown report strictly from ``run_dir``."""
    validated_run = require_run_dir(run_dir, EXP7_DIR)
    res_path = validated_run / "exp7_results.csv"
    act_path = validated_run / "exp7_activity_fa_breakdown.csv"
    manifest_path = validated_run / "manifest.json"
    if not res_path.is_file() or not act_path.is_file():
        raise FileNotFoundError(
            f"Run directory {validated_run} is missing exp7_results.csv or exp7_activity_fa_breakdown.csv"
        )

    df_res = pd.read_csv(res_path)
    df_act = pd.read_csv(act_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    if manifest.get("status") == "failed":
        raise RuntimeError(f"Refusing to generate report from failed run {validated_run.name}")

    report_dir = validated_run / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Plot Comparison (RandomForest 1-of-1 and 2-of-3 across feature sets)
    rf_1 = df_res[(df_res["model"] == "RandomForest") & (df_res["post_processing"] == "single_window_1of1")]
    rf_2 = df_res[(df_res["model"] == "RandomForest") & (df_res["post_processing"] == "causal_2of3")]
    if not rf_1.empty and not rf_2.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
        labels = rf_1["feature_set"].tolist()
        x = np.arange(len(labels))
        w = 0.35

        ax1.bar(x - w / 2, rf_1["episode_sensitivity_pct"], width=w, label="1-of-1 (single)")
        ax1.bar(x + w / 2, rf_2.set_index("feature_set").reindex(labels)["episode_sensitivity_pct"], width=w, label="2-of-3 (causal)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8.5, rotation=10)
        ax1.set_ylabel("Episode Sensitivity (%)")
        ax1.set_title("FoG-STAR 16-Fold LOSO: Episode Sensitivity (RF)")
        ax1.legend()
        ax1.grid(axis="y", alpha=0.25)

        ax2.bar(x - w / 2, rf_1["false_warnings_per_hour"], width=w, label="1-of-1 (single)")
        ax2.bar(x + w / 2, rf_2.set_index("feature_set").reindex(labels)["false_warnings_per_hour"], width=w, label="2-of-3 (causal)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=8.5, rotation=10)
        ax2.set_ylabel("False Warnings / hour")
        ax2.set_title("FoG-STAR 16-Fold LOSO: False Warnings/Hour (RF)")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(report_dir / "plot_exp7_comparison.png", dpi=200)
        plt.close(fig)

    # 2. Plot Post-Hoc Activity False Alarm Breakdown (RandomForest)
    rf_act = df_act[df_act["model"] == "RandomForest"]
    if not rf_act.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        x = np.arange(len(rf_act))
        ax.bar(x, rf_act["raw_fa_straight_walk"], label="Straight Walking (activity=1)")
        ax.bar(x, rf_act["raw_fa_turning"], bottom=rf_act["raw_fa_straight_walk"], label="Turning (activity=6,7)")
        ax.set_xticks(x)
        ax.set_xticklabels(rf_act["feature_set"].tolist(), fontsize=9, rotation=10)
        ax.set_ylabel("Raw Non-FoG False Warning Windows")
        ax.set_title("Post-Hoc Activity Breakdown of False Warnings (Random Forest)")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(report_dir / "plot_exp7_activity_fa.png", dpi=200)
        plt.close(fig)

    # 3. Dynamic Run-Bound Markdown Report
    lines = [
        "# Experiment 7 — Gyroscope Integration & Turning-Aware Prediction Report",
        "",
        f"**Run ID:** `{validated_run.name}`  ",
        f"**Source Cache:** `{manifest.get('inputs', {}).get('features_exp7', {}).get('path', 'unknown')}` (`sha256={manifest.get('inputs', {}).get('features_exp7', {}).get('sha256', 'unavailable')}`)  ",
        f"**Code Revision:** `{manifest.get('code_revision', 'unavailable')}`",
        "",
        "## 1. Results Table (`exp7_results.csv`)",
        "",
        "| Feature Set | # Feats | Model | Mode | Warned / Elig | Ep Sens (%) | Macro Sens (%) | Median Lead | FA / hour | Pre-FoG F1 | Inf (ms/win) |",
        "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df_res.iterrows():
        med = f"{r['lead_time_median_sec']:.3f} s" if pd.notna(r["lead_time_median_sec"]) else "N/A"
        lines.append(
            f"| `{r['feature_set']}` | {int(r['n_features'])} | `{r['model']}` | `{r['post_processing']}` | "
            f"{int(r['warned_episodes'])} / {int(r['eligible_episodes'])} | {r['episode_sensitivity_pct']:.2f}% | "
            f"{r['macro_sensitivity_pct']:.2f}% | {med} | {r['false_warnings_per_hour']:.2f} | "
            f"{r['prefog_window_f1']:.4f} | {r['inference_ms_per_window']} |"
        )

    report_path = report_dir / "experiment7_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Experiment 7 report and plots generated in {report_dir}!", flush=True)
    return report_path


def main():
    parser = argparse.ArgumentParser(description="Generate Experiment 7 report for a specific evaluation run.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing run directory under exp7_gyro_turning/runs/")
    args = parser.parse_args()
    generate_report_for_run(args.run_dir)


if __name__ == "__main__":
    main()
