"""Fast Stage 3 end-to-end smoke test across Exp7 -> Exp8 -> Exp9 -> Exp10."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research.experiments.exp7_gyro_turning import exp7_evaluate, exp7_report
from research.experiments.exp8_turning_aware import run_exp8_benchmark
from research.experiments.exp9_robustness_validation import exp9_analysis
from research.experiments.exp10_reproducibility_audit import exp10_audit
from research.experiments.prediction_schema import validate_prediction_df


def _build_synthetic_exp7_cache(cache_dir: Path) -> None:
    rng = np.random.default_rng(123)
    fs = 60.0
    rows = []
    feats_list = []

    for sub in (101, 102, 103):
        for w_idx in range(36):
            rec = f"P{sub}_R01"
            start_samp = w_idx * 16
            end_samp = start_samp + 64
            start_sec = start_samp / fs
            end_sec = end_samp / fs

            is_pf = 8 <= w_idx < 14 or 22 <= w_idx < 28
            ep_id = (sub * 10 + 1) if (8 <= w_idx < 14) else ((sub * 10 + 2) if (22 <= w_idx < 28) else -1)
            onset_samp = (14 * 16 + 64) if (8 <= w_idx < 14) else ((28 * 16 + 64) if (22 <= w_idx < 28) else np.nan)
            onset_sec = onset_samp / fs if not np.isnan(onset_samp) else np.nan
            act = "turn" if (w_idx % 2 == 0) else "walk"

            vec = rng.normal(0.0, 1.0, size=132)
            if is_pf:
                vec[:20] += 2.2
            if act == "turn":
                vec[126:] += 2.0

            feats_list.append(vec)
            rows.append(
                {
                    "participant_id": sub,
                    "recording_id": rec,
                    "fog_episode_id": ep_id,
                    "window_start_sample": start_samp,
                    "window_end_sample": end_samp,
                    "window_start_sec": start_sec,
                    "window_end_sec": end_sec,
                    "fog_onset_sample": onset_samp,
                    "fog_onset_sec": onset_sec,
                    "actual_class": 1 if is_pf else 0,
                    "activity_code": act,
                }
            )

    X_d = np.vstack(feats_list)
    meta_df = pd.DataFrame(rows)
    y = meta_df["actual_class"].to_numpy(dtype=int)
    subj = meta_df["participant_id"].to_numpy(dtype=int)

    np.savez_compressed(
        cache_dir / "features_exp7.npz",
        A_Acc_63=X_d[:, :63],
        B_Gyro_63=X_d[:, 63:126],
        C_AccGyro_126=X_d[:, :126],
        D_AccGyro_Turning_132=X_d,
        y=y,
        subj=subj,
    )
    meta_df.to_csv(cache_dir / "meta_exp7.csv", index=False)


class SmokePipelineTests(unittest.TestCase):
    def test_exp7_to_exp10_synthetic_handoff_smoke(self) -> None:
        exp_runs_dirs = [
            exp7_evaluate.EXP7_DIR / "runs",
            run_exp8_benchmark.EXP8_DIR / "runs",
            exp9_analysis.EXP9_DIR / "runs",
            exp10_audit.EXP10_DIR / "runs",
            exp10_audit.EXP10_DIR / "audit_runs",
        ]
        snapshots = {
            d: (d.exists(), set(d.iterdir()) if d.exists() else set())
            for d in exp_runs_dirs
        }

        try:
            with tempfile.TemporaryDirectory() as tmp:
                cache_dir = Path(tmp) / "cache"
                cache_dir.mkdir(parents=True)
                _build_synthetic_exp7_cache(cache_dir)

                # Stage A: Exp7 evaluation + isolated report
                exp7_run = exp7_evaluate.main(cache_dir=cache_dir, n_jobs=1)
                self.assertEqual(
                    json.loads((exp7_run / "manifest.json").read_text(encoding="utf-8"))["status"],
                    "completed",
                )
                p7 = exp7_run / "predictions" / "D_AccGyro_Turning_132_RandomForest.csv"
                self.assertTrue(p7.exists())
                validate_prediction_df(pd.read_csv(p7), require_turning_cols=False, expected_fs_hz=60.0)

                report_path = exp7_report.generate_report_for_run(exp7_run)
                self.assertTrue(report_path.exists())

                # Stage B: Exp8 evaluation + Config C probability verification
                exp8_run = run_exp8_benchmark.main(cache_dir=cache_dir, n_jobs=1)
                self.assertEqual(
                    json.loads((exp8_run / "manifest.json").read_text(encoding="utf-8"))["status"],
                    "completed",
                )
                p8 = exp8_run / "predictions" / "C_TwoStage_Hierarchical.csv"
                self.assertTrue(p8.exists())
                df8 = pd.read_csv(p8)
                validate_prediction_df(df8, require_turning_cols=True, expected_fs_hz=60.0)

                # Stage C: Exp9 decoupled execution from Exp7 D and Exp8 C predictions
                exp9_run = exp9_analysis.analyze_from_saved_predictions(p7, p8)
                self.assertEqual(
                    json.loads((exp9_run / "manifest.json").read_text(encoding="utf-8"))["status"],
                    "completed",
                )
                self.assertTrue((exp9_run / "exp9_bootstrap_results.csv").exists())
                self.assertTrue((exp9_run / "exp9_leadtime_analysis.csv").exists())

                # Stage D: Exp10 live run audit verifies fresh runs + manifest hashes + metrics
                exp10_run = exp10_audit.main()
                live_df = pd.read_csv(exp10_run / "live_run_evidence_audit.csv")
                for exp_label, expected_recomp in (
                    ("Exp 7", "D_AccGyro_Turning_132_RandomForest.csv"),
                    ("Exp 8", "C_TwoStage_Hierarchical.csv"),
                    ("Exp 9", "none"),
                ):
                    row = live_df[live_df["experiment"] == exp_label].iloc[0]
                    self.assertGreaterEqual(int(row["runs_found"]), 1)
                    self.assertTrue(bool(row["manifest_hashes_valid"]))
                    self.assertTrue(bool(row["manifest_inputs_valid"]))
                    self.assertTrue(bool(row["dataset_provenance_recorded"]))
                    self.assertTrue(bool(row["predictions_schema_valid"]))
                    self.assertEqual(row["recomputed_prediction_files"], expected_recomp)
        finally:
            for d, (existed_before, before_items) in snapshots.items():
                if d.exists():
                    for item in list(d.iterdir()):
                        if item not in before_items:
                            shutil.rmtree(item, ignore_errors=True)
                    if not existed_before and d.exists() and not any(d.iterdir()):
                        d.rmdir()


if __name__ == "__main__":
    unittest.main()
