"""
Infrastructure Regression & Integration Tests:
  - run_manager.py (repo root, unique run dirs, collision protection, manifest hashes)
  - research/research/ non-creation regression on Exp3 import
  - prediction_schema.py validation & Exp9 decoupled analyze_from_saved_predictions()
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from research.experiments.prediction_schema import validate_prediction_df, verify_paired_alignment
from research.experiments.run_manager import (
    get_repo_root,
    require_run_dir,
    resolve_run_dir,
    write_run_manifest,
)


class TestInfrastructure(unittest.TestCase):
    def test_run_manager_isolation_and_manifest(self):
        root = get_repo_root()
        self.assertTrue((root / "prototype" / "data").is_dir())
        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = Path(tmp) / "exp_dummy"
            exp_dir.mkdir()
            r1 = resolve_run_dir(exp_dir, create=True)
            r2 = resolve_run_dir(exp_dir, create=True)
            self.assertNotEqual(r1, r2)
            self.assertEqual(require_run_dir(r1, exp_dir), r1)
            with self.assertRaises(ValueError):
                require_run_dir(exp_dir / "runs", exp_dir)
            with self.assertRaises(FileExistsError):
                resolve_run_dir(exp_dir, run_id=r1.name, create=True)

            out_f = r1 / "result.txt"
            out_f.write_text("ok", encoding="utf-8")
            m_path = write_run_manifest(r1, experiment_id="Dummy", config={"seed": 42}, outputs=[out_f])
            m = json.loads(m_path.read_text(encoding="utf-8"))
            self.assertEqual(m["effective_config"]["seed"], 42)
            self.assertEqual(len(m["outputs"]["result.txt"]["sha256"]), 64)

    def test_no_nested_research_research_created_on_exp3_import(self):
        root = get_repo_root()
        nested = root / "research" / "research"
        self.assertFalse(nested.exists())
        import research.experiments.exp3_personalization.prefog_exp3_personalization  # noqa: F401
        self.assertFalse(nested.exists())

    def test_prediction_schema_and_exp9_decoupled_execution(self):
        df7 = pd.DataFrame({
            "y_true": [0, 1, 0, 1],
            "y_pred": [0, 1, 0, 0],
            "prob_prefog": [0.1, 0.8, 0.2, 0.3],
            "participant_id": ["P1", "P1", "P2", "P2"],
            "recording_id": ["R1", "R1", "R2", "R2"],
            "window_start_sample": [0, 15, 0, 15],
            "window_end_sample": [30, 45, 30, 45],
            "window_end_sec": [0.5, 0.75, 0.5, 0.75],
            "fog_episode_id": ["", "ep1", "", "ep2"],
            "fold_id": ["P1", "P1", "P2", "P2"],
            "config_id": ["Exp7_D"] * 4,
        })
        df8 = df7.copy()
        df8["config_id"] = "Exp8_C"
        df8["p_turn"] = [0.1, 0.9, 0.2, 0.8]
        df8["pred_turn"] = [0, 1, 0, 1]

        validate_prediction_df(df7, require_turning_cols=False)
        validate_prediction_df(df8, require_turning_cols=True)
        verify_paired_alignment(df7, df8)

        # Incompatible alignment should raise ValueError
        df_bad = df8.iloc[:-1].copy()
        with self.assertRaises(ValueError):
            verify_paired_alignment(df7, df_bad)

        # Test Exp9 analyze_from_saved_predictions without retraining
        from research.experiments.exp9_robustness_validation import exp9_analysis
        with tempfile.TemporaryDirectory() as tmp:
            p7 = Path(tmp) / "exp7.csv"
            p8 = Path(tmp) / "exp8.csv"
            df7.to_csv(p7, index=False)
            df8.to_csv(p8, index=False)
            run_dir = exp9_analysis.analyze_from_saved_predictions(p7, p8)
            try:
                self.assertTrue((run_dir / "exp9_participant_comparison.csv").is_file())
                self.assertTrue((run_dir / "exp9_bootstrap_results.csv").is_file())
                self.assertTrue((run_dir / "manifest.json").is_file())
            finally:
                shutil.rmtree(run_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
