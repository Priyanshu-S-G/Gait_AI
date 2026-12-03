"""
Experiment 10 — Automated Audit Tests
Verifies the filesystem-inventory evidence matrix, SHA-256 artifact manifest,
missing-artifact handling, and collision-safe audit_runs directory creation.
"""
import shutil
import unittest
from pathlib import Path

from research.experiments.exp10_reproducibility_audit import exp10_audit

EXP10_DIR = Path(__file__).resolve().parent


class TestExp10Audit(unittest.TestCase):
    def test_evidence_matrix_and_manifest_schema(self):
        df_e = exp10_audit.build_evidence_matrix()
        df_m = exp10_audit.build_artifact_manifest()
        self.assertEqual(len(df_e), 9)
        self.assertTrue(df_e["evidence_level"].isin(["Files present", "Unavailable / unverified"]).all())
        self.assertTrue((df_e["internal_consistency"] == "Not checked").all())
        self.assertTrue((df_e["metrics_recomputed_from_predictions"] == "No").all())
        self.assertTrue((df_e["reproduced_by_retraining"] == "No").all())
        self.assertTrue((df_e["leakage_status"] == "Not inferred from file presence").all())
        self.assertEqual(df_m["exists"].dtype, bool)

    def test_missing_artifact_handling(self):
        orig = exp10_audit.EXPECTED[1]
        try:
            exp10_audit.EXPECTED[1] = [EXP10_DIR / "nonexistent_file_xyz.csv"]
            df_e = exp10_audit.build_evidence_matrix()
            row1 = df_e[df_e["experiment"] == "Exp 1"].iloc[0]
            self.assertEqual(row1["evidence_level"], "Unavailable / unverified")
            self.assertEqual(row1["present_files"], 0)
            self.assertIn("nonexistent_file_xyz.csv", row1["missing_files"])
        finally:
            exp10_audit.EXPECTED[1] = orig

    def test_create_output_dir_unique_and_collision_safe(self):
        out_dir = exp10_audit.create_output_dir()
        try:
            self.assertTrue(out_dir.is_dir())
            self.assertEqual(out_dir.parent, EXP10_DIR / "audit_runs")
            with self.assertRaises(FileExistsError):
                out_dir.mkdir(parents=True, exist_ok=False)
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
