"""
Clean-subprocess integration tests for canonical research.experiments.* package imports:
  - Exp1-Exp10 and shared infrastructure modules import in fresh Python subprocesses
  - Re-exported/upstream functions preserve identical object identity across import paths
  - Imports do not create directories, mutate historical files, or trigger execution
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from research.experiments.shared.paths import EXPERIMENTS_ROOT, REPO_ROOT


def _snapshot_files(root: Path) -> dict[str, int]:
    """Return relative file paths -> byte sizes under ``root`` excluding __pycache__."""
    snapshot = {}
    for p in root.rglob("*"):
        if "__pycache__" in p.parts:
            continue
        if p.is_file():
            snapshot[str(p.relative_to(root))] = p.stat().st_size
    return snapshot


def _run_clean_python(code: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Subprocess failed with code {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


class TestPackageImports(unittest.TestCase):
    def test_shared_and_exp1_to_exp10_canonical_imports_in_clean_subprocess(self):
        before_files = _snapshot_files(EXPERIMENTS_ROOT)
        nested = REPO_ROOT / "research" / "research"
        self.assertFalse(nested.exists())

        script = """
import importlib
import json

modules = [
    "research.experiments.shared.paths",
    "research.experiments.run_manager",
    "research.experiments.prediction_schema",
    "research.experiments.prefog_baseline",
    "research.experiments.exp2_highres.prefog_exp2_highres",
    "research.experiments.exp3_personalization.prefog_exp3_personalization",
    "research.experiments.exp4_dataset_window_benchmark.exp4_pipeline",
    "research.experiments.exp4_dataset_window_benchmark.inspect_datasets",
    "research.experiments.exp4_dataset_window_benchmark.run_exp4_benchmark",
    "research.experiments.exp5_false_alarm_suppression.exp5_pipeline",
    "research.experiments.exp5_false_alarm_suppression.run_exp5_benchmark",
    "research.experiments.exp6_feature_engineering.exp6_pipeline",
    "research.experiments.exp6_feature_engineering.run_exp6_benchmark",
    "research.experiments.exp7_gyro_turning.exp7_feature_extraction",
    "research.experiments.exp7_gyro_turning.exp7_evaluate",
    "research.experiments.exp7_gyro_turning.exp7_report",
    "research.experiments.exp8_turning_aware.exp8_pipeline",
    "research.experiments.exp8_turning_aware.run_exp8_benchmark",
    "research.experiments.exp9_robustness_validation.exp9_analysis",
    "research.experiments.exp10_reproducibility_audit.exp10_audit",
]

imported = {}
for name in modules:
    mod = importlib.import_module(name)
    imported[name] = mod

paths_mod = imported["research.experiments.shared.paths"]
rm_mod = imported["research.experiments.run_manager"]
ps_mod = imported["research.experiments.prediction_schema"]
e1 = imported["research.experiments.prefog_baseline"]
e2 = imported["research.experiments.exp2_highres.prefog_exp2_highres"]
e3 = imported["research.experiments.exp3_personalization.prefog_exp3_personalization"]
e4 = imported["research.experiments.exp4_dataset_window_benchmark.exp4_pipeline"]
e5 = imported["research.experiments.exp5_false_alarm_suppression.exp5_pipeline"]
r5 = imported["research.experiments.exp5_false_alarm_suppression.run_exp5_benchmark"]
e6 = imported["research.experiments.exp6_feature_engineering.exp6_pipeline"]
r6 = imported["research.experiments.exp6_feature_engineering.run_exp6_benchmark"]
f7 = imported["research.experiments.exp7_gyro_turning.exp7_feature_extraction"]
ev7 = imported["research.experiments.exp7_gyro_turning.exp7_evaluate"]
e8 = imported["research.experiments.exp8_turning_aware.exp8_pipeline"]
r8 = imported["research.experiments.exp8_turning_aware.run_exp8_benchmark"]
e9 = imported["research.experiments.exp9_robustness_validation.exp9_analysis"]
e10 = imported["research.experiments.exp10_reproducibility_audit.exp10_audit"]

checks = {
    "imported_count": len(imported),
    "rm_repo_root_identity": rm_mod.get_repo_root is paths_mod.get_repo_root,
    "exp1_proto_root": str(e1.PROTOTYPE_DIR) == str(paths_mod.PROTOTYPE_DIR),
    "exp3_exp2_identity": e3.exp2 is e2,
    "exp5_exp4_identity": e5.build_model is e4.build_model,
    "exp6_exp5_identity": e6.extract_daphnet_exp5_data is e5.extract_daphnet_exp5_data,
    "exp6_runner_identity": r6.nested_inner_loso_select is r5.nested_inner_loso_select,
    "exp7_exp6_identity": f7.compute_frequency_features is e6.compute_frequency_features,
    "exp7_eval_identity": ev7.apply_causal_postprocessing is e5.apply_causal_postprocessing,
    "exp8_exp5_identity": e8.apply_causal_postprocessing is e5.apply_causal_postprocessing,
    "exp8_runner_identity": r8.load_exp7_cached is e8.load_exp7_cached,
    "exp9_exp8_identity": e9.load_exp7_cached is e8.load_exp7_cached,
    "exp9_schema_identity": e9.validate_prediction_df is ps_mod.validate_prediction_df,
    "exp10_root_match": str(e10.ROOT_DIR) == str(paths_mod.REPO_ROOT),
}
print(json.dumps(checks))
"""
        result = _run_clean_python(script)
        self.assertEqual(result["imported_count"], 20)
        for key, value in result.items():
            if key != "imported_count":
                self.assertTrue(value, f"Failed import identity check: {key}")

        self.assertFalse(nested.exists())
        after_files = _snapshot_files(EXPERIMENTS_ROOT)
        self.assertEqual(before_files, after_files)

    def test_module_identity_across_sub_and_parent_imports_in_clean_subprocess(self):
        script = """
import json
import sys
import research.experiments.shared.paths as p_pkg
from research.experiments.shared import paths as p_from
import research.experiments.exp2_highres.prefog_exp2_highres as e2_pkg
from research.experiments.exp3_personalization import prefog_exp3_personalization as e3_from
from research.experiments.exp10_reproducibility_audit import exp10_audit as e10_from

print(json.dumps({
    "paths_same": p_pkg is p_from,
    "exp2_same": e3_from.exp2 is e2_pkg,
    "paths_in_sys_modules": "research.experiments.shared.paths" in sys.modules,
    "exp10_root_exists": e10_from.ROOT_DIR.is_dir(),
}))
"""
        result = _run_clean_python(script)
        self.assertTrue(all(result.values()), f"Unexpected subprocess check failure: {result}")


if __name__ == "__main__":
    unittest.main()
