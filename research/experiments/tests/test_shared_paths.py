"""
Unit tests for research.experiments.shared.paths:
  - Repository-root resolution and CWD independence
  - Expected dataset and Exp7 cache path resolution
  - Non-mutating behavior (no files or directories created during path resolution)
"""

import os
import tempfile
import unittest
from pathlib import Path

from research.experiments.shared import paths


class TestSharedPaths(unittest.TestCase):
    def test_repo_root_markers_and_start_override(self):
        root = paths.get_repo_root()
        self.assertEqual(root, paths.REPO_ROOT)
        self.assertTrue((root / "prototype" / "data").is_dir())
        self.assertTrue((root / "research" / "experiments").is_dir())

        from_deep_file = paths.get_repo_root(
            root / "research" / "experiments" / "exp10_reproducibility_audit" / "exp10_audit.py"
        )
        self.assertEqual(from_deep_file, root)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                paths.get_repo_root(Path(tmp))

    def test_cwd_independent_resolution(self):
        expected_root = paths.get_repo_root()
        expected_daphnet = paths.get_daphnet_dir()
        expected_cache = paths.get_exp7_cache_paths()

        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                self.assertEqual(paths.get_repo_root(), expected_root)
                self.assertEqual(paths.get_daphnet_dir(), expected_daphnet)
                self.assertEqual(paths.get_exp7_cache_paths(), expected_cache)
            finally:
                os.chdir(prev_cwd)

    def test_expected_dataset_and_cache_paths(self):
        root = paths.REPO_ROOT
        self.assertEqual(paths.PROTOTYPE_DIR, root / "prototype")
        self.assertEqual(paths.DATA_ROOT, root / "prototype" / "data")
        self.assertEqual(paths.EXPERIMENTS_ROOT, root / "research" / "experiments")
        self.assertTrue(paths.DAPHNET_DIR.is_dir())
        self.assertTrue(any(paths.DAPHNET_DIR.glob("S*R*.txt")))
        self.assertEqual(paths.get_daphnet_dir(), paths.DAPHNET_DIR)

        self.assertTrue(paths.FOGSTAR_DIR.is_dir())
        self.assertTrue(paths.FOGSTAR_SENSOR_FILE.is_file())
        self.assertTrue(paths.FOGSTAR_CLINICAL_FILE.is_file())

        feat_path, meta_path = paths.get_exp7_cache_paths()
        self.assertEqual(feat_path, paths.EXPERIMENTS_ROOT / "exp7_gyro_turning" / "features_exp7.npz")
        self.assertEqual(meta_path, paths.EXPERIMENTS_ROOT / "exp7_gyro_turning" / "meta_exp7.csv")
        self.assertTrue(feat_path.is_file())
        self.assertTrue(meta_path.is_file())

    def test_path_resolution_is_non_mutating(self):
        nested = paths.REPO_ROOT / "research" / "research"
        self.assertFalse(nested.exists())

        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp) / "fake_repo"
            daph_dir = fake_root / "prototype" / "data" / "daphnet"
            daph_dir.mkdir(parents=True)
            (fake_root / "research" / "experiments").mkdir(parents=True)
            sample_file = daph_dir / "S01R01.txt"
            sample_file.write_text("0 0 0 0 0 0 0 0 0 0 0\n", encoding="utf-8")

            before = sorted(str(p.relative_to(fake_root)) for p in fake_root.rglob("*"))
            resolved_root = paths.get_repo_root(fake_root / "research" / "experiments")
            resolved_daph = paths.get_daphnet_dir(resolved_root)
            resolved_cache = paths.get_exp7_cache_paths(resolved_root)
            after = sorted(str(p.relative_to(fake_root)) for p in fake_root.rglob("*"))

            self.assertEqual(resolved_root, fake_root.resolve())
            self.assertEqual(resolved_daph, daph_dir.resolve())
            self.assertFalse(resolved_cache[0].exists())
            self.assertEqual(before, after)

        self.assertFalse(nested.exists())


if __name__ == "__main__":
    unittest.main()
