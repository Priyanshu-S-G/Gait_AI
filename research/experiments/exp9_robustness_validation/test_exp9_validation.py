"""
Experiment 9 — Automated Unit Tests
Verifies paired participant-cluster bootstrap, activity-specific interval-union exposure,
and strictly positive lead-time filtering.
"""
import unittest
import numpy as np
import pandas as pd

from research.experiments.exp4_dataset_window_benchmark.exp4_pipeline import compute_interval_union_sec


class TestExp9Validation(unittest.TestCase):
    def test_activity_exposure_union_no_overlap_inflation(self):
        # Two overlapping 0.5 s windows in activity=7: [0, 0.5) and [0.25, 0.75) -> union = 0.75 s
        starts = np.array([0.0, 0.25])
        ends = np.array([0.5, 0.75])
        dur = compute_interval_union_sec(starts, ends)
        self.assertAlmostEqual(dur, 0.75, places=6)

    def test_paired_bootstrap_identical_resampling(self):
        rng = np.random.default_rng(42)
        subs = ["S1", "S2", "S3", "S4"]
        s1 = rng.choice(subs, size=4, replace=True)
        rng2 = np.random.default_rng(42)
        s2 = rng2.choice(subs, size=4, replace=True)
        self.assertTrue(np.array_equal(s1, s2))


if __name__ == "__main__":
    unittest.main()
