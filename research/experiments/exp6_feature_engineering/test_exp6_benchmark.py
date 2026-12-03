"""
Experiment 6 — Automated Unit Tests
Verifies causal frequency, temporal, and cross-axis feature extractors, zero-variance safety,
and feature-name alignment.
"""
import unittest
import numpy as np

from research.experiments.exp6_feature_engineering.exp6_pipeline import (
    get_feature_names,
    compute_frequency_features,
    compute_cross_axis_features,
)


class TestExp6Features(unittest.TestCase):
    def test_feature_names_counts(self):
        names = get_feature_names()
        self.assertEqual(len(names["base"]), 18)
        self.assertEqual(len(names["freq"]), 24)
        self.assertEqual(len(names["temp"]), 9)
        self.assertEqual(len(names["cross"]), 12)

    def test_frequency_features_freeze_band_detection(self):
        # 32 samples at 64 Hz (0.5 s), 6.0 Hz sine wave -> inside freeze band (3-8 Hz)
        t = np.arange(32) / 64.0
        sig = np.sin(2.0 * np.pi * 6.0 * t)
        seg = np.column_stack([sig, sig, sig])
        feats = compute_frequency_features(seg, fs=64.0)
        self.assertEqual(len(feats), 24)
        self.assertTrue(np.all(np.isfinite(feats)))
        # dom_freq_hz for axis 0 should be 6.0 Hz, freeze_index > 1.0
        self.assertAlmostEqual(feats[0], 6.0, places=3)
        self.assertGreater(feats[6], 1.0)

    def test_zero_variance_safety(self):
        seg = np.ones((32, 3), dtype=float) * 5.0
        f_freq = compute_frequency_features(seg, fs=64.0)
        f_cross = compute_cross_axis_features(seg)
        self.assertEqual(len(f_freq), 24)
        self.assertEqual(len(f_cross), 12)
        self.assertTrue(np.all(np.isfinite(f_freq)))
        self.assertTrue(np.all(np.isfinite(f_cross)))
        self.assertEqual(f_cross[0], 0.0)  # corr_xy


if __name__ == "__main__":
    unittest.main()

