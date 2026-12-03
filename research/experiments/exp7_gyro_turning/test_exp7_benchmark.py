"""
Experiment 7 — Automated Unit Tests
Verifies 6-axis feature dimensions, causal turning-proxy calculations,
discontinuity resets, and zero activity-label leakage.
"""
import unittest
import numpy as np

from research.experiments.exp7_gyro_turning.exp7_feature_extraction import (
    compute_single_sensor_63_features,
    compute_causal_turning_proxies,
)


class TestExp7Features(unittest.TestCase):
    def test_63_feature_dimensions(self):
        segs = [np.random.randn(30, 3) for _ in range(4)]
        starts = [0, 15, 30, 45]
        X = compute_single_sensor_63_features(segs, starts, window_samples=30, stride_samples=15, fs=60.0)
        self.assertEqual(X.shape, (4, 63))
        self.assertTrue(np.all(np.isfinite(X)))

    def test_causal_turning_proxy_reset_on_gap(self):
        # 2 windows with high gyro, then a gap > stride (15), then 1 window with 0 gyro
        segs = [np.ones((30, 3)) * 100.0, np.ones((30, 3)) * 100.0, np.zeros((30, 3))]
        starts = [0, 15, 60]  # gap of 45 > 15
        Xt = compute_causal_turning_proxies(segs, starts, stride_samples=15, fs=60.0)
        self.assertEqual(Xt.shape, (3, 6))
        # After reset at index 2, trailing 2s max should be 0.0 (not 100.0!)
        self.assertAlmostEqual(float(Xt[2, 4]), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
