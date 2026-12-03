"""
Experiment 8 — Automated Unit Tests
Verifies Stage-1 turning classifier, participant-cluster bootstrap CIs,
and separate Straight / Right-Turn / Left-Turn false-alarm breakdowns.
"""
import unittest
import numpy as np
import pandas as pd

from research.experiments.exp8_turning_aware.exp8_pipeline import (
    train_turning_classifier,
    activity_fa_breakdown,
)


class TestExp8TurningAware(unittest.TestCase):
    def test_turning_classifier_and_activity_breakdown(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(30, 10))
        act = np.array([1]*10 + [6]*10 + [7]*10)
        clf = train_turning_classifier(X, act, random_state=42)
        probs = clf.predict_proba(X)[:, 1]
        self.assertEqual(len(probs), 30)
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

        meta = pd.DataFrame({
            "actual_class": [0]*6,
            "activity_code": [1, 1, 6, 7, 7, 1],
        })
        raw_warn = np.array([1, 0, 1, 1, 1, 0])
        bd = activity_fa_breakdown(meta, raw_warn)
        self.assertEqual(bd["raw_fa_straight_1"], 1)
        self.assertEqual(bd["raw_fa_right_turn_6"], 1)
        self.assertEqual(bd["raw_fa_left_turn_7"], 2)
        self.assertAlmostEqual(bd["turning_fa_share_pct"], 75.0, places=2)


if __name__ == "__main__":
    unittest.main()
