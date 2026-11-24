"""Time-forward split for repeated-visit data."""

import unittest

import numpy as np

from training.splits import temporal_split


class TestTemporalSplit(unittest.TestCase):

    def test_split_is_time_forward_and_complete(self):
        ts = np.arange(100, dtype=float)
        tr, va, te = temporal_split(ts)
        self.assertTrue(np.all(ts[tr] < ts[va].min()))
        self.assertTrue(np.all(ts[va] < ts[te].min()))
        self.assertEqual(len(tr) + len(va) + len(te), 100)
        self.assertEqual(len(set(tr) | set(va) | set(te)), 100)

    def test_ties_stay_on_one_side(self):
        ts = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4], dtype=float)
        tr, va, te = temporal_split(ts, train_frac=0.3, val_frac=0.3)
        for left, right in ((tr, va), (va, te)):
            if len(left) and len(right):
                self.assertNotEqual(ts[left].max(), ts[right].min())

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            temporal_split([])
        with self.assertRaises(ValueError):
            temporal_split([1.0, np.nan])
        with self.assertRaises(ValueError):
            temporal_split([1.0, 2.0, 3.0], train_frac=0.8, val_frac=0.3)

    def test_patients_may_cross_sides_by_design(self):
        ts = np.array([1.0, 2.0, 3.0, 4.0])
        patients = np.array(["p1", "p1", "p2", "p2"])
        tr, va, te = temporal_split(ts, train_frac=0.5, val_frac=0.25)
        self.assertIn("p1", set(patients[tr]))
        self.assertIn("p2", set(patients[te]))


if __name__ == "__main__":
    unittest.main()
