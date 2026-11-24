"""Stage 11: twin/edge_snapshot.py -- the compact Layer-5 cache.

The edge is a dumb cache by design: save_snapshot must NOT leak covariance,
dynamics or prior into the synced file, and the fast path must touch
exactly two components (sensor_observation + the exact solver).
"""

import os
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin.edge_snapshot import (
    EdgeState,
    STALE_AFTER_HOURS,
    load_snapshot,
    run_edge_fast_path,
    save_snapshot,
)
from twin.sensor_observation import ObservationError
from twin.state_schema import Prior, state_from_prior
from physiology.numerical_windkessel import simulate

TEST_NPZ = os.path.join(ROOT, "cardiotwin_population_data", "test.npz")
T0 = 1_700_000_000.0
MEAN = np.array([1.30, 0.95, 72.0, 85.0])
COV = np.diag([0.09, 0.09, 16.0, 400.0])


def _state():
    prior = Prior(mean=np.array(MEAN, dtype=np.float64),
                  cov=np.array(COV, dtype=np.float64),
                  quality=0.8, version="test-prior", timestamp=T0,
                  source="ehr_prior")
    state = state_from_prior("p1", prior, T0)
    state.med_effect = 1.0                    # must not survive the snapshot
    state.set_dynamic_state("medication")
    return state


def _window():
    data = np.load(TEST_NPZ, mmap_mode="r")
    return (np.asarray(data["ecg"][0], dtype=np.float64),
            np.asarray(data["ppg"][0], dtype=np.float64),
            float(data["fs"]))


class TestSnapshotRoundTrip(unittest.TestCase):
    def test_saves_exactly_the_compact_payload(self):
        data = save_snapshot(_state())
        self.assertEqual(data["patient_id"], "p1")
        self.assertEqual(data["timestamp"], T0)
        np.testing.assert_allclose(data["theta_mean"], MEAN)
        self.assertEqual(data["stale_after_hours"], STALE_AFTER_HOURS)
        # the edge must NOT receive the posterior machinery
        self.assertNotIn("theta_cov", data)
        self.assertNotIn("med_effect", data)
        self.assertNotIn("active_dynamic_state", data)
        self.assertNotIn("prior", data)

    def test_round_trips_through_load(self):
        edge = load_snapshot(save_snapshot(_state()))
        self.assertIsInstance(edge, EdgeState)
        self.assertEqual(edge.patient_id, "p1")
        self.assertEqual(edge.timestamp, T0)
        np.testing.assert_allclose(edge.theta_mean, MEAN)

    def test_load_rejects_a_corrupt_snapshot(self):
        good = save_snapshot(_state())
        bad = [
            {k: v for k, v in good.items() if k != "theta_mean"},
            dict(good, schema_version=99),
            dict(good, theta_mean=[1.0, 1.0, 70.0, 1e6]),     # out of box
            dict(good, theta_mean=[1.0, 1.0, float("nan"), 80.0]),
            dict(good, timestamp=-1.0),
            42,
        ]
        for data in bad:
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    load_snapshot(data)

    def test_stale_marker(self):
        edge = load_snapshot(save_snapshot(_state()))
        self.assertFalse(edge.is_stale(as_of=T0 + 3600.0))
        self.assertTrue(edge.is_stale(as_of=T0 + (STALE_AFTER_HOURS + 1) * 3600.0))
        # as_of=0 means "the edge supplies no clock": not stale by default
        self.assertFalse(edge.is_stale())
        self.assertEqual(edge.age_hours(T0 + 7200.0), 2.0)


class TestEdgeFastPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ecg, cls.ppg, cls.fs = _window()
        cls.edge = load_snapshot(save_snapshot(_state()))

    def test_fast_path_is_sensor_plus_solver_only(self):
        result = run_edge_fast_path(self.edge, self.ecg, self.ppg, self.fs)
        self.assertEqual(set(result["theta_obs"]), {"R", "C", "HR", "SV"})
        obs = np.array([result["theta_obs"][k] for k in ("R", "C", "HR", "SV")])
        expected = np.asarray(simulate(float(obs[0]), float(obs[1]),
                                       float(obs[2]), float(obs[3])),
                              dtype=np.float64)
        for key, value in zip(("SBP", "DBP", "MAP", "PP"), expected):
            self.assertAlmostEqual(result["pressure"][key], float(value),
                                   places=4)
        self.assertIn("physiologically_plausible", result)
        self.assertIn("stale", result)
        self.assertNotIn("theta_cov", result)

    def test_unusable_window_propagates(self):
        with mock.patch("twin.sensor_observation.observe",
                        side_effect=ObservationError("bad window")):
            with self.assertRaises(ObservationError):
                run_edge_fast_path(self.edge, self.ecg, self.ppg, self.fs)


if __name__ == "__main__":
    unittest.main()