"""Gate 6/7: synthetic cohort reproducibility and split integrity."""

import json
import os
import tempfile
import unittest

import numpy as np

from ehr.clinical_scores import bp_category
from physiology.numerical_windkessel import C_RANGE, HR_RANGE, R_RANGE, SV_RANGE
from training.synthetic_cohort import (
    SCENARIOS,
    STATIC_FIELDS,
    generate_cohort,
    write_cohort,
)


class TestSyntheticCohort(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.arrays = generate_cohort(
            patients=10, visits_min=2, visits_max=3, seed=7, verbose=False)

    def test_core_shapes_and_versions(self):
        a = self.arrays
        n = len(a["patient_ids"])
        self.assertEqual(a["ecg"].shape, (n, 3750))
        self.assertEqual(a["ppg"].shape, (n, 3750))
        for key in ("theta_true", "x_bar", "prior_mean"):
            self.assertEqual(a[key].shape, (n, 4))
        self.assertEqual(a["prior_cov"].shape, (n, 4, 4))
        self.assertEqual(a["features"].shape, (n, 12))
        self.assertEqual(a["static"].shape, (n, len(STATIC_FIELDS)))
        self.assertEqual(str(a["cohort_version"]), "synthetic-cohort-v1")

    def test_theta_is_inside_the_physiological_box(self):
        theta = self.arrays["theta_true"]
        bounds = np.array([R_RANGE, C_RANGE, HR_RANGE, SV_RANGE])
        self.assertTrue(np.all(theta >= bounds[:, 0] - 1e-5))
        self.assertTrue(np.all(theta <= bounds[:, 1] + 1e-5))

    def test_labels_come_from_the_exact_solver(self):
        a = self.arrays
        np.testing.assert_allclose(a["labels"], a["x_bar"][:, :2], rtol=1e-6)
        for i in range(min(12, len(a["labels"]))):
            sbp, dbp = a["x_bar"][i, 0], a["x_bar"][i, 1]
            self.assertGreaterEqual(sbp, dbp)
            self.assertIn(bp_category(float(sbp), float(dbp)),
                          ("Normal", "Elevated", "Hypertension Stage 1",
                           "Hypertension Stage 2", "Hypertensive Crisis"))

    def test_prior_is_built_from_measured_not_latent_theta(self):
        a = self.arrays
        self.assertTrue(np.all(np.isfinite(a["prior_mean"])))
        self.assertTrue(np.all(a["prior_quality"] >= 0.0))
        self.assertTrue(np.all(a["prior_quality"] <= 1.0))
        for cov in a["prior_cov"][:12]:
            self.assertTrue(np.allclose(cov, cov.T, atol=1e-6))
            self.assertTrue(np.all(np.linalg.eigvalsh(cov) >= -1e-6))
        # The measured cuff differs from the exact pressure by design.
        self.assertFalse(np.allclose(a["measured_bp"], a["labels"]))

    def test_repeated_visits_are_ordered(self):
        order = np.argsort(np.asarray(self.arrays["patient_ids"]), kind="stable")
        ids = np.asarray(self.arrays["patient_ids"])[order]
        visits = np.asarray(self.arrays["visit_index"])[order]
        for pid in set(ids.tolist()):
            rows = np.where(ids == pid)[0]
            self.assertGreaterEqual(len(rows), 2, pid)
            self.assertTrue(np.all(np.diff(visits[rows]) >= 0), pid)

    def test_record_statuses_are_legal(self):
        statuses = set(np.asarray(self.arrays["record_status"]).tolist())
        self.assertTrue(statuses <= {"validated", "needs_review", "rejected"})

    def test_deterministic_for_a_fixed_seed(self):
        again = generate_cohort(patients=10, visits_min=2, visits_max=3,
                                seed=7, verbose=False)
        np.testing.assert_array_equal(again["theta_true"],
                                      self.arrays["theta_true"])
        np.testing.assert_array_equal(again["ppg"], self.arrays["ppg"])

    def test_write_cohort_groups_patients_and_writes_manifest(self):
        arrays = generate_cohort(patients=12, visits_min=2, visits_max=2,
                                 seed=3, verbose=False)
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = write_cohort(arrays, tmp, seed=3, patients=12,
                                         visits_min=2, visits_max=2)
            ids = {}
            for split in ("train", "val", "test"):
                path = os.path.join(tmp, f"{split}.npz")
                self.assertTrue(os.path.exists(path))
                with np.load(path) as data:
                    ids[split] = set(np.asarray(data["patient_ids"]).tolist())
            self.assertEqual(ids["train"] & ids["val"], set())
            self.assertEqual(ids["train"] & ids["test"], set())
            self.assertEqual(ids["val"] & ids["test"], set())
            self.assertEqual(len(ids["train"] | ids["val"] | ids["test"]), 12)

            with open(manifest_path, encoding="utf-8") as fh:
                manifest = json.load(fh)
            self.assertEqual(manifest["validation_status"], "synthetic_only")
            self.assertEqual(manifest["metrics"]["patients"], 12)
            self.assertEqual(manifest["data"]["fs"], 125.0)

    def test_scenarios_are_known_labels_and_corruption_is_flagged(self):
        self.assertTrue(set(np.asarray(self.arrays["scenario"]).tolist())
                        <= set(SCENARIOS))
        self.assertIn(np.asarray(self.arrays["corrupted"]).dtype, (bool,))
        self.assertEqual(self.arrays["feature_flags"].shape,
                         (len(self.arrays["patient_ids"]), 3))


if __name__ == "__main__":
    unittest.main()
