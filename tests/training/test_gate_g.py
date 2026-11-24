"""Gate G criteria are predeclared and evaluated deterministically."""

import unittest

from training.eval_gate_g import REQUIRED_ARMS, evaluate_gate


def _arm(value: float):
    return {"mean_rmse": value, "sbp_rmse": value, "dbp_rmse": value,
            "hr_rmse": 3.0}


def _metrics(values, validation_status="synthetic_only"):
    return {"validation_status": validation_status,
            "arms": {name: _arm(values[name]) for name in REQUIRED_ARMS}}


class TestGateG(unittest.TestCase):

    def test_expected_pass(self):
        report = evaluate_gate(_metrics({
            "sensor_mimic_only": 73.0,
            "sensor_only": 28.0,
            "prior_only": 39.0,
            "bayesian_fusion": 25.0,
            "prior_aware_net": 18.0,
        }))
        self.assertTrue(report["gate_pass"])
        self.assertFalse(report["clinical_validation"])

    def test_fusion_that_hurts_fails(self):
        report = evaluate_gate(_metrics({
            "sensor_mimic_only": 73.0,
            "sensor_only": 28.0,
            "prior_only": 39.0,
            "bayesian_fusion": 35.0,
            "prior_aware_net": 18.0,
        }))
        self.assertFalse(report["gate_pass"])
        self.assertFalse(report["criteria"]["G2_fusion_beats_sensor"]["pass"])

    def test_learned_model_must_beat_both(self):
        report = evaluate_gate(_metrics({
            "sensor_mimic_only": 73.0,
            "sensor_only": 20.0,
            "prior_only": 39.0,
            "bayesian_fusion": 19.0,
            "prior_aware_net": 21.0,
        }))
        self.assertFalse(report["gate_pass"])
        self.assertFalse(report["criteria"]["G4_learned_beats_both"]["pass"])

    def test_wrong_labelling_fails(self):
        report = evaluate_gate(_metrics({
            "sensor_mimic_only": 73.0,
            "sensor_only": 28.0,
            "prior_only": 39.0,
            "bayesian_fusion": 25.0,
            "prior_aware_net": 18.0,
        }, validation_status="research_only"))
        self.assertFalse(report["gate_pass"])

    def test_missing_arm_fails_closed(self):
        report = evaluate_gate({"validation_status": "synthetic_only",
                                "arms": {}})
        self.assertFalse(report["gate_pass"])
        self.assertEqual(report["verdict"], "missing_arms")


if __name__ == "__main__":
    unittest.main()
