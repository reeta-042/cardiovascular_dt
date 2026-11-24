"""Gate 1 coverage for twin/state_transition.py (build README section 7,
gate 1: "state_transition.py (guardrail enforcement, decay math)").

LEVEL 0 ONLY: these tests check that the equations do what they claim
(analytically), not that tau / alpha_R / the process-noise scale describe
real patients. new_architecture_readme.md section 6 says the same.
"""

import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin.state_schema import DYNAMIC_STATES, State
from twin.state_transition import (
    ALPHA_R,
    DAY_SECONDS,
    MAX_MED_EFFECT,
    STUB_DYNAMIC_STATES,
    TAU_MEDICATION_HOURS,
    add_dose,
    decay_medication_effect,
    medication_r_rescale,
    predict,
    process_covariance,
    r_scale_from_effect,
)
from twin.uncertainty import THETA_BOUNDS, is_psd

MEAN0 = np.array([1.0, 1.0, 70.0, 80.0])
COV0 = np.diag([0.04, 0.04, 25.0, 400.0])


class TestProcessNoise(unittest.TestCase):
    def test_zero_dt_is_no_op(self):
        m, c, e = predict(MEAN0, COV0, 0.0, med_effect=0.0)
        np.testing.assert_allclose(m, MEAN0)
        np.testing.assert_allclose(c, COV0)
        self.assertEqual(e, 0.0)

    def test_scales_linearly_with_time(self):
        q1 = process_covariance(DAY_SECONDS)
        q7 = process_covariance(7 * DAY_SECONDS)
        np.testing.assert_allclose(q7, 7 * q1, rtol=1e-12)
        self.assertTrue(is_psd(q1))
        self.assertTrue(np.allclose(q1, np.diag(np.diag(q1))))

    def test_mean_does_not_drift_on_its_own(self):
        """Random walk: without an active dynamic state the mean is
        unchanged -- the twin must not invent a trend it has no evidence
        for."""
        m, _, _ = predict(MEAN0, COV0, 30 * DAY_SECONDS)
        np.testing.assert_allclose(m, MEAN0)

    def test_covariance_grows_and_never_shrinks(self):
        before = np.diag(COV0)
        m, c, _ = predict(MEAN0, COV0, 10 * DAY_SECONDS)
        after = np.diag(c)
        self.assertTrue(np.all(after >= before))
        self.assertTrue(is_psd(c))
        # prediction never tightens anything
        self.assertGreater(after[0], before[0])

    def test_rejects_bad_inputs(self):
        for bad_dt in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                process_covariance(bad_dt)
            with self.assertRaises(ValueError):
                predict(MEAN0, COV0, bad_dt)
        with self.assertRaises(ValueError):
            predict(np.zeros(3), COV0, 1.0)
        with self.assertRaises(ValueError):
            predict(MEAN0, np.zeros((3, 3)), 1.0)
        with self.assertRaises(ValueError):
            predict(np.full(4, np.nan), COV0, 1.0)


class TestMedicationDecay(unittest.TestCase):
    def test_matches_the_exact_analytic_solution(self):
        e0 = 1.0
        for hours in (0.0, 1.0, 3.0, TAU_MEDICATION_HOURS, 24.0):
            got = decay_medication_effect(e0, hours * 3600.0)
            want = e0 * math.exp(-hours / TAU_MEDICATION_HOURS)
            self.assertAlmostEqual(got, want, places=12)

    def test_half_life_and_fixed_point(self):
        hl = decay_medication_effect(2.0, TAU_MEDICATION_HOURS * math.log(2) * 3600)
        self.assertAlmostEqual(hl, 1.0, places=10)
        self.assertEqual(decay_medication_effect(0.0, 9999.0), 0.0)

    def test_monotone_decreasing_and_bounded(self):
        e, prev = 3.0, float("inf")
        for _ in range(50):
            e = decay_medication_effect(e, 1800.0)
            self.assertLessEqual(e, prev)
            prev = e
        self.assertGreaterEqual(e, 0.0)

    def test_rejects_negative_effect_or_dt(self):
        with self.assertRaises(ValueError):
            decay_medication_effect(-0.1, 1.0)
        with self.assertRaises(ValueError):
            decay_medication_effect(1.0, -1.0)

    def test_add_dose_accumulates_and_is_capped(self):
        self.assertEqual(add_dose(0.0, 0.5), 0.5)
        self.assertEqual(add_dose(0.5, 0.5), 1.0)
        self.assertLessEqual(add_dose(MAX_MED_EFFECT - 0.1, 5.0),
                             MAX_MED_EFFECT)
        for bad in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                add_dose(0.0, bad)
        with self.assertRaises(ValueError):
            add_dose(-1.0, 1.0)

    def test_effect_keeps_r_scale_positive(self):
        """Guardrail: alpha_R * E must never invert the R link."""
        for e in np.linspace(0.0, MAX_MED_EFFECT, 25):
            self.assertGreater(r_scale_from_effect(float(e)), 0.0)


class TestMedicationTransition(unittest.TestCase):
    def test_r_rescales_exactly_as_the_link_predicts(self):
        """R is stored as R_effective; after E decays from e0 to e1 the
        stored R must equal R_base * (1 - alpha_R*e1)."""
        r_base = 1.4
        e0 = 1.0
        r_eff0 = r_base * r_scale_from_effect(e0)
        dt = 3600.0
        m, _, e1 = predict(np.array([r_eff0, 1.0, 70.0, 80.0]), COV0, dt,
                           active_dynamic_state="medication", med_effect=e0)
        self.assertAlmostEqual(e1, decay_medication_effect(e0, dt), places=12)
        self.assertAlmostEqual(m[0], r_base * r_scale_from_effect(e1),
                               places=10)
        # everything else untouched
        np.testing.assert_allclose(m[1:], [1.0, 70.0, 80.0])

    def test_decayed_effect_moves_r_toward_base(self):
        m0, _, _ = predict(np.array([0.75, 1.0, 70.0, 80.0]), COV0, 0.0,
                           active_dynamic_state="medication", med_effect=1.0)
        m1, _, e1 = predict(np.array([0.75, 1.0, 70.0, 80.0]), COV0,
                            6 * 3600.0, active_dynamic_state="medication",
                            med_effect=1.0)
        self.assertGreater(m1[0], m0[0])       # vasodilation wearing off
        self.assertLess(e1, 1.0)

    def test_medication_ignored_when_disarmed(self):
        """The schema guarantees med_effect == 0 for a disarmed state; if a
        caller passes one anyway it must NOT silently apply dynamics."""
        m, _, e = predict(MEAN0, COV0, 6 * 3600.0, active_dynamic_state=None,
                          med_effect=2.0)
        np.testing.assert_allclose(m, MEAN0)
        self.assertEqual(e, 0.0)

    def test_stub_states_run_baseline_dynamics_only(self):
        for stub in STUB_DYNAMIC_STATES:
            self.assertIn(stub, DYNAMIC_STATES)
            m, c, e = predict(MEAN0, COV0, 86_400.0,
                              active_dynamic_state=stub, med_effect=0.0)
            np.testing.assert_allclose(m, MEAN0)
            self.assertTrue(is_psd(c))
            self.assertEqual(e, 0.0)

    def test_unknown_state_name_raises(self):
        """A typo must not be read as 'no dynamics'."""
        for bad in ("medication ", "MEDICATION", "vascular_tones", "drug"):
            with self.assertRaises(ValueError) as ctx:
                predict(MEAN0, COV0, 1.0, active_dynamic_state=bad)
            self.assertIn("unknown dynamic state", str(ctx.exception))

    def test_single_active_state_is_enforced_upstream(self):
        """Gate 3d depends on this: the guardrail lives in the schema, so
        two dynamic states can never be constructed to begin with."""
        s = State(patient_id="p", theta_mean=MEAN0, theta_cov=COV0,
                  last_updated=1.0).set_dynamic_state("medication")
        s.med_effect = 0.9
        with self.assertRaises(ValueError) as ctx:
            s.set_dynamic_state("vascular_tone")
        self.assertIn("only ONE dynamic state", str(ctx.exception))
        # ... and a stub cannot be armed out of nowhere either
        idle = State(patient_id="p", theta_mean=MEAN0, theta_cov=COV0,
                     last_updated=1.0)
        with self.assertRaises(ValueError) as ctx:
            idle.set_dynamic_state("disease_progression")
        self.assertIn("stub", str(ctx.exception))
        self.assertIsNone(idle.active_dynamic_state)
        # the constructor refuses an effect with no armed state
        with self.assertRaises(ValueError):
            State(patient_id="p", theta_mean=MEAN0, theta_cov=COV0,
                  last_updated=1.0, med_effect=1.0)

    def test_predict_never_mutates_its_inputs(self):
        mean, cov = MEAN0.copy(), COV0.copy()
        predict(mean, cov, DAY_SECONDS, active_dynamic_state="medication",
                med_effect=1.0)
        np.testing.assert_allclose(mean, MEAN0)
        np.testing.assert_allclose(cov, COV0)

    def test_prediction_keeps_mean_inside_the_box(self):
        rng = np.random.RandomState(0)
        for _ in range(20):
            m = THETA_BOUNDS[:, 0] + rng.rand(4) * (THETA_BOUNDS[:, 1] -
                                                    THETA_BOUNDS[:, 0])
            out, _, _ = predict(m, COV0, 45 * DAY_SECONDS)
            self.assertTrue(np.all(out >= THETA_BOUNDS[:, 0]))
            self.assertTrue(np.all(out <= THETA_BOUNDS[:, 1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
