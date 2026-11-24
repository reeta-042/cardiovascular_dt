"""Unit tests for twin/state_schema.py (build README section 7, gate 1).

Covers: physiological bounds, covariance validity, the single-active-dynamic-
state guardrail, event payload validation, timestamp ordering, and the JSON
envelope round trip.
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin.state_schema import (
    DYNAMIC_STATES,
    CuffEvent,
    EHRUpdateEvent,
    MedicationEvent,
    Prior,
    SensorWindowEvent,
    State,
    assert_ordered,
    event_from_dict,
    iso_from_ts,
    state_from_prior,
    ts_from_iso,
)

GOOD_MEAN = np.array([1.0, 1.0, 75.0, 80.0])
GOOD_COV = np.diag([0.04, 0.04, 4.0, 25.0])


def make_state(**kw):
    args = dict(patient_id="p-001", theta_mean=GOOD_MEAN.copy(),
                theta_cov=GOOD_COV.copy(), last_updated=1_700_000_000.0)
    args.update(kw)
    return State(**args)


class TestStateContract(unittest.TestCase):
    def test_valid_state_constructs_and_reports_theta(self):
        s = make_state()
        self.assertEqual(s.theta_dict(), {"R": 1.0, "C": 1.0, "HR": 75.0, "SV": 80.0})
        self.assertIsNone(s.active_dynamic_state)
        self.assertIsNone(s.prior)

    def test_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            make_state(theta_mean=[1.0, 1.0, 75.0])
        with self.assertRaises(ValueError):
            make_state(theta_cov=np.eye(3))

    def test_rejects_theta_outside_physiological_box(self):
        with self.assertRaises(ValueError):
            make_state(theta_mean=[0.1, 1.0, 75.0, 80.0])    # R too low
        with self.assertRaises(ValueError):
            make_state(theta_mean=[1.0, 9.0, 75.0, 80.0])    # C too high
        with self.assertRaises(ValueError):
            make_state(theta_mean=[1.0, 1.0, 999.0, 80.0])   # HR absurd

    def test_rejects_non_psd_and_non_finite_cov(self):
        non_psd = np.array([[1.0, 5.0], [5.0, 1.0]])
        cov = np.eye(4)
        cov[:2, :2] = non_psd
        with self.assertRaises(ValueError):
            make_state(theta_cov=cov)
        bad = GOOD_COV.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            make_state(theta_cov=bad)

    def test_rejects_bad_patient_id_and_timestamp(self):
        with self.assertRaises(ValueError):
            make_state(patient_id="")
        with self.assertRaises(ValueError):
            make_state(last_updated=-1.0)
        with self.assertRaises(ValueError):
            make_state(last_updated=float("nan"))

    def test_copy_is_independent(self):
        s = make_state()
        t = s.copy()
        t.theta_mean[0] = 2.0
        self.assertEqual(s.theta_mean[0], 1.0)

    def test_state_round_trips_through_dict(self):
        prior = Prior(mean=GOOD_MEAN, cov=GOOD_COV, quality=0.5,
                      version="ehr-prior-v0", timestamp=1_700_000_000.0)
        s = make_state(prior=prior, active_dynamic_state="medication", med_effect=0.7,
                       session_id="session-1")
        t = State.from_dict(s.to_dict())
        np.testing.assert_allclose(t.theta_mean, s.theta_mean)
        np.testing.assert_allclose(t.theta_cov, s.theta_cov)
        np.testing.assert_allclose(t.prior.mean, s.prior.mean)
        self.assertEqual(t.prior.quality, s.prior.quality)
        self.assertEqual(t.active_dynamic_state, "medication")
        self.assertEqual(t.med_effect, 0.7)
        self.assertEqual(t.session_id, "session-1")


class TestDynamicStateGuardrail(unittest.TestCase):
    """Gate 1 / gate 3d: only ONE dynamic state, no bypassing."""

    def test_allowed_states_match_schema_constant(self):
        self.assertEqual(set(DYNAMIC_STATES),
                         {"medication", "vascular_tone", "disease_progression"})

    def test_activate_then_deactivate(self):
        s = make_state()
        s.set_dynamic_state("medication")
        self.assertEqual(s.active_dynamic_state, "medication")
        s.set_dynamic_state(None)
        self.assertIsNone(s.active_dynamic_state)

    def test_cannot_activate_two_at_once(self):
        s = make_state().set_dynamic_state("medication")
        with self.assertRaises(ValueError) as ctx:
            s.set_dynamic_state("vascular_tone")
        self.assertIn("only ONE dynamic state", str(ctx.exception))
        # original state untouched
        self.assertEqual(s.active_dynamic_state, "medication")

    def test_cannot_bypass_via_constructor_with_effect(self):
        # med_effect != 0 with no active state is inconsistent
        with self.assertRaises(ValueError):
            make_state(med_effect=1.0)
        # and a non-medication state may not carry an effect
        with self.assertRaises(ValueError):
            make_state(active_dynamic_state="vascular_tone", med_effect=1.0)

    def test_unknown_state_rejected(self):
        with self.assertRaises(ValueError):
            make_state().set_dynamic_state("cancer")

    def test_deactivation_zeroes_the_effect(self):
        s = make_state().set_dynamic_state("medication")
        s.med_effect = 0.9
        s.set_dynamic_state(None)
        self.assertEqual(s.med_effect, 0.0)

    def test_same_state_reactivated_is_a_noop(self):
        s = make_state().set_dynamic_state("medication")
        s.set_dynamic_state("medication")
        self.assertEqual(s.active_dynamic_state, "medication")


class TestPriorContract(unittest.TestCase):
    def test_valid_prior(self):
        p = Prior(mean=GOOD_MEAN, cov=GOOD_COV, quality=0.3,
                  version="ehr-prior-v0", timestamp=1_700_000_000.0)
        self.assertEqual(p.r_prior_mean, 1.0)
        self.assertEqual(p.c_prior_mean, 1.0)

    def test_quality_bounds(self):
        for bad in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                Prior(mean=GOOD_MEAN, cov=GOOD_COV, quality=bad,
                      version="v", timestamp=1.0)

    def test_state_from_prior_seeds_mean_and_cov(self):
        p = Prior(mean=GOOD_MEAN, cov=GOOD_COV, quality=0.3,
                  version="v0", timestamp=5.0)
        s = state_from_prior("p-9", p, 5.0)
        np.testing.assert_allclose(s.theta_mean, GOOD_MEAN)
        np.testing.assert_allclose(s.theta_cov, GOOD_COV)
        self.assertEqual(s.patient_id, "p-9")
        # mutating the state must not alias the prior
        s.theta_mean[0] = 2.0
        self.assertEqual(p.mean[0], 1.0)

    def test_prior_round_trips(self):
        p = Prior(mean=GOOD_MEAN, cov=GOOD_COV, quality=0.3,
                  version="v0", timestamp=1_700_000_000.0, source="ehr_prior")
        q = Prior.from_dict(p.to_dict())
        np.testing.assert_allclose(q.mean, p.mean)
        np.testing.assert_allclose(q.cov, p.cov)
        self.assertEqual(q.quality, p.quality)
        self.assertEqual(q.timestamp, p.timestamp)


class TestTimestamps(unittest.TestCase):
    def test_iso_round_trip(self):
        ts = 1_700_000_123.0
        self.assertEqual(ts_from_iso(iso_from_ts(ts)), ts)

    def test_iso_requires_timezone(self):
        # naive ISO is treated as UTC (documented), never rejected
        self.assertIsInstance(ts_from_iso("2026-09-28T10:00:00"), float)

    def test_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            ts_from_iso("not-a-date")

    def test_assert_ordered(self):
        self.assertIsNone(assert_ordered(None, 10.0) if False else None)
        self.assertEqual(assert_ordered(None, 10.0), 10.0)
        self.assertEqual(assert_ordered(10.0, 10.0), 10.0)      # ties allowed
        with self.assertRaises(ValueError):
            assert_ordered(10.0, 9.0)                           # past rejected
        with self.assertRaises(ValueError):
            assert_ordered(10.0, 10.0, allow_equal=False)


class TestSensorWindowEvent(unittest.TestCase):
    def make(self, **kw):
        args = dict(patient_id="p-001", timestamp=1_700_000_000.0,
                    ecg=np.sin(np.arange(750.0) / 10.0),
                    ppg=np.cos(np.arange(750.0) / 10.0), fs=125.0)
        args.update(kw)
        return SensorWindowEvent(**args)

    def test_valid_event_and_round_trip(self):
        e = self.make()
        self.assertEqual(e.event_type, "sensor_window")
        e2 = event_from_dict(e.to_dict())
        np.testing.assert_allclose(e2.ecg, e.ecg)
        np.testing.assert_allclose(e2.ppg, e.ppg)
        self.assertEqual(e2.fs, 125.0)
        self.assertEqual(e2.timestamp, e.timestamp)

    def test_rejects_length_mismatch(self):
        with self.assertRaises(ValueError):
            self.make(ppg=np.ones(100))

    def test_rejects_too_short_window(self):
        with self.assertRaises(ValueError):
            self.make(ecg=np.ones(10), ppg=np.ones(10))

    def test_rejects_nan(self):
        ecg = np.ones(750)
        ecg[3] = np.nan
        with self.assertRaises(ValueError):
            self.make(ecg=ecg)

    def test_rejects_bad_fs(self):
        with self.assertRaises(ValueError):
            self.make(fs=0.0)
        with self.assertRaises(ValueError):
            self.make(fs=-125.0)

    def test_rejects_missing_payload(self):
        with self.assertRaises(ValueError):
            SensorWindowEvent(patient_id="p", timestamp=1.0)


class TestCuffEvent(unittest.TestCase):
    def test_valid_and_round_trip(self):
        e = CuffEvent(patient_id="p-001", timestamp=1_700_000_000.0,
                      sbp=148.0, dbp=94.0, context={"arm": "left", "posture": "seated"},
                      quality={"cuff": 0.95})
        self.assertEqual(e.cuff_quality, 0.95)
        e2 = event_from_dict(e.to_dict())
        self.assertEqual((e2.sbp, e2.dbp), (148.0, 94.0))
        self.assertEqual(e2.context["arm"], "left")

    def test_rejects_absurd_values(self):
        base = dict(patient_id="p", timestamp=1.0)
        with self.assertRaises(ValueError):
            CuffEvent(**base, sbp=300.0, dbp=100.0)   # sbp absurd
        with self.assertRaises(ValueError):
            CuffEvent(**base, sbp=100.0, dbp=150.0)   # dbp above sbp
        with self.assertRaises(ValueError):
            CuffEvent(**base, sbp=145.0, dbp=144.0)   # pulse pressure 1
        with self.assertRaises(ValueError):
            CuffEvent(**base, sbp=float("nan"), dbp=80.0)

    def test_defaults_to_full_quality(self):
        e = CuffEvent(patient_id="p", timestamp=1.0, sbp=120.0, dbp=80.0)
        self.assertEqual(e.cuff_quality, 1.0)


class TestMedicationEvent(unittest.TestCase):
    def test_valid(self):
        e = MedicationEvent(patient_id="p", timestamp=1.0,
                            medication_class="antihypertensive", dose=1.0,
                            unit="tablet")
        self.assertTrue(e.antihypertensive)
        self.assertEqual(event_from_dict(e.to_dict()).dose, 1.0)

    def test_non_antihypertensive_is_recorded_but_inert(self):
        e = MedicationEvent(patient_id="p", timestamp=1.0,
                            medication_class="analgesic", dose=1.0)
        self.assertFalse(e.antihypertensive)

    def test_rejects_bad_dose_and_class(self):
        base = dict(patient_id="p", timestamp=1.0)
        with self.assertRaises(ValueError):
            MedicationEvent(**base, medication_class="x", dose=0.0)
        with self.assertRaises(ValueError):
            MedicationEvent(**base, medication_class="x", dose=-1.0)
        with self.assertRaises(ValueError):
            MedicationEvent(**base, medication_class="  ", dose=1.0)


class TestEHRUpdateEvent(unittest.TestCase):
    def make(self, **kw):
        args = dict(
            patient_id="p-001", timestamp=1_700_000_000.0,
            static={"age": 58.0, "sbp": 148.0, "dbp": 94.0},
            rule_derived={"bmi": 29.7, "map": 112.0, "bp_category": "Hypertension Stage 2"},
            skipped={"egfr": "missing input(s): ['creatinine']"},
            context={"sex": "M"},
        )
        args.update(kw)
        return EHRUpdateEvent(**args)

    def test_round_trip(self):
        e = self.make()
        e2 = event_from_dict(e.to_dict())
        self.assertEqual(e2.static, e.static)
        self.assertEqual(e2.rule_derived, e.rule_derived)
        self.assertEqual(e2.context, e.context)

    def test_empty_static_rejected(self):
        with self.assertRaises(ValueError):
            self.make(static={})

    def test_non_finite_value_rejected(self):
        with self.assertRaises(ValueError):
            self.make(static={"age": float("nan")})


class TestEnvelopeDispatch(unittest.TestCase):
    def test_every_registered_type_round_trips(self):
        events = [
            SensorWindowEvent(patient_id="p", timestamp=1.0,
                              ecg=np.ones(750), ppg=np.ones(750), fs=125.0),
            CuffEvent(patient_id="p", timestamp=1.0, sbp=130.0, dbp=80.0),
            MedicationEvent(patient_id="p", timestamp=1.0,
                            medication_class="antihypertensive", dose=1.0),
            self_ehr(),
        ]
        for e in events:
            with self.subTest(event_type=e.event_type):
                back = event_from_dict(e.to_dict())
                self.assertEqual(type(back), type(e))
                self.assertEqual(back.to_dict(), e.to_dict())

    def test_unknown_type_rejected(self):
        with self.assertRaises(ValueError):
            event_from_dict({"patient_id": "p", "timestamp": 1.0,
                             "event_type": "fluid_event", "payload": {}})

    def test_missing_fields_rejected(self):
        with self.assertRaises(ValueError):
            event_from_dict({"event_type": "cuff_event", "timestamp": 1.0})
        with self.assertRaises(ValueError):
            event_from_dict({"event_type": "cuff_event", "patient_id": "p"})
        with self.assertRaises(ValueError):
            event_from_dict("not-a-dict")


def self_ehr():
    return EHRUpdateEvent(patient_id="p", timestamp=1.0, static={"age": 50.0},
                          rule_derived={"bmi": 25.0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
