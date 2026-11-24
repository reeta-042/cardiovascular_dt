"""Stage 9: twin/engine.py -- event dispatch, the cuff rule, determinism.

What this file is really asserting:
  * Layer 1 seeds the state and is applied exactly once per Layer-1 event;
  * a CuffEvent reaches the filter ONLY through Layer 1 -- update_cuff is
    never called, and is not even referenced by engine.py;
  * the log is replayable: the same events give a bit-identical State;
  * ordering, patient identity and unknown event types are rejected before
    they can touch the state or the audit store.
"""

import ast
import os
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin import engine as engine_mod
from twin import prior_model, sensor_observation, state_filter, state_transition
from twin.engine import OutOfOrderError, TwinEngine
from twin.event_store import InMemoryEventStore
from twin.sensor_observation import ObservationError
from twin.state_schema import (
    CuffEvent,
    EHRUpdateEvent,
    Event,
    MedicationEvent,
    SensorWindowEvent,
)

TEST_NPZ = os.path.join(ROOT, "cardiotwin_population_data", "test.npz")
T0 = 1_700_000_000.0

STATIC = {"age": 58, "sbp": 148.0, "dbp": 94.0, "heart_rate": 76.0,
          "height_cm": 165.0, "weight_kg": 78.0}
RULE = {"bp_category": "Hypertension Stage 2", "map": 112.0,
        "pulse_pressure": 54.0, "ascvd_10yr_risk_pct": 18.0,
        "egfr": 68.0}
CONTEXT = {"sex": "female", "ocr_confidence": 0.92}
PATIENT = "p1"


def _load_window():
    data = np.load(TEST_NPZ, mmap_mode="r")
    return (np.asarray(data["ecg"][0], dtype=np.float64),
            np.asarray(data["ppg"][0], dtype=np.float64),
            float(data["fs"]))


def _ehr(ts, static=None, rule=None):
    return EHRUpdateEvent(patient_id=PATIENT, timestamp=ts, source="test",
                          static=dict(STATIC if static is None else static),
                          rule_derived=dict(RULE if rule is None else rule),
                          context=dict(CONTEXT))


def _cuff(ts, sbp=162.0, dbp=99.0):
    return CuffEvent(patient_id=PATIENT, timestamp=ts, source="test",
                     sbp=sbp, dbp=dbp, context={"arm": "left"})


def _med(ts, medication_class="antihypertensive", dose=1.0):
    return MedicationEvent(patient_id=PATIENT, timestamp=ts, source="test",
                           medication_class=medication_class, dose=dose)


def _sensor(ts, ecg, ppg, fs):
    return SensorWindowEvent(patient_id=PATIENT, timestamp=ts, source="test",
                             ecg=ecg, ppg=ppg, fs=fs)


def _sequence():
    """A full mixed log: Layer 1 -> dose -> sensor -> Layer 1."""
    ecg, ppg, fs = _load_window()
    return [
        _ehr(T0),
        _cuff(T0 + 300.0),
        _med(T0 + 600.0),
        _sensor(T0 + 900.0, ecg, ppg, fs),
        _ehr(T0 + 1200.0, static={"age": 58, "sbp": 132.0, "dbp": 86.0},
             rule=dict(RULE, bp_category="Hypertension Stage 1")),
    ]


class TestSeeding(unittest.TestCase):
    def test_first_event_must_be_layer1(self):
        ecg, ppg, fs = _load_window()
        for event in (_sensor(T0, ecg, ppg, fs), _med(T0)):
            eng = TwinEngine(PATIENT)
            with self.assertRaises(ValueError):
                eng.apply(event)
            self.assertIsNone(eng.state)
            self.assertEqual(sum(eng.stats[k] for k in
                                 ("sensor_window", "cuff_event",
                                  "medication_event", "ehr_update")), 0)

    def test_seeds_from_the_first_ehr_update(self):
        eng = TwinEngine(PATIENT)
        state = eng.apply(_ehr(T0))
        self.assertEqual(state.last_updated, T0)
        self.assertIsNotNone(state.prior)
        np.testing.assert_allclose(state.theta_mean, state.prior.mean)
        self.assertEqual(eng.stats["ehr_update"], 1)

    def test_seeds_from_a_cuff_when_that_is_the_first_record(self):
        eng = TwinEngine(PATIENT)
        state = eng.apply(_cuff(T0))
        self.assertIsNotNone(state.prior)
        # the cuff became the record's BP before the prior was computed
        self.assertEqual(eng.static["sbp"], 162.0)

    def test_onboarding_record_is_used_when_supplied(self):
        eng = TwinEngine(PATIENT, static=dict(STATIC),
                         rule_derived=dict(RULE), context=dict(CONTEXT))
        prior = prior_model.compute_prior(eng.static, eng.rule_derived,
                                          eng.context, timestamp=T0,
                                          as_of=T0)
        state = eng.apply(_ehr(T0))
        np.testing.assert_allclose(state.prior.mean, prior.mean)


class TestLayer1Routing(unittest.TestCase):
    def test_prior_is_applied_exactly_once_per_layer1_event(self):
        eng = TwinEngine(PATIENT)
        with mock.patch.object(state_filter, "update_prior",
                               wraps=state_filter.update_prior) as spy, \
             mock.patch.object(prior_model, "compute_prior",
                               wraps=prior_model.compute_prior) as build:
            eng.apply(_ehr(T0))            # seeds: prior becomes the state
            self.assertEqual(spy.call_count, 0)
            self.assertEqual(build.call_count, 1)

            eng.apply(_ehr(T0 + 60.0))     # a second Layer-1 event
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(build.call_count, 2)

            eng.apply(_cuff(T0 + 120.0))   # cuff is Layer 1 too
            self.assertEqual(spy.call_count, 2)
            self.assertEqual(build.call_count, 3)

            eng.apply(_med(T0 + 180.0))    # dynamics: no prior involved
            self.assertEqual(spy.call_count, 2)
            self.assertEqual(build.call_count, 3)

    def test_cuff_is_never_an_observation(self):
        """The double-counting guard: a cuff reading enters once, as a
        prior, and never as a filter observation."""
        eng = TwinEngine(PATIENT)
        before = eng.apply(_ehr(T0))

        def explode(*args, **kwargs):
            raise AssertionError("engine called state_filter.update_cuff")

        with mock.patch.object(state_filter, "update_cuff", side_effect=explode):
            after = eng.apply(_cuff(T0 + 60.0))

        self.assertEqual(eng.stats["cuff_event"], 1)
        # the reading DID change the belief (through Layer 1)
        self.assertFalse(np.allclose(before.theta_mean, after.theta_mean))
        self.assertEqual(eng.static["sbp"], 162.0)

    def test_engine_source_never_references_update_cuff(self):
        """AST-level check: no name in engine.py resolves to update_cuff.
        A comment or docstring mentioning the rule is fine -- code that
        could call it is not (AST names ignore both)."""
        with open(engine_mod.__file__, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        reachable = [node.attr for node in ast.walk(tree)
                     if isinstance(node, ast.Attribute)]
        reachable += [node.id for node in ast.walk(tree)
                      if isinstance(node, ast.Name)]
        self.assertNotIn("update_cuff", reachable,
                         "twin/engine.py must not be able to reach the "
                         "cuff-as-observation path at all")

    def test_a_new_ehr_record_widens_or_shifts_the_prior(self):
        eng = TwinEngine(PATIENT)
        first = eng.apply(_ehr(T0))
        second = eng.apply(_ehr(T0 + 3600.0,
                                static={"age": 58, "sbp": 176.0,
                                        "dbp": 106.0},
                                rule=dict(RULE,
                                          bp_category="Hypertensive Crisis")))
        self.assertGreater(second.prior.mean[0], first.prior.mean[0])
        self.assertLess(second.prior.mean[1], first.prior.mean[1])


class TestSensorAndDynamics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ecg, cls.ppg, cls.fs = _load_window()

    def test_sensor_window_updates_the_state(self):
        eng = TwinEngine(PATIENT)
        seeded = eng.apply(_ehr(T0))
        state = eng.apply(_sensor(T0 + 300.0, self.ecg, self.ppg, self.fs))
        self.assertEqual(state.last_updated, T0 + 300.0)
        self.assertFalse(np.allclose(state.theta_mean, seeded.theta_mean))
        self.assertEqual(eng.stats["sensor_window"], 1)

    def test_window_quality_is_recorded_on_the_event(self):
        event = _sensor(T0 + 300.0, self.ecg, self.ppg, self.fs)
        eng = TwinEngine(PATIENT)
        eng.apply(_ehr(T0))
        eng.apply(event)
        self.assertIn("ptt_strength", event.quality)
        self.assertTrue(0.0 <= event.quality["ptt_strength"] <= 1.0)
        self.assertIsNotNone(eng.last_window_quality)

    def test_unusable_window_is_skipped_not_approximated(self):
        eng = TwinEngine(PATIENT)
        eng.apply(_ehr(T0))
        with mock.patch.object(sensor_observation, "observe",
                               side_effect=ObservationError("window unusable")):
            state = eng.apply(_sensor(T0 + 300.0, self.ecg, self.ppg,
                                      self.fs))
        self.assertEqual(eng.stats["observation_skipped"], 1)
        self.assertEqual(eng.last_observation_error, "window unusable")
        self.assertEqual(state.last_updated, T0 + 300.0)   # still predicted

    def test_antihypertensive_arms_the_medication_state(self):
        eng = TwinEngine(PATIENT)
        seeded = eng.apply(_ehr(T0))
        state = eng.apply(_med(T0 + 60.0))
        self.assertEqual(state.active_dynamic_state, "medication")
        self.assertEqual(state.med_effect,
                         state_transition.add_dose(0.0, 1.0))
        # a dose changes the effect variable, not R itself (the rescale
        # happens on the next predict step)
        self.assertEqual(state.theta_mean[0], seeded.theta_mean[0])

    def test_other_drugs_are_recorded_but_inert(self):
        eng = TwinEngine(PATIENT)
        eng.apply(_ehr(T0))
        state = eng.apply(_med(T0 + 60.0, medication_class="statin"))
        self.assertIsNone(state.active_dynamic_state)
        self.assertEqual(state.med_effect, 0.0)
        self.assertEqual(eng.stats["medication_event"], 1)


class TestOrderingAndIdentity(unittest.TestCase):
    def test_out_of_order_event_is_rejected(self):
        store = InMemoryEventStore()
        eng = TwinEngine(PATIENT, store=store)
        eng.apply(_ehr(T0))
        eng.apply(_ehr(T0 + 600.0))
        self.assertEqual(store.count(PATIENT), 2)

        with self.assertRaises(OutOfOrderError):
            eng.apply(_ehr(T0 + 100.0))
        self.assertEqual(store.count(PATIENT), 2)   # nothing was appended

    def test_out_of_order_is_a_value_error(self):
        eng = TwinEngine(PATIENT)
        eng.apply(_ehr(T0))
        with self.assertRaises(ValueError):
            eng.apply(_cuff(T0 - 1.0))

    def test_event_for_another_patient_is_rejected(self):
        eng = TwinEngine(PATIENT)
        with self.assertRaises(ValueError):
            eng.apply(EHRUpdateEvent(patient_id="someone-else",
                                     timestamp=T0, source="test",
                                     static=dict(STATIC),
                                     rule_derived=dict(RULE)))

    def test_unknown_event_type_is_rejected(self):
        eng = TwinEngine(PATIENT)
        eng.apply(_ehr(T0))
        before = eng.state.to_dict()
        with self.assertRaises(ValueError):
            eng.apply(Event(patient_id=PATIENT, timestamp=T0 + 60.0,
                            source="test"))
        self.assertEqual(eng.state.to_dict(), before)


class TestReplay(unittest.TestCase):
    def test_replay_is_deterministic(self):
        first = TwinEngine(PATIENT).replay(_sequence())
        second = TwinEngine(PATIENT).replay(_sequence())
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_replay_matches_step_by_step_application(self):
        events = _sequence()
        stepwise = TwinEngine(PATIENT)
        for event in events:
            stepwise.apply(event)
        bulk_engine = TwinEngine(PATIENT)
        bulk = bulk_engine.replay(events)
        self.assertEqual(stepwise.state.to_dict(), bulk.to_dict())
        self.assertEqual(stepwise.stats, bulk_engine.stats)

    def test_replay_advances_through_every_event_type(self):
        eng = TwinEngine(PATIENT)
        state = eng.replay(_sequence())
        self.assertEqual(state.last_updated, T0 + 1200.0)
        self.assertEqual(eng.stats["ehr_update"], 2)
        self.assertEqual(eng.stats["cuff_event"], 1)
        self.assertEqual(eng.stats["medication_event"], 1)
        self.assertEqual(eng.stats["sensor_window"], 1)
        self.assertEqual(state.active_dynamic_state, "medication")

    def test_empty_replay_is_an_error(self):
        with self.assertRaises(ValueError):
            TwinEngine(PATIENT).replay([])


if __name__ == "__main__":
    unittest.main()
