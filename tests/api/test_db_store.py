"""Round-trip tests for the SQL-backed patient store."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.db import dispose
from app.errors import StageError
from app.store_db import DatabasePatientStore
from twin.state_schema import EHRUpdateEvent

PATIENT = "db-patient"
STATIC = {"age": 58, "sbp": 148.0, "dbp": 94.0, "heart_rate": 76.0,
          "height_cm": 165.0, "weight_kg": 78.0}
RULE = {"bp_category": "Hypertension Stage 2", "map": 112.0,
        "pulse_pressure": 54.0, "egfr": 68.0}
CONTEXT = {"sex": "female", "ocr_confidence": 0.92}


class DatabaseStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        db_path = Path(self.tmp.name) / "store.db"
        self.store = DatabasePatientStore(
            f"sqlite:///{db_path}", max_patients=2)
        self.store.create_all()

    def tearDown(self):
        self.store.dispose()
        dispose()
        self.tmp.cleanup()

    def test_records_priors_observations_and_snapshots_round_trip(self):
        record = {"patient_id": PATIENT, "record_id": "rec-1",
                  "measurement_timestamp": 1_700_000_000.0}
        self.store.put_record(record)
        self.assertEqual(self.store.get_record("rec-1"), record)

        prior = {"record_id": "rec-1", "timestamp": 1_700_000_000.0,
                 "mean": [1.0, 2.0, 3.0, 4.0]}
        self.store.put_prior(PATIENT, "rec-1", prior)
        self.assertEqual(self.store.get_prior(PATIENT), prior)
        self.assertEqual(self.store.get_prior(PATIENT, "rec-1"), prior)

        observation = {"patient_id": PATIENT, "theta_mean": [1, 2, 3, 4]}
        self.store.put_observation(PATIENT, observation)
        self.assertEqual(self.store.latest_observation(PATIENT), observation)

        self.store.put_fusion(PATIENT, {"pressures": {"sbp": 120.0}})
        self.store.put_report(PATIENT, {"summary": "stable"})
        self.assertEqual(self.store.get_fusion(PATIENT)["pressures"]["sbp"],
                         120.0)
        self.assertEqual(self.store.get_report(PATIENT)["summary"], "stable")
        self.assertEqual(self.store.snapshot()["patients"], 1)
        self.assertEqual(self.store.snapshot()["records"], 1)

    def test_twin_events_persist_replay_and_state_round_trip(self):
        event = EHRUpdateEvent(
            patient_id=PATIENT,
            timestamp=1_700_000_000.0,
            source="test",
            static=dict(STATIC),
            rule_derived=dict(RULE),
            context=dict(CONTEXT),
        )
        state = self.store.apply_twin_event(event)

        persisted = self.store.get_twin_state(PATIENT)
        self.assertEqual(persisted["patient_id"], PATIENT)
        self.assertEqual(persisted["theta_mean"], state.to_dict()["theta_mean"])

        events = self.store.get_twin_events(PATIENT)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].to_dict()["event_type"], "ehr_update")

        replayed = self.store.replay_twin_state(PATIENT)
        self.assertIsNotNone(replayed)
        self.assertEqual(replayed.to_dict()["theta_mean"],
                         state.to_dict()["theta_mean"])
        self.assertEqual(self.store.snapshot()["twin_patients"], 1)

    def test_capacity_is_enforced(self):
        self.store.put_record({"patient_id": "one", "record_id": "r1"})
        self.store.put_record({"patient_id": "two", "record_id": "r2"})
        with self.assertRaises(StageError):
            self.store.put_record({"patient_id": "three", "record_id": "r3"})
