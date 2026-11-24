"""Unit tests for twin/event_store.py (build README section 7, gate 1).

Ordering, rejection of out-of-order events, query API, JSONL persistence and
reload-equality, and deterministic replay ordering.
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from twin.event_store import InMemoryEventStore, JsonlEventStore, replay_sequence
from twin.state_schema import CuffEvent, EHRUpdateEvent, event_from_dict

T0 = 1_700_000_000.0


def cuff(ts, sbp=130.0, dbp=80.0, patient="p-1"):
    return CuffEvent(patient_id=patient, timestamp=ts, sbp=sbp, dbp=dbp)


def ehr(ts, patient="p-1"):
    return EHRUpdateEvent(patient_id=patient, timestamp=ts,
                          static={"age": 50.0, "sbp": 130.0, "dbp": 80.0},
                          rule_derived={"bmi": 25.0})


def sensorish(ts, patient="p-1"):
    """A non-cuff, non-EHR event type for 'latest of type' checks."""
    from twin.state_schema import MedicationEvent
    return MedicationEvent(patient_id=patient, timestamp=ts,
                           medication_class="antihypertensive", dose=1.0)


class StoreContractMixin:
    """Shared behaviour both backends must satisfy."""

    def make_store(self):
        raise NotImplementedError

    def setUp(self):
        self.store = self.make_store()

    def test_append_returns_sequence_and_keeps_order(self):
        for i in range(5):
            seq = self.store.append(cuff(T0 + i))
            self.assertEqual(seq, i)
        stamps = [e.timestamp for e in self.store.all("p-1")]
        self.assertEqual(stamps, [T0 + i for i in range(5)])

    def test_out_of_order_append_rejected(self):
        self.store.append(cuff(T0 + 10))
        with self.assertRaises(ValueError) as ctx:
            self.store.append(cuff(T0 + 9))
        self.assertIn("out-of-order", str(ctx.exception))
        self.assertEqual(self.store.count("p-1"), 1)

    def test_equal_timestamps_allowed(self):
        self.store.append(cuff(T0))
        self.store.append(ehr(T0))
        self.assertEqual(self.store.count("p-1"), 2)

    def test_patients_are_isolated(self):
        self.store.append(cuff(T0, patient="p-1"))
        self.store.append(cuff(T0 + 100, patient="p-2"))
        self.assertEqual(self.store.count("p-1"), 1)
        self.assertEqual(self.store.count("p-2"), 1)
        self.assertEqual(self.store.patients(), ["p-1", "p-2"])
        self.assertEqual(self.store.last_timestamp("p-2"), T0 + 100)
        self.assertIsNone(self.store.last_timestamp("p-unknown"))

    def test_events_since(self):
        for i in range(5):
            self.store.append(cuff(T0 + i * 10))
        inclusive = self.store.events_since("p-1", T0 + 20)
        exclusive = self.store.events_since("p-1", T0 + 20, inclusive=False)
        self.assertEqual([e.timestamp for e in inclusive],
                         [T0 + 20, T0 + 30, T0 + 40])
        self.assertEqual([e.timestamp for e in exclusive], [T0 + 30, T0 + 40])
        self.assertEqual(self.store.events_since("p-1", T0 + 1000), [])
        self.assertEqual(self.store.events_since("p-none", T0), [])

    def test_latest_of_each_type(self):
        self.store.append(ehr(T0))
        self.store.append(cuff(T0 + 10))
        self.store.append(sensorish(T0 + 20))
        self.store.append(cuff(T0 + 30, sbp=140.0, dbp=90.0))
        latest_cuff = self.store.latest("p-1", "cuff_event")
        self.assertEqual(latest_cuff.sbp, 140.0)
        self.assertEqual(self.store.latest("p-1", "ehr_update").timestamp, T0)
        self.assertIsNone(self.store.latest("p-1", "sensor_window"))
        self.assertIsNone(self.store.latest("p-nope", "cuff_event"))

    def test_rejects_non_events(self):
        with self.assertRaises(ValueError):
            self.store.append({"patient_id": "p", "timestamp": T0})

    def test_clear(self):
        self.store.append(cuff(T0))
        self.store.clear("p-1")
        self.assertEqual(self.store.count("p-1"), 0)
        self.store.append(cuff(T0))
        self.store.clear()
        self.assertEqual(self.store.patients(), [])


class TestInMemoryEventStore(StoreContractMixin, unittest.TestCase):
    def make_store(self):
        return InMemoryEventStore()


class TestJsonlEventStore(StoreContractMixin, unittest.TestCase):
    def make_store(self):
        self.tmp = tempfile.mkdtemp(prefix="cardiotwin_events_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        return JsonlEventStore(self.tmp)

    def test_reload_reproduces_the_same_log(self):
        for i in range(4):
            self.store.append(cuff(T0 + i))
        self.store.append(ehr(T0 + 4))
        reopened = JsonlEventStore(self.tmp)
        self.assertEqual(reopened.count("p-1"), 5)
        self.assertEqual(
            [e.to_dict() for e in reopened.all("p-1")],
            [e.to_dict() for e in self.store.all("p-1")],
        )

    def test_files_are_one_per_patient(self):
        self.store.append(cuff(T0, patient="p-1"))
        self.store.append(cuff(T0, patient="p 2/x"))   # nasty id
        names = sorted(os.listdir(self.tmp))
        self.assertEqual(len([n for n in names if n.endswith(".jsonl")]), 2)
        for name in names:
            self.assertNotIn("/", name)

    def test_each_line_is_valid_json_envelope(self):
        self.store.append(cuff(T0))
        path = os.path.join(self.tmp, "p-1.jsonl")
        with open(path, encoding="utf-8") as fh:
            lines = [json.loads(line) for line in fh if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["event_type"], "cuff_event")
        self.assertIn("seq", lines[0])
        self.assertEqual(event_from_dict(lines[0]).sbp, 130.0)

    def test_corrupt_line_is_reported_not_silently_dropped(self):
        self.store.append(cuff(T0))
        path = os.path.join(self.tmp, "p-1.jsonl")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("{not json\n")
        with self.assertRaises(ValueError) as ctx:
            JsonlEventStore(self.tmp).all("p-1")
        self.assertIn("corrupt", str(ctx.exception))

    def test_reload_sees_appends_after_external_write(self):
        self.store.append(cuff(T0))
        # a second store object pointing at the same dir sees the record
        other = JsonlEventStore(self.tmp)
        self.assertEqual(other.count("p-1"), 1)


class TestReplaySequence(unittest.TestCase):
    def test_valid_sequence_unchanged(self):
        events = [cuff(T0), cuff(T0 + 1), ehr(T0 + 2)]
        self.assertEqual(replay_sequence(events), events)

    def test_out_of_order_sequence_rejected(self):
        events = [cuff(T0 + 5), cuff(T0 + 4)]
        with self.assertRaises(ValueError):
            replay_sequence(events)

    def test_empty_sequence(self):
        self.assertEqual(replay_sequence([]), [])

    def test_interleaved_patients_are_independent(self):
        events = [cuff(T0 + 10, patient="p-a"), cuff(T0, patient="p-b"),
                  cuff(T0 + 11, patient="p-a")]
        self.assertEqual(len(replay_sequence(events)), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
