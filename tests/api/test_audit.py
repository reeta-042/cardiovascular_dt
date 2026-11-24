"""Append-only audit log and its PatientStore integration."""

import json
import tempfile
import unittest
from pathlib import Path

from app.audit import AuditLog
from app.store import PatientStore


class TestAuditLog(unittest.TestCase):

    def test_disabled_is_a_noop(self):
        log = AuditLog(None)
        self.assertIsNone(log.append("p1", "ehr_record", {"x": 1}))
        self.assertEqual(log.entries("p1"), [])
        self.assertTrue(log.verify("p1"))

    def test_append_read_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = AuditLog(tmp)
            first = log.append("p1", "ehr_record", {"record_id": "r1"},
                               timestamp=1.0)
            second = log.append("p1", "ehr_prior", {"record_id": "r1"},
                                timestamp=2.0)
            self.assertEqual(first["seq"], 0)
            self.assertEqual(second["prev_hash"], first["hash"])
            self.assertEqual([r["kind"] for r in log.entries("p1")],
                             ["ehr_record", "ehr_prior"])
            self.assertTrue(log.verify("p1"))

    def test_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = AuditLog(tmp)
            log.append("p1", "ehr_record", {"record_id": "r1"}, timestamp=1.0)
            log.append("p1", "ehr_prior", {"record_id": "r1"}, timestamp=2.0)
            path = Path(tmp) / "p1.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            record = json.loads(lines[0])
            record["payload"]["record_id"] = "edited"
            lines[0] = json.dumps(record, sort_keys=True, separators=(",", ":"))
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.assertFalse(log.verify("p1"))

    def test_reopening_continues_the_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = AuditLog(tmp).append("p1", "ehr_record", {"n": 1},
                                         timestamp=1.0)
            reopened = AuditLog(tmp)
            second = reopened.append("p1", "ehr_prior", {"n": 2},
                                     timestamp=2.0)
            self.assertEqual(second["prev_hash"], first["hash"])
            self.assertTrue(reopened.verify("p1"))

    def test_patient_ids_cannot_escape_the_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = AuditLog(tmp)
            log.append("../evil", "ehr_record", {"n": 1}, timestamp=1.0)
            files = list(Path(tmp).glob("*.jsonl"))
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0].parent, Path(tmp))
            self.assertFalse((Path(tmp).parent / "evil.jsonl").exists())

    def test_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = AuditLog(tmp)
            with self.assertRaises(ValueError):
                log.append("", "ehr_record", {})
            with self.assertRaises(ValueError):
                log.append("p1", "", {})
            with self.assertRaises(ValueError):
                log.append("p1", "ehr_record", [])
            with self.assertRaises(ValueError):
                log.append("p1", "ehr_record", {}, timestamp=float("nan"))


class TestPatientStoreAudit(unittest.TestCase):

    def test_store_operations_are_audited(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit = AuditLog(tmp)
            store = PatientStore(audit=audit)
            store.put_record({"patient_id": "p1", "record_id": "r1"})
            store.put_prior("p1", "r1", {"mean": [1, 2, 3, 4]})
            store.put_observation("p1", {"theta_mean": [1, 2, 3, 4]})
            store.put_fusion("p1", {"mean": [1, 2, 3, 4]})
            store.put_report("p1", {"summary": "ok"})
            kinds = [entry["kind"] for entry in audit.entries("p1")]
            self.assertEqual(kinds, ["ehr_record", "ehr_prior",
                                     "sensor_observation", "fusion_result",
                                     "analysis_report"])
            self.assertTrue(audit.verify("p1"))
            self.assertEqual(store.snapshot()["audit"], "enabled")

    def test_disabled_store_writes_nothing(self):
        store = PatientStore()
        store.put_record({"patient_id": "p1", "record_id": "r1"})
        self.assertFalse(store.audit.enabled)
        self.assertEqual(store.snapshot()["audit"], "disabled")


if __name__ == "__main__":
    unittest.main()
