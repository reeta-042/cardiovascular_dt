"""In-memory patient store (single process; replace with a database later)."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

from app.audit import AuditLog
from app.errors import StageError
from deployment.config import settings
from twin.engine import TwinEngine
from twin.event_store import InMemoryEventStore
from twin.state_schema import Event, State


class PatientStore:
    def __init__(self, max_patients: int = 500, audit: Optional[AuditLog] = None):
        self._lock = threading.Lock()
        self._max = max_patients
        self.audit = audit or AuditLog(None)
        self._records: Dict[str, Dict[str, Any]] = {}
        self._patients: Dict[str, Dict[str, Any]] = {}
        self._twin_engines: Dict[str, TwinEngine] = {}
        self._twin_events: Dict[str, InMemoryEventStore] = {}

    def _patient(self, patient_id: str) -> Dict[str, Any]:
        if patient_id not in self._patients:
            if len(self._patients) >= self._max:
                raise StageError("store", "capacity_exceeded",
                                 "in-memory patient store is full", 503)
            self._patients[patient_id] = {
                "records": {}, "priors": {}, "observations": [],
                "last_fusion": None, "last_report": None,
                "updated_at": time.time()}
        return self._patients[patient_id]

    def put_record(self, record: Dict[str, Any]) -> None:
        pid = record["patient_id"]
        rid = record["record_id"]
        with self._lock:
            patient = self._patient(pid)
            self.audit.append(pid, "ehr_record", {"record_id": rid,
                                                  "record": record})
            patient["records"][rid] = record
            self._records[rid] = record
            patient["updated_at"] = time.time()

    def twin_engine(self, patient_id: str) -> TwinEngine:
        """Return the patient's event-backed twin engine."""
        with self._lock:
            self._patient(patient_id)
            engine = self._twin_engines.get(patient_id)
            if engine is None:
                event_store = self._twin_events.setdefault(
                    patient_id, InMemoryEventStore())
                engine = TwinEngine(patient_id, store=event_store)
                self._twin_engines[patient_id] = engine
            return engine

    def apply_twin_event(self, event: Event) -> State:
        """Apply and retain one typed event for a patient."""
        engine = self.twin_engine(event.patient_id)
        try:
            state = engine.apply(event)
        except ValueError as exc:
            raise StageError("twin", "event_rejected", str(exc), 422) from exc
        with self._lock:
            patient = self._patient(event.patient_id)
            patient["twin_state"] = state.to_dict()
            patient["updated_at"] = time.time()
        return state

    def get_twin_state(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """Return the latest serialized state for a patient."""
        with self._lock:
            return self._patients.get(patient_id, {}).get("twin_state")

    def get_twin_events(self, patient_id: str) -> List[Event]:
        """Return the ordered event history for a patient."""
        with self._lock:
            event_store = self._twin_events.get(patient_id)
            return event_store.all(patient_id) if event_store else []

    def replay_twin_state(self, patient_id: str) -> Optional[State]:
        """Replay the patient's event history into a fresh deterministic twin."""
        events = self.get_twin_events(patient_id)
        if not events:
            return None
        engine = TwinEngine(patient_id)
        return engine.replay(events)

    def get_record(self, record_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._records.get(record_id)

    def put_prior(self, patient_id: str, record_id: str,
                  prior: Dict[str, Any]) -> None:
        with self._lock:
            patient = self._patient(patient_id)
            self.audit.append(patient_id, "ehr_prior",
                              {"record_id": record_id, "prior": prior})
            patient["priors"][record_id] = prior
            patient["updated_at"] = time.time()

    def get_prior(self, patient_id: str,
                  record_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            priors = self._patients.get(patient_id, {}).get("priors") or {}
            if record_id is not None:
                return priors.get(record_id)
            if not priors:
                return None
            return max(priors.values(), key=lambda p: p.get("timestamp", 0.0))

    def put_observation(self, patient_id: str, obs: Dict[str, Any]) -> None:
        with self._lock:
            patient = self._patient(patient_id)
            self.audit.append(patient_id, "sensor_observation",
                              {"observation": obs})
            patient["observations"].append(obs)
            obs_list = patient["observations"][-50:]
            cutoff_idx = max(0, len(obs_list) - 5)
            for idx in range(cutoff_idx):
                item = obs_list[idx]
                if isinstance(item, dict) and item.get("waveform_preview"):
                    trimmed = dict(item)
                    trimmed["has_waveform_preview"] = True
                    trimmed.pop("waveform_preview", None)
                    obs_list[idx] = trimmed
            patient["observations"] = obs_list
            patient["updated_at"] = time.time()

    def latest_observation(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            obs = self._patients.get(patient_id, {}).get("observations") or []
            return next((row for row in reversed(obs) if not row.get("historical")), None)

    def get_observation(self, patient_id: str,
                        observation_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            obs = self._patients.get(patient_id, {}).get("observations") or []
            for item in reversed(obs):
                if item.get("observation_id") == observation_id:
                    return item
            return None

    def list_observations(self, patient_id: str, limit: int = 50,
                          offset: int = 0) -> List[Dict[str, Any]]:
        with self._lock:
            obs = self._patients.get(patient_id, {}).get("observations") or []
            return list(reversed(obs))[offset:offset + limit]

    def list_records(self, patient_id: str, limit: int = 50,
                     offset: int = 0) -> List[Dict[str, Any]]:
        with self._lock:
            records = [record for record in self._records.values()
                       if str(record.get("patient_id")) == patient_id]
            records.sort(key=lambda item: item.get("measurement_timestamp")
                         or 0.0, reverse=True)
            return records[offset:offset + limit]

    def put_fusion(self, patient_id: str, fusion: Dict[str, Any]) -> None:
        with self._lock:
            patient = self._patient(patient_id)
            self.audit.append(patient_id, "fusion_result", {"fusion": fusion})
            patient["last_fusion"] = fusion
            patient["updated_at"] = time.time()

    def get_fusion(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._patients.get(patient_id, {}).get("last_fusion")

    def put_report(self, patient_id: str, report: Dict[str, Any]) -> None:
        with self._lock:
            patient = self._patient(patient_id)
            self.audit.append(patient_id, "analysis_report", {"report": report})
            patient["last_report"] = report
            patient["updated_at"] = time.time()

    def get_report(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._patients.get(patient_id, {}).get("last_report")

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "patients": sorted(self._patients),
                "records": len(self._records),
                "twin_patients": len(self._twin_engines),
                "audit": ("enabled" if self.audit.enabled else "disabled"),
            }


def build_store():
    """Use PostgreSQL when configured, otherwise the in-memory dev store."""
    audit = AuditLog(settings.audit_dir)
    if settings.database_url:
        from app.store_db import DatabasePatientStore
        return DatabasePatientStore(
            settings.database_url,
            max_patients=settings.max_store_patients,
            audit=audit,
        )
    return PatientStore(max_patients=settings.max_store_patients, audit=audit)


store = build_store()
