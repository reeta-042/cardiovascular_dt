"""In-memory patient store (single process; replace with a database later)."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

from app.errors import StageError
from deployment.config import settings


class PatientStore:
    def __init__(self, max_patients: int = 500):
        self._lock = threading.Lock()
        self._max = max_patients
        self._records: Dict[str, Dict[str, Any]] = {}
        self._patients: Dict[str, Dict[str, Any]] = {}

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
            patient["records"][rid] = record
            self._records[rid] = record
            patient["updated_at"] = time.time()

    def get_record(self, record_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._records.get(record_id)

    def put_prior(self, patient_id: str, record_id: str,
                  prior: Dict[str, Any]) -> None:
        with self._lock:
            patient = self._patient(patient_id)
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
            patient["observations"].append(obs)
            patient["observations"] = patient["observations"][-50:]
            patient["updated_at"] = time.time()

    def latest_observation(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            obs = self._patients.get(patient_id, {}).get("observations") or []
            return obs[-1] if obs else None

    def put_fusion(self, patient_id: str, fusion: Dict[str, Any]) -> None:
        with self._lock:
            patient = self._patient(patient_id)
            patient["last_fusion"] = fusion
            patient["updated_at"] = time.time()

    def get_fusion(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._patients.get(patient_id, {}).get("last_fusion")

    def put_report(self, patient_id: str, report: Dict[str, Any]) -> None:
        with self._lock:
            patient = self._patient(patient_id)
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
            }


store = PatientStore(max_patients=settings.max_store_patients)
