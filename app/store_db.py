"""SQL-backed implementation of the patient store contract."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional

from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session

from app.audit import AuditLog
from app.db import Base, configure, session_scope
from app.errors import StageError
from app.persistence_models import (
    AuditEntryRow,
    ClinicalRecordRow,
    PatientRow,
    TwinEventRow,
)
from twin.engine import TwinEngine
from twin.state_schema import Event, State, event_from_dict


class DatabasePatientStore:
    """Durable patient state, records, priors, and twin event history.

    The event twin remains deterministic: `twin_state` is persisted as a
    snapshot, and every accepted event is appended to `twin_events` for replay
    and audit.
    """

    def __init__(self, database_url: str, max_patients: int = 500,
                 audit: Optional[AuditLog] = None):
        self.database_url = database_url
        self.max_patients = max_patients
        self.audit = audit or AuditLog(None)
        self.engine = configure(database_url)

    def create_all(self) -> None:
        """Create tables for tests or bootstrap; production uses Alembic."""
        Base.metadata.create_all(self.engine)

    def dispose(self) -> None:
        self.engine.dispose()

    # -- helpers ----------------------------------------------------------
    def _patient(self, session: Session, patient_id: str,
                 create: bool = True, lock: bool = True) -> Optional[PatientRow]:
        row = session.get(PatientRow, patient_id, with_for_update=lock)
        if row is None and create:
            count = session.scalar(select(func.count()).select_from(PatientRow))
            if count is not None and count >= self.max_patients:
                raise StageError("store", "capacity_exceeded",
                                 "database patient store is full", 503)
            row = PatientRow(
                patient_id=patient_id,
                records={},
                priors={},
                observations=[],
                twin_static={},
                twin_rule_derived={},
                twin_context={},
                updated_at=time.time(),
            )
            session.add(row)
            session.flush()
        return row

    def _audit_row(self, session: Session, patient_id: str, kind: str,
                   payload: Dict[str, Any]) -> None:
        record = self.audit.append(patient_id, kind, payload)
        session.add(AuditEntryRow(
            patient_id=patient_id,
            kind=kind,
            payload=payload,
            timestamp=float((record or {}).get("timestamp", time.time())),
            previous_hash=(record or {}).get("prev_hash"),
            entry_hash=(record or {}).get("hash"),
        ))

    def _engine_for(self, patient: PatientRow, patient_id: str) -> TwinEngine:
        initial = (State.from_dict(patient.twin_state)
                   if patient.twin_state else None)
        return TwinEngine(
            patient_id,
            static=patient.twin_static or {},
            rule_derived=patient.twin_rule_derived or {},
            context=patient.twin_context or {},
            initial_state=initial,
        )

    # -- records and priors ----------------------------------------------
    def put_record(self, record: Dict[str, Any]) -> None:
        patient_id = str(record["patient_id"])
        record_id = str(record["record_id"])
        with session_scope() as session:
            patient = self._patient(session, patient_id)
            records = dict(patient.records or {})
            records[record_id] = record
            patient.records = records
            patient.updated_at = time.time()

            row = session.get(ClinicalRecordRow, record_id)
            if row is None:
                session.add(ClinicalRecordRow(
                    record_id=record_id,
                    patient_id=patient_id,
                    payload=record,
                ))
            else:
                row.patient_id = patient_id
                row.payload = record
            self._audit_row(session, patient_id, "ehr_record", {
                "record_id": record_id,
                "status": record.get("status"),
                "source": record.get("source"),
            })

    def get_record(self, record_id: str) -> Optional[Dict[str, Any]]:
        with session_scope() as session:
            row = session.get(ClinicalRecordRow, record_id)
            return copy.deepcopy(row.payload) if row is not None else None

    def put_prior(self, patient_id: str, record_id: str,
                  prior: Dict[str, Any]) -> None:
        with session_scope() as session:
            patient = self._patient(session, patient_id)
            priors = dict(patient.priors or {})
            priors[record_id] = prior
            patient.priors = priors
            patient.updated_at = time.time()
            self._audit_row(session, patient_id, "ehr_prior", {
                "record_id": record_id,
                "quality": prior.get("quality"),
                "version": prior.get("version"),
                "inputs_used": prior.get("inputs_used"),
            })

    def get_prior(self, patient_id: str,
                  record_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with session_scope() as session:
            patient = self._patient(session, patient_id, create=False,
                                    lock=False)
            if patient is None:
                return None
            priors = patient.priors or {}
            if record_id is not None:
                prior = priors.get(record_id)
            elif priors:
                prior = max(priors.values(),
                            key=lambda item: item.get("timestamp", 0.0))
            else:
                prior = None
            return copy.deepcopy(prior)

    # -- twin event log ---------------------------------------------------
    def apply_twin_event(self, event: Event) -> State:
        with session_scope() as session:
            patient = self._patient(session, event.patient_id)
            engine = self._engine_for(patient, event.patient_id)
            try:
                state = engine.apply(event)
            except ValueError as exc:
                raise StageError("twin", "event_rejected", str(exc), 422) from exc

            patient.twin_state = state.to_dict()
            patient.twin_static = dict(engine.static)
            patient.twin_rule_derived = dict(engine.rule_derived)
            patient.twin_context = dict(engine.context)
            patient.updated_at = time.time()
            session.add(TwinEventRow(
                patient_id=event.patient_id,
                event_type=event.event_type,
                payload=event.to_dict(),
                created_at=time.time(),
            ))
            return state

    def get_twin_state(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with session_scope() as session:
            patient = self._patient(session, patient_id, create=False,
                                    lock=False)
            if patient is None or patient.twin_state is None:
                return None
            return copy.deepcopy(patient.twin_state)

    def get_twin_events(self, patient_id: str) -> List[Event]:
        with session_scope() as session:
            rows = session.scalars(
                select(TwinEventRow)
                .where(TwinEventRow.patient_id == patient_id)
                .order_by(TwinEventRow.id.asc())).all()
            return [event_from_dict(row.payload) for row in rows]

    def replay_twin_state(self, patient_id: str) -> Optional[State]:
        events = self.get_twin_events(patient_id)
        if not events:
            return None
        return TwinEngine(patient_id).replay(events)

    # -- sensor/fusion/report artifacts -----------------------------------
    def put_observation(self, patient_id: str, obs: Dict[str, Any]) -> None:
        with session_scope() as session:
            patient = self._patient(session, patient_id)
            observations = list(patient.observations or [])
            observations.append(obs)
            observations = observations[-50:]
            # Retain synchronized 30 s waveform_preview on the 5 most recent
            # captures so Neon/Postgres patient rows stay compact.
            cutoff_idx = max(0, len(observations) - 5)
            for idx in range(cutoff_idx):
                item = observations[idx]
                if isinstance(item, dict) and item.get("waveform_preview"):
                    trimmed = dict(item)
                    trimmed["has_waveform_preview"] = True
                    trimmed.pop("waveform_preview", None)
                    observations[idx] = trimmed
            patient.observations = observations
            patient.updated_at = time.time()
            self._audit_row(session, patient_id, "sensor_observation", {
                "observation_id": obs.get("observation_id"),
                "source": obs.get("source"),
                "quality": obs.get("quality"),
                "duration_seconds": obs.get("duration_seconds"),
            })

    def latest_observation(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with session_scope() as session:
            patient = self._patient(session, patient_id, create=False,
                                    lock=False)
            if patient is None:
                return None
            observations = patient.observations or []
            latest = next((row for row in reversed(observations) if not row.get("historical")), None)
            return copy.deepcopy(latest)

    def get_observation(self, patient_id: str,
                        observation_id: str) -> Optional[Dict[str, Any]]:
        with session_scope() as session:
            patient = self._patient(session, patient_id, create=False,
                                    lock=False)
            if patient is None:
                return None
            for item in reversed(patient.observations or []):
                if item.get("observation_id") == observation_id:
                    return copy.deepcopy(item)
            return None

    def list_observations(self, patient_id: str, limit: int = 50,
                          offset: int = 0) -> List[Dict[str, Any]]:
        with session_scope() as session:
            patient = self._patient(session, patient_id, create=False,
                                    lock=False)
            if patient is None:
                return []
            observations = list(reversed(patient.observations or []))
            return copy.deepcopy(observations[offset:offset + limit])

    def list_records(self, patient_id: str, limit: int = 50,
                     offset: int = 0) -> List[Dict[str, Any]]:
        with session_scope() as session:
            rows = session.query(ClinicalRecordRow).filter(
                ClinicalRecordRow.patient_id == patient_id,
            ).order_by(
                ClinicalRecordRow.created_at.desc(),
                ClinicalRecordRow.record_id.desc(),
            ).limit(limit).offset(offset).all()
            return [copy.deepcopy(row.payload) for row in rows]

    def put_fusion(self, patient_id: str, fusion: Dict[str, Any]) -> None:
        with session_scope() as session:
            patient = self._patient(session, patient_id)
            patient.last_fusion = fusion
            patient.updated_at = time.time()
            self._audit_row(session, patient_id, "fusion_result", {
                "version": fusion.get("version"),
                "mode": (fusion.get("provenance") or {}).get("mode") if isinstance(fusion.get("provenance"), dict) else None,
                "quality": fusion.get("quality"),
            })

    def get_fusion(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with session_scope() as session:
            patient = self._patient(session, patient_id, create=False,
                                    lock=False)
            return (copy.deepcopy(patient.last_fusion)
                    if patient is not None and patient.last_fusion else None)

    def put_report(self, patient_id: str, report: Dict[str, Any]) -> None:
        with session_scope() as session:
            patient = self._patient(session, patient_id)
            patient.last_report = report
            patient.updated_at = time.time()
            pressures = report.get("pressure") if isinstance(report.get("pressure"), dict) else {}
            self._audit_row(session, patient_id, "analysis_report", {
                "model_version": report.get("model_version"),
                "sbp": (pressures.get("SBP") or {}).get("value") if isinstance(pressures.get("SBP"), dict) else None,
                "dbp": (pressures.get("DBP") or {}).get("value") if isinstance(pressures.get("DBP"), dict) else None,
                "generated_from_timestamp": report.get("generated_from_timestamp"),
            })

    def get_report(self, patient_id: str) -> Optional[Dict[str, Any]]:
        with session_scope() as session:
            patient = self._patient(session, patient_id, create=False,
                                    lock=False)
            return (copy.deepcopy(patient.last_report)
                    if patient is not None and patient.last_report else None)

    # -- diagnostics ------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        with session_scope() as session:
            patients = session.scalar(
                select(func.count()).select_from(PatientRow)) or 0
            records = session.scalar(
                select(func.count()).select_from(ClinicalRecordRow)) or 0
            twin_patients = session.scalar(
                select(func.count(distinct(TwinEventRow.patient_id)))) or 0
            return {
                "patients": patients,
                "records": records,
                "twin_patients": twin_patients,
                "audit": "enabled" if self.audit.enabled else "database",
            }
