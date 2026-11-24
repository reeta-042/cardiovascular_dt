"""Sensor upload metadata and processing status (no raw sample bytes in DB)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from sqlalchemy import select

from app.db import session_scope
from app.errors import StageError
from app.persistence_models import SensorUploadRow
from app.services.identity import ensure_identity_schema

_UPLOAD_FIELDS = (
    "upload_id", "patient_id", "device_id", "hospital_id", "status",
    "sequence", "captured_at_us", "received_at", "processed_at",
    "packet_sha256", "packet_size", "format_version", "sample_rate_hz",
    "ecg_count", "ppg_count", "quality", "validation_result", "error_code",
    "error_message", "raw_object_key", "raw_sha256", "raw_size",
    "retention_policy", "retention_expires_at", "encryption_mode",
    "consent_version", "observation", "idempotency_key", "created_at",
    "updated_at",
)


def _row_dict(row: SensorUploadRow) -> Dict[str, Any]:
    return {name: getattr(row, name) for name in _UPLOAD_FIELDS}


def create_upload(record: Dict[str, Any]) -> Dict[str, Any]:
    ensure_identity_schema()
    now = time.time()
    upload_id = str(record["upload_id"])
    with session_scope() as session:
        existing = session.get(SensorUploadRow, upload_id)
        if existing is not None:
            return _row_dict(existing)
        row = SensorUploadRow(
            upload_id=upload_id,
            patient_id=str(record["patient_id"]),
            device_id=record.get("device_id"),
            hospital_id=record.get("hospital_id"),
            status=str(record.get("status") or "received"),
            sequence=record.get("sequence"),
            captured_at_us=record.get("captured_at_us"),
            received_at=float(record.get("received_at") or now),
            processed_at=record.get("processed_at"),
            packet_sha256=str(record["packet_sha256"]),
            packet_size=int(record["packet_size"]),
            format_version=int(record.get("format_version") or 1),
            sample_rate_hz=record.get("sample_rate_hz"),
            ecg_count=record.get("ecg_count"),
            ppg_count=record.get("ppg_count"),
            quality=record.get("quality"),
            validation_result=record.get("validation_result") or {},
            error_code=record.get("error_code"),
            error_message=record.get("error_message"),
            raw_object_key=record.get("raw_object_key"),
            raw_sha256=record.get("raw_sha256"),
            raw_size=record.get("raw_size"),
            retention_policy=record.get("retention_policy"),
            retention_expires_at=record.get("retention_expires_at"),
            encryption_mode=record.get("encryption_mode"),
            consent_version=record.get("consent_version"),
            observation=record.get("observation"),
            idempotency_key=record.get("idempotency_key"),
            created_at=float(record.get("created_at") or now),
            updated_at=now,
        )
        session.add(row)
        session.flush()
        return _row_dict(row)


def update_upload(upload_id: str, **fields: Any) -> Dict[str, Any]:
    ensure_identity_schema()
    allowed = set(_UPLOAD_FIELDS) - {"upload_id", "created_at"}
    unknown = set(fields) - allowed
    if unknown:
        raise StageError("sensor", "invalid_upload_update",
                         "unknown upload fields", 500,
                         {"fields": sorted(unknown)})
    with session_scope() as session:
        row = session.get(SensorUploadRow, upload_id)
        if row is None:
            raise StageError("sensor", "upload_not_found",
                             "sensor upload not found", 404)
        for name, value in fields.items():
            setattr(row, name, value)
        row.updated_at = time.time()
        return _row_dict(row)


def get_upload(upload_id: str) -> Optional[Dict[str, Any]]:
    ensure_identity_schema()
    with session_scope() as session:
        row = session.get(SensorUploadRow, upload_id)
        return _row_dict(row) if row is not None else None


def find_by_idempotency(key: str) -> Optional[Dict[str, Any]]:
    if not key:
        return None
    ensure_identity_schema()
    with session_scope() as session:
        row = session.scalar(
            select(SensorUploadRow).where(
                SensorUploadRow.idempotency_key == key))
        return _row_dict(row) if row is not None else None


def find_by_sha256(patient_id: str,
                   packet_sha256: str) -> Optional[Dict[str, Any]]:
    ensure_identity_schema()
    with session_scope() as session:
        row = session.scalar(
            select(SensorUploadRow)
            .where(SensorUploadRow.patient_id == patient_id,
                   SensorUploadRow.packet_sha256 == packet_sha256)
            .order_by(SensorUploadRow.created_at.asc()))
        return _row_dict(row) if row is not None else None


def list_uploads(patient_id: str, *, limit: int = 50, offset: int = 0
                 ) -> List[Dict[str, Any]]:
    ensure_identity_schema()
    limit = max(1, min(int(limit), 200))
    with session_scope() as session:
        rows = session.scalars(
            select(SensorUploadRow)
            .where(SensorUploadRow.patient_id == patient_id)
            .order_by(SensorUploadRow.received_at.desc(),
                      SensorUploadRow.upload_id.desc())
            .limit(limit).offset(max(0, int(offset)))).all()
        return [_row_dict(row) for row in rows]
