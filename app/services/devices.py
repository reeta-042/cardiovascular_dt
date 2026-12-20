"""Device registration, pairing, credential rotation, and revocation."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time
import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.db import session_scope
from app.errors import StageError
from app.persistence_models import AuditEntryRow, DeviceRow, EdgeSyncRow, PatientRow
from app.security.principal import Principal
from app.security.rbac import (
    CLINICIAN,
    HOSPITAL_ADMIN,
    PATIENT,
    has_active_consent,
    require_hospital_access,
    require_patient_access,
)
from app.services.identity import ensure_identity_schema


def _now() -> float:
    return time.time()


def credential_hash(credential: str) -> str:
    return hashlib.sha256(credential.encode("utf-8")).hexdigest()


def _device_dict(row: DeviceRow, *, patient_view: bool = False) -> Dict[str, Any]:
    last_seen = row.last_seen_at
    if patient_view and (not row.paired_at or (last_seen and last_seen < row.paired_at)):
        last_seen = None
    return {
        "device_id": row.device_id,
        "hospital_id": row.hospital_id,
        "patient_id": row.patient_id,
        "label": row.label,
        "firmware": row.firmware,
        "model": row.model,
        "status": row.status,
        "paired_at": row.paired_at,
        "revoked_at": row.revoked_at,
        "last_seen_at": last_seen,
        "metadata": {} if patient_view else dict(row.device_metadata or {}),
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def register_device(principal: Principal, hospital_id: str, *,
                    device_id: Optional[uuid.UUID] = None,
                    label: Optional[str] = None,
                    model: Optional[str] = None,
                    firmware: Optional[str] = None,
                    patient_id: Optional[str] = None,
                    metadata: Optional[Dict[str, Any]] = None
                    ) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id,
                            allowed_roles=(HOSPITAL_ADMIN, CLINICIAN))
    ensure_identity_schema()
    if patient_id is not None:
        with session_scope() as session:
            patient = session.get(PatientRow, patient_id)
            if (patient is None or patient.deleted_at is not None
                    or patient.hospital_id != hospital_id):
                raise StageError("device", "patient_not_found",
                                 "patient does not belong to this hospital", 404)
    if device_id is not None and device_id.int == 0:
        raise StageError("device", "invalid_device_id", "Use a nonzero wearable UUID.", 422)
    # Store the same canonical UUID that CTB1 decodes from the 16-byte device field.
    registered_id = str(device_id if device_id is not None else uuid.uuid4())
    credential = secrets.token_urlsafe(32)
    now = _now()
    with session_scope() as session:
        row = DeviceRow(
            device_id=registered_id, hospital_id=hospital_id,
            patient_id=patient_id, label=label, model=model,
            firmware=firmware, credential_hash=credential_hash(credential),
            status="active" if patient_id else "unpaired",
            paired_at=now if patient_id else None,
            device_metadata=metadata or {}, created_at=now, updated_at=now)
        session.add(row)
        try:
            session.flush()
        except IntegrityError as exc:
            session.rollback()
            if device_id is None or session.get(DeviceRow, registered_id) is None:
                raise
            raise StageError("device", "device_already_registered",
                             "This device UUID is already registered.", 409) from exc
        out = _device_dict(row)
    out["credential"] = credential
    out["credential_note"] = ("Only direct edge uploads need this one-time credential. "
                              "Keep it private. Phone uploads use the signed-in session.")
    return out


def list_devices(principal: Principal, hospital_id: str, *,
                 limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    require_hospital_access(principal, hospital_id, allowed_roles=(HOSPITAL_ADMIN, CLINICIAN))
    ensure_identity_schema()
    with session_scope() as session:
        rows = session.scalars(
            select(DeviceRow).where(DeviceRow.hospital_id == hospital_id)
            .order_by(DeviceRow.created_at.desc()).limit(max(1, min(limit, 200)))
            .offset(max(0, offset))).all()
        return [_device_dict(row) for row in rows]


def get_device(principal: Principal, device_id: str) -> Dict[str, Any]:
    ensure_identity_schema()
    with session_scope() as session:
        row = session.get(DeviceRow, device_id)
        if row is None:
            raise StageError("device", "device_not_found", "device not found",
                             404)
        require_hospital_access(principal, row.hospital_id, allowed_roles=(HOSPITAL_ADMIN, CLINICIAN))
        return _device_dict(row)


def update_device(principal: Principal, device_id: str, **fields: Any
                  ) -> Dict[str, Any]:
    ensure_identity_schema()
    with session_scope() as session:
        row = session.get(DeviceRow, device_id)
        if row is None:
            raise StageError("device", "device_not_found", "device not found",
                             404)
        require_hospital_access(principal, row.hospital_id,
                                allowed_roles=(HOSPITAL_ADMIN, CLINICIAN))
        patient_id = fields.get("patient_id")
        if patient_id is not None:
            patient = session.get(PatientRow, patient_id)
            if (patient is None or patient.deleted_at is not None
                    or patient.hospital_id != row.hospital_id):
                raise StageError("device", "patient_not_found",
                                 "patient does not belong to this hospital",
                                 404)
            row.patient_id = patient_id
            row.status = "active"
            row.paired_at = _now()
        for name in ("label", "model", "firmware", "status"):
            if fields.get(name) is not None:
                setattr(row, name, fields[name])
        row.updated_at = _now()
        session.flush()
        return _device_dict(row)


def rotate_credential(principal: Principal, device_id: str) -> Dict[str, Any]:
    ensure_identity_schema()
    credential = secrets.token_urlsafe(32)
    with session_scope() as session:
        row = session.get(DeviceRow, device_id)
        if row is None:
            raise StageError("device", "device_not_found", "device not found",
                             404)
        require_hospital_access(principal, row.hospital_id,
                                allowed_roles=(HOSPITAL_ADMIN, CLINICIAN))
        row.credential_hash = credential_hash(credential)
        row.updated_at = _now()
    return {"device_id": device_id, "credential": credential}


def revoke_device(principal: Principal, device_id: str) -> Dict[str, Any]:
    ensure_identity_schema()
    with session_scope() as session:
        row = session.get(DeviceRow, device_id)
        if row is None:
            raise StageError("device", "device_not_found", "device not found",
                             404)
        require_hospital_access(principal, row.hospital_id,
                                allowed_roles=(HOSPITAL_ADMIN, CLINICIAN))
        row.status = "revoked"
        row.revoked_at = _now()
        row.updated_at = row.revoked_at
    return {"device_id": device_id, "status": "revoked"}


def pair_device(principal: Principal, device_id: str,
                patient_id: str) -> Dict[str, Any]:
    return update_device(principal, device_id, patient_id=patient_id,
                         status="active")


def unpair_device(principal: Principal, device_id: str) -> Dict[str, Any]:
    ensure_identity_schema()
    with session_scope() as session:
        row = session.get(DeviceRow, device_id)
        if row is None:
            raise StageError("device", "device_not_found", "device not found", 404)
        require_hospital_access(principal, row.hospital_id,
                                allowed_roles=(HOSPITAL_ADMIN, CLINICIAN))
        row.patient_id = None
        row.status = "unpaired"
        row.paired_at = None
        row.updated_at = _now()
        session.flush()
        return _device_dict(row)


def _linked_patient(principal: Principal, patient_id: str) -> PatientRow:
    if not principal.is_user or principal.account_type != "patient":
        raise StageError("device", "patient_required", "Sign in with your patient account.", 403)
    patient = require_patient_access(principal, patient_id, scope="write")
    require_hospital_access(principal, patient.hospital_id, allowed_roles=(PATIENT,))
    return patient


def _available(hospital_id: str):
    return (DeviceRow.hospital_id == hospital_id, DeviceRow.revoked_at.is_(None),
            DeviceRow.patient_id.is_(None), DeviceRow.status.in_(("unpaired", "active")))


def available_devices(principal: Principal, patient_id: str, *, limit: int, offset: int):
    patient = _linked_patient(principal, patient_id)
    with session_scope() as session:
        return session.execute(
            select(DeviceRow.device_id, DeviceRow.label, DeviceRow.model)
            .where(*_available(patient.hospital_id))
            .order_by(DeviceRow.created_at.desc(), DeviceRow.device_id)
            .limit(limit).offset(offset)
        ).mappings().all()


def patient_pairing(principal: Principal, patient_id: str, device_id: str, *, release: bool):
    """Claim a free kit or release this patient's own kit in one conditional write."""
    patient = _linked_patient(principal, patient_id)
    if not release and not has_active_consent(patient):
        raise StageError("device", "consent_required", "Check current patient consent.", 403)
    now = _now()
    if release:
        conditions = (DeviceRow.hospital_id == patient.hospital_id, DeviceRow.patient_id == patient_id,
                      DeviceRow.status == "active", DeviceRow.revoked_at.is_(None))
        fields = dict(status="unpaired", patient_id=None, paired_at=None)
    else:
        conditions = _available(patient.hospital_id)
        fields = dict(status="active", patient_id=patient_id, paired_at=now)
    with session_scope() as session:
        changed = session.execute(
            update(DeviceRow).where(DeviceRow.device_id == device_id, *conditions)
            .values(**fields, updated_at=now).execution_options(synchronize_session=False)
        )
        if changed.rowcount != 1:
            # A retry after losing the response must not change the pairing time.
            row = session.get(DeviceRow, device_id)
            if (not release and row and row.hospital_id == patient.hospital_id
                    and row.patient_id == patient_id and row.status == "active" and row.revoked_at is None):
                return _device_dict(row, patient_view=True)
            raise StageError("device", "device_unavailable",
                             "This wearable is unavailable. Refresh your devices.", 409)
        action = "patient_device_unpair" if release else "patient_device_pair"
        session.add(AuditEntryRow(patient_id=patient_id, hospital_id=patient.hospital_id,
                                  actor_user_id=principal.user_id, kind=action, action=action,
                                  resource=f"device:{device_id}", timestamp=now, payload={}))
        return _device_dict(session.get(DeviceRow, device_id), patient_view=True)


def list_patient_devices(principal: Principal, patient_id: str,
                         limit: int = 50, offset: int = 0
                         ) -> List[Dict[str, Any]]:
    require_patient_access(principal, patient_id, scope="read")
    ensure_identity_schema()
    with session_scope() as session:
        patient = session.get(PatientRow, patient_id)
        if patient is None or patient.deleted_at is not None:
            raise StageError("device", "patient_not_found",
                             "patient not found", 404)
        require_hospital_access(principal, patient.hospital_id)
        rows = session.scalars(
            select(DeviceRow).where(DeviceRow.patient_id == patient_id,
                                    DeviceRow.hospital_id == patient.hospital_id)
            .order_by(DeviceRow.created_at.desc()).limit(max(1, min(limit, 200)))
            .offset(max(0, offset))).all()
        return [_device_dict(row, patient_view=principal.account_type == PATIENT) for row in rows]


def record_edge_sync(*, patient_id: str, hospital_id: Optional[str],
                     device_id: Optional[str], payload_hash: Optional[str],
                     results: List[Dict[str, Any]],
                     snapshot_version: Optional[int] = None
                     ) -> Dict[str, Any]:
    """Persist the aggregate outcome of one offline edge batch.

    Only hashes and per-file results are stored; packet bytes never enter SQL.
    """
    ensure_identity_schema()
    accepted = sum(1 for item in results
                   if item.get("status") == "accepted")
    rejected = len(results) - accepted
    status = ("completed" if rejected == 0
              else "failed" if accepted == 0 else "partial")
    now = _now()
    sync_id = str(uuid.uuid4())
    with session_scope() as session:
        session.add(EdgeSyncRow(
            sync_id=sync_id, patient_id=patient_id,
            device_id=device_id, hospital_id=hospital_id,
            snapshot_version=snapshot_version, status=status,
            payload_hash=payload_hash, received_at=now, processed_at=now,
            result={"results": results, "count": len(results),
                    "accepted": accepted, "rejected": rejected},
            created_at=now))
        session.add(AuditEntryRow(
            patient_id=patient_id, kind="edge_sync",
            payload={"sync_id": sync_id, "status": status,
                     "accepted": accepted, "rejected": rejected},
            timestamp=now, actor_user_id=f"device:{device_id}",
            hospital_id=hospital_id, action="edge_sync",
            resource=f"edge_sync:{sync_id}"))
    return {"sync_id": sync_id, "status": status,
            "accepted": accepted, "rejected": rejected}


def authenticate_device(device_id: str, credential: str) -> Dict[str, Any]:
    ensure_identity_schema()
    with session_scope() as session:
        row = session.get(DeviceRow, device_id)
        if row is None:
            raise StageError("device", "device_not_found", "device not found",
                             401)
        if (row.status != "active" or row.revoked_at is not None
                or not credential
                or not hmac.compare_digest(row.credential_hash,
                                           credential_hash(credential))):
            raise StageError("device", "device_auth_failed",
                             "device credential is invalid or revoked", 401)
        if not row.patient_id:
            raise StageError("device", "device_not_paired",
                             "device is not paired to a patient", 403)
        row.last_seen_at = _now()
        return {
            "device_id": row.device_id,
            "hospital_id": row.hospital_id,
            "patient_id": row.patient_id,
        }


def get_edge_sync(principal: Principal, patient_id: str,
                  sync_id: str) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="read")
    ensure_identity_schema()
    with session_scope() as session:
        row = session.get(EdgeSyncRow, sync_id)
        if row is None or row.patient_id != patient_id:
            raise StageError("edge", "sync_not_found",
                             "edge sync not found", 404)
        return {
            "sync_id": row.sync_id,
            "patient_id": row.patient_id,
            "device_id": row.device_id,
            "hospital_id": row.hospital_id,
            "snapshot_version": row.snapshot_version,
            "status": row.status,
            "payload_hash": row.payload_hash,
            "received_at": row.received_at,
            "processed_at": row.processed_at,
            "result": dict(row.result or {}),
            "created_at": row.created_at,
        }
