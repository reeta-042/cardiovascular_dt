"""Server-side role, tenant, and patient-access enforcement."""

from __future__ import annotations

import time
from typing import Iterable, Optional

from app.db import session_scope
from app.errors import StageError
from app.persistence_models import AuditEntryRow, PatientAccessGrantRow, PatientRow
from app.security.principal import Principal

HOSPITAL_ADMIN = "hospital_admin"
CLINICIAN = "clinician"
RESEARCHER = "researcher"
RECEPTIONIST = "receptionist"
PATIENT = "patient"
SERVICE = "service"

ALL_ROLES = frozenset({
    HOSPITAL_ADMIN, CLINICIAN, RESEARCHER, RECEPTIONIST, PATIENT, SERVICE,
})
STAFF_ROLES = frozenset({
    HOSPITAL_ADMIN, CLINICIAN, RESEARCHER, RECEPTIONIST,
})
WRITE_ROLES = frozenset({HOSPITAL_ADMIN, CLINICIAN, RECEPTIONIST})


def require_roles(principal: Principal, allowed: Iterable[str]) -> None:
    if not principal.roles.intersection(set(allowed)):
        raise StageError("auth", "forbidden",
                         "principal lacks the required role", 403,
                         {"required_roles": sorted(set(allowed))})


def require_hospital_access(principal: Principal, hospital_id: str, *,
                            allowed_roles: Optional[Iterable[str]] = None,
                            allow_service: bool = False) -> None:
    if principal.is_dev:
        return
    if principal.is_service:
        if allow_service:
            return
        raise StageError("auth", "forbidden",
                         "service credentials cannot administer hospitals", 403)
    membership = principal.membership(hospital_id)
    if membership is None:
        raise StageError("auth", "forbidden",
                         "principal is not a member of this hospital", 403,
                         {"hospital_id": hospital_id})
    if allowed_roles and membership["role"] not in set(allowed_roles):
        raise StageError("auth", "forbidden",
                         "principal lacks the required hospital role", 403,
                         {"hospital_id": hospital_id,
                          "role": membership["role"]})


def _patient_row(patient_id: str) -> PatientRow:
    with session_scope() as session:
        row = session.get(PatientRow, patient_id)
        if row is None or row.deleted_at is not None:
            raise StageError("auth", "patient_not_found",
                             "patient not found", 404)
        session.expunge(row)
        return row


def has_active_consent(patient: PatientRow) -> bool:
    """Use both the current status and the latest recorded consent expiry."""
    if patient.consent_status != "granted":
        return False
    with session_scope() as session:
        event = session.query(AuditEntryRow).filter_by(
            patient_id=patient.patient_id, kind="consent_update"
        ).order_by(AuditEntryRow.id.desc()).first()
        if event is None:
            return True  # Status was set on registration.
        terms = event.payload or {}
        until = terms.get("expires_at")
        return (terms.get("consent_status") == "granted"
                and (until is None or until > time.time()))


def _has_active_grant(user_id: str, patient_id: str, scope: str) -> bool:
    now = time.time()
    with session_scope() as session:
        row = session.query(PatientAccessGrantRow).filter(
            PatientAccessGrantRow.patient_id == patient_id,
            PatientAccessGrantRow.grantee_user_id == user_id,
            PatientAccessGrantRow.status == "active",
        ).first()
        if row is None:
            return False
        if row.expires_at is not None and row.expires_at <= now:
            return False
        if scope == "read":
            return row.scope in ("read", "write", "full")
        return row.scope in ("write", "full")


def require_patient_access(principal: Principal, patient_id: str,
                           scope: str = "read") -> PatientRow:
    """Enforce tenant membership, role, or an explicit patient grant.

    Service/gateway credentials are permitted only for their documented
    sensor/upload scope; they do not gain hospital administration rights.
    """
    if principal.is_service:
        return _patient_row(patient_id)
    patient = _patient_row(patient_id)
    if principal.account_type == "patient":
        if _has_active_grant(principal.user_id, patient_id, scope):
            return patient
        raise StageError("auth", "forbidden",
                         "patient is not authorized for this record", 403)
    if not patient.hospital_id:
        raise StageError("auth", "forbidden",
                         "patient has no tenant assignment", 403)
    membership = principal.membership(patient.hospital_id)
    if membership is None:
        if _has_active_grant(principal.user_id, patient_id, scope):
            return patient
        raise StageError("auth", "forbidden",
                         "principal cannot access this patient", 403,
                         {"patient_id": patient_id})
    role = membership["role"]
    if role not in STAFF_ROLES:
        raise StageError("auth", "forbidden",
                         "role cannot access patient records", 403)
    if scope != "read" and role not in WRITE_ROLES:
        raise StageError("auth", "forbidden",
                         "role has read-only patient access", 403)
    return patient
