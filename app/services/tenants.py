"""Hospital, membership, patient, consent, and audit services."""

from __future__ import annotations

import secrets
import time
import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select

from app.db import session_scope
from app.errors import StageError
from app.persistence_models import (
    AuditEntryRow,
    HospitalLinkCodeRow,
    HospitalRow,
    MembershipRow,
    PatientAccessGrantRow,
    PatientRow,
    UserRow,
)
from app.security.passwords import hash_password
from app.security.principal import Principal
from app.security.rbac import (
    ALL_ROLES,
    HOSPITAL_ADMIN,
    STAFF_ROLES,
    WRITE_ROLES,
    require_hospital_access,
)
from app.services.identity import (
    ensure_identity_schema,
    normalize_email,
)
from deployment.config import settings

SENSITIVE_KEYS = frozenset({
    "ecg", "ppg", "samples", "waveform", "waveform_preview", "raw_waveform",
    "raw_samples", "document", "raw_document", "raw_text", "ocr_text",
    "tesseract_text", "easyocr_text",
})


def _now() -> float:
    return time.time()


def _audit(actor: Optional[Principal], *, hospital_id: Optional[str],
           patient_id: Optional[str], action: str, resource: str,
           payload: Optional[Dict[str, Any]] = None) -> None:
    ensure_identity_schema()
    now = _now()
    with session_scope() as session:
        session.add(AuditEntryRow(
            patient_id=patient_id or "system",
            kind=action,
            payload=payload or {},
            timestamp=now,
            actor_user_id=(actor.user_id if actor else None),
            hospital_id=hospital_id,
            action=action,
            resource=resource,
        ))


def sanitize(value: Any) -> Any:
    """Remove raw waveform/document/OCR material from API payloads."""
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()
                if key not in SENSITIVE_KEYS}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    return value


def _hospital_dict(row: HospitalRow, role: Optional[str] = None
                   ) -> Dict[str, Any]:
    return {
        "hospital_id": row.id,
        "name": row.name,
        "status": row.status,
        "role": role,
        "created_at": row.created_at,
        "settings": dict(row.settings or {}),
    }


def _patient_dict(row: PatientRow) -> Dict[str, Any]:
    return {
        "patient_id": row.patient_id,
        "hospital_id": row.hospital_id,
        "device_pairing_required": settings.device_pairing_required(row.hospital_id),
        "assigned_doctor_id": getattr(row, "assigned_doctor_id", None),
        "external_id": row.external_id,
        "full_name": row.full_name,
        "date_of_birth": row.date_of_birth,
        "sex": row.sex,
        "phone_number": getattr(row, "phone_number", None),
        "preferred_channel": getattr(row, "preferred_channel", None) or "sms",
        "has_push_token": bool(getattr(row, "push_token", None)),
        "consent_status": row.consent_status,
        "retention_policy": row.retention_policy,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "deleted_at": row.deleted_at,
    }


# ---------------------------------------------------------------------------
# Hospitals and memberships
# ---------------------------------------------------------------------------

def create_hospital(principal: Principal, name: str) -> Dict[str, Any]:
    ensure_identity_schema()
    if not (principal.is_dev or principal.is_user):
        raise StageError("auth", "forbidden",
                         "only a user can create a hospital", 403)
    if principal.is_user and not principal.roles.intersection(STAFF_ROLES):
        raise StageError("auth", "forbidden",
                         "staff role is required to create a hospital", 403)
    hospital_id = str(uuid.uuid4())
    now = _now()
    with session_scope() as session:
        hospital = HospitalRow(id=hospital_id, name=name.strip(),
                               status="active", settings={},
                               created_at=now, updated_at=now)
        session.add(hospital)
        if principal.is_user:
            session.add(MembershipRow(
                id=str(uuid.uuid4()), hospital_id=hospital_id,
                user_id=principal.user_id, role=HOSPITAL_ADMIN,
                status="active", created_at=now, updated_at=now))
        session.flush()
        out = _hospital_dict(hospital,
                             HOSPITAL_ADMIN if principal.is_user else None)
    _audit(principal, hospital_id=hospital_id, patient_id=None,
           action="hospital_create", resource=f"hospital:{hospital_id}",
           payload={"name": name})
    return out


def list_hospitals(principal: Principal) -> List[Dict[str, Any]]:
    ensure_identity_schema()
    if principal.is_dev:
        with session_scope() as session:
            rows = session.scalars(
                select(HospitalRow).where(HospitalRow.deleted_at.is_(None))
                .order_by(HospitalRow.created_at.asc())).all()
            return [_hospital_dict(row) for row in rows]
    if not principal.is_user:
        raise StageError("auth", "forbidden",
                         "user identity required", 403)
    with session_scope() as session:
        rows = session.execute(
            select(HospitalRow, MembershipRow.role)
            .join(MembershipRow, MembershipRow.hospital_id == HospitalRow.id)
            .where(MembershipRow.user_id == principal.user_id,
                   MembershipRow.status == "active",
                   HospitalRow.deleted_at.is_(None))
            .order_by(HospitalRow.created_at.asc())).all()
        return [_hospital_dict(row, role) for row, role in rows]


def get_hospital(principal: Principal, hospital_id: str) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id)
    with session_scope() as session:
        row = session.get(HospitalRow, hospital_id)
        if row is None or row.deleted_at is not None:
            raise StageError("tenant", "hospital_not_found",
                             "hospital not found", 404)
        role = None
        if principal.is_user:
            membership = principal.membership(hospital_id)
            role = membership["role"] if membership else None
        return _hospital_dict(row, role)


def update_hospital(principal: Principal, hospital_id: str,
                    **fields: Any) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id,
                            allowed_roles=(HOSPITAL_ADMIN,))
    with session_scope() as session:
        row = session.get(HospitalRow, hospital_id)
        if row is None or row.deleted_at is not None:
            raise StageError("tenant", "hospital_not_found",
                             "hospital not found", 404)
        for name in ("name", "status"):
            if fields.get(name) is not None:
                setattr(row, name, fields[name])
        row.updated_at = _now()
        session.flush()
        out = _hospital_dict(row, principal.membership(hospital_id))
    _audit(principal, hospital_id=hospital_id, patient_id=None,
           action="hospital_update", resource=f"hospital:{hospital_id}",
           payload={key: value for key, value in fields.items()
                    if value is not None})
    return out


def hospital_summary(principal: Principal,
                     hospital_id: str) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id)
    with session_scope() as session:
        patients = session.scalar(
            select(func.count()).select_from(PatientRow).where(
                PatientRow.hospital_id == hospital_id,
                PatientRow.deleted_at.is_(None)))
        members = session.scalar(
            select(func.count()).select_from(MembershipRow).where(
                MembershipRow.hospital_id == hospital_id,
                MembershipRow.status == "active"))
        return {
            "hospital_id": hospital_id,
            "patients": int(patients or 0),
            "members": int(members or 0),
            "active": True,
        }


def get_hospital_settings(principal: Principal,
                          hospital_id: str) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id,
                            allowed_roles=(HOSPITAL_ADMIN,))
    with session_scope() as session:
        row = session.get(HospitalRow, hospital_id)
        if row is None or row.deleted_at is not None:
            raise StageError("tenant", "hospital_not_found",
                             "hospital not found", 404)
        return {"hospital_id": hospital_id, "settings": dict(row.settings or {})}


def update_hospital_settings(principal: Principal, hospital_id: str,
                             settings_update: Dict[str, Any]
                             ) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id,
                            allowed_roles=(HOSPITAL_ADMIN,))
    with session_scope() as session:
        row = session.get(HospitalRow, hospital_id)
        if row is None or row.deleted_at is not None:
            raise StageError("tenant", "hospital_not_found",
                             "hospital not found", 404)
        merged = dict(row.settings or {})
        merged.update(settings_update)
        if merged.get("default_retention_policy") not in (
                None, "derived_only", "raw_30d", "raw_90d", "raw_1y"):
            raise StageError("tenant", "invalid_retention_policy",
                             "unsupported retention policy", 422)
        row.settings = merged
        row.updated_at = _now()
        session.flush()
        out = {"hospital_id": hospital_id, "settings": merged}
    _audit(principal, hospital_id=hospital_id, patient_id=None,
           action="hospital_settings_update",
           resource=f"hospital:{hospital_id}", payload=settings_update)
    return out


def _member_dict(membership: MembershipRow,
                 user: Optional[UserRow]) -> Dict[str, Any]:
    return {
        "membership_id": membership.id,
        "user_id": membership.user_id,
        "email": user.email if user else "",
        "full_name": user.full_name if user else None,
        "role": membership.role,
        "status": membership.status,
        "created_at": membership.created_at,
    }


def list_members(principal: Principal,
                 hospital_id: str) -> List[Dict[str, Any]]:
    require_hospital_access(principal, hospital_id,
                            allowed_roles=(HOSPITAL_ADMIN,))
    with session_scope() as session:
        rows = session.execute(
            select(MembershipRow, UserRow)
            .join(UserRow, UserRow.id == MembershipRow.user_id)
            .where(MembershipRow.hospital_id == hospital_id)
            .order_by(MembershipRow.created_at.asc())).all()
        return [_member_dict(membership, user) for membership, user in rows]


def invite_member(principal: Principal, hospital_id: str, email: str,
                  role: str, full_name: Optional[str]) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id,
                            allowed_roles=(HOSPITAL_ADMIN,))
    if role not in ALL_ROLES or role == "service":
        raise StageError("tenant", "invalid_role",
                         "unsupported membership role", 422)
    normalized = normalize_email(email)
    now = _now()
    with session_scope() as session:
        user = session.scalar(select(UserRow).where(
            UserRow.email_normalized == normalized))
        created_user = False
        if user is None:
            if role == "patient":
                raise StageError(
                    "tenant", "patient_invite_requires_account",
                    "patient users must register before being linked", 422)
            user = UserRow(
                id=str(uuid.uuid4()), email=str(email),
                email_normalized=normalized,
                password_hash=hash_password(secrets.token_urlsafe(32)),
                full_name=full_name, account_type="staff",
                status="active", created_at=now, updated_at=now)
            session.add(user)
            session.flush()
            created_user = True
        membership = session.scalar(select(MembershipRow).where(
            MembershipRow.hospital_id == hospital_id,
            MembershipRow.user_id == user.id))
        if membership is not None and membership.status == "active":
            raise StageError("tenant", "member_exists",
                             "user is already an active member", 409)
        if membership is None:
            membership = MembershipRow(
                id=str(uuid.uuid4()), hospital_id=hospital_id,
                user_id=user.id, role=role, status="active",
                created_at=now, updated_at=now)
            session.add(membership)
        else:
            membership.role = role
            membership.status = "active"
            membership.updated_at = now
        session.flush()
        out = _member_dict(membership, user)
        out["created_user"] = created_user
    _audit(principal, hospital_id=hospital_id, patient_id=None,
           action="member_invite", resource=f"hospital:{hospital_id}",
           payload={"email": normalized, "role": role})
    return out


def _membership_by_identifier(session, hospital_id: str, identifier: str):
    membership = session.get(MembershipRow, identifier)
    if membership is not None and membership.hospital_id == hospital_id:
        return membership
    return session.scalar(select(MembershipRow).where(
        MembershipRow.hospital_id == hospital_id,
        MembershipRow.user_id == identifier))


def update_member(principal: Principal, hospital_id: str,
                  membership_id: str, **fields: Any) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id,
                            allowed_roles=(HOSPITAL_ADMIN,))
    with session_scope() as session:
        membership = _membership_by_identifier(session, hospital_id,
                                               membership_id)
        if membership is None:
            raise StageError("tenant", "member_not_found",
                             "membership not found", 404)
        if fields.get("role") is not None:
            if fields["role"] == "service" or fields["role"] not in ALL_ROLES:
                raise StageError("tenant", "invalid_role",
                                 "unsupported membership role", 422)
            membership.role = fields["role"]
        if fields.get("status") is not None:
            membership.status = fields["status"]
        membership.updated_at = _now()
        user = session.get(UserRow, membership.user_id)
        session.flush()
        out = _member_dict(membership, user)
    _audit(principal, hospital_id=hospital_id, patient_id=None,
           action="member_update", resource=f"membership:{membership_id}",
           payload={key: value for key, value in fields.items()
                    if value is not None})
    return out


def delete_member(principal: Principal, hospital_id: str,
                  membership_id: str) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id,
                            allowed_roles=(HOSPITAL_ADMIN,))
    with session_scope() as session:
        membership = _membership_by_identifier(session, hospital_id,
                                               membership_id)
        if membership is None:
            raise StageError("tenant", "member_not_found",
                             "membership not found", 404)
        membership.status = "removed"
        membership.updated_at = _now()
    _audit(principal, hospital_id=hospital_id, patient_id=None,
           action="member_remove", resource=f"membership:{membership_id}")
    return {"status": "removed", "membership_id": membership_id}


# ---------------------------------------------------------------------------
# Patients, consent, and audit
# ---------------------------------------------------------------------------

def create_patient(principal: Principal, hospital_id: str,
                   **fields: Any) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id,
                            allowed_roles=WRITE_ROLES)
    requested = fields.get("patient_id")
    if requested is not None:
        patient_id = str(requested)
        if (not patient_id or len(patient_id) > 255
                or any(ord(char) < 32 for char in patient_id)):
            raise StageError("patient", "invalid_patient_id",
                             "patient_id must be a non-empty printable string",
                             422)
    else:
        patient_id = str(uuid.uuid4())
    now = _now()
    with session_scope() as session:
        if session.get(PatientRow, patient_id) is not None:
            raise StageError("patient", "patient_exists",
                             "patient_id already exists", 409)
        row = PatientRow(
            patient_id=patient_id,
            records={}, priors={}, observations=[],
            twin_static={}, twin_rule_derived={}, twin_context={},
            hospital_id=hospital_id,
            assigned_doctor_id=fields.get("assigned_doctor_id"),
            external_id=fields.get("external_id"),
            full_name=fields.get("full_name"),
            date_of_birth=fields.get("date_of_birth"),
            sex=fields.get("sex"),
            phone_number=(str(fields["phone_number"]).strip() if fields.get("phone_number") else None),
            preferred_channel=fields.get("preferred_channel") or "sms",
            push_token=(str(fields["push_token"]).strip() if fields.get("push_token") else None),
            consent_status=fields.get("consent_status") or "unknown",
            retention_policy=fields.get("retention_policy") or "derived_only",
            created_at=now, updated_at=now)
        session.add(row)
        session.flush()
        out = _patient_dict(row)
    _audit(principal, hospital_id=hospital_id, patient_id=patient_id,
           action="patient_create", resource=f"patient:{patient_id}",
           payload={"external_id": fields.get("external_id")})
    return out


def list_patients(principal: Principal, hospital_id: str, *,
                  limit: int = 50, offset: int = 0) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id)
    limit = max(1, min(int(limit), 200))
    with session_scope() as session:
        base = select(PatientRow).where(
            PatientRow.hospital_id == hospital_id,
            PatientRow.deleted_at.is_(None))
        count = session.scalar(
            select(func.count()).select_from(PatientRow).where(
                PatientRow.hospital_id == hospital_id,
                PatientRow.deleted_at.is_(None)))
        rows = session.scalars(
            base.order_by(PatientRow.created_at.desc())
            .limit(limit).offset(max(0, int(offset)))).all()
        return {"patients": [_patient_dict(row) for row in rows],
                "count": int(count or 0)}


def get_patient(principal: Principal, patient_id: str) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    row = require_patient_access(principal, patient_id, scope="read")
    return _patient_dict(row)


def update_patient(principal: Principal, patient_id: str,
                   **fields: Any) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    require_patient_access(principal, patient_id, scope="write")
    with session_scope() as session:
        row = session.get(PatientRow, patient_id)
        if row is None or row.deleted_at is not None:
            raise StageError("patient", "patient_not_found",
                             "patient not found", 404)
        for name in ("external_id", "full_name", "date_of_birth", "sex",
                     "phone_number", "preferred_channel", "push_token",
                     "consent_status", "retention_policy", "assigned_doctor_id"):
            if name in fields and fields[name] is not None:
                val = fields[name].strip() if name in ("phone_number", "push_token") and isinstance(fields[name], str) else fields[name]
                setattr(row, name, val or None if name in ("phone_number", "push_token") else val)
        row.updated_at = _now()
        session.flush()
        out = _patient_dict(row)
        hospital_id = row.hospital_id
    _audit(principal, hospital_id=hospital_id, patient_id=patient_id,
           action="patient_update", resource=f"patient:{patient_id}",
           payload={key: value for key, value in fields.items()
                    if value is not None})
    return out


def update_consent(principal: Principal, patient_id: str,
                   **fields: Any) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    require_patient_access(principal, patient_id, scope="write")
    with session_scope() as session:
        row = session.get(PatientRow, patient_id)
        if row is None or row.deleted_at is not None:
            raise StageError("patient", "patient_not_found",
                             "patient not found", 404)
        row.consent_status = fields["consent_status"]
        row.retention_policy = fields.get("retention_policy") or "derived_only"
        row.updated_at = _now()
        session.flush()
        out = {
            "patient_id": patient_id,
            "consent_status": row.consent_status,
            "retention_policy": row.retention_policy,
            "consent_version": fields.get("consent_version"),
            "expires_at": fields.get("expires_at"),
            "updated_at": row.updated_at,
        }
        # Commit status and expiry together so an interrupted request cannot
        # grant access without recording the terms of the consent.
        session.add(AuditEntryRow(
            patient_id=patient_id, hospital_id=row.hospital_id, timestamp=row.updated_at,
            actor_user_id=principal.user_id, kind="consent_update", action="consent_update",
            resource=f"patient:{patient_id}",
            payload={key: value for key, value in fields.items() if value is not None},
        ))
    return out


def delete_patient(principal: Principal, patient_id: str) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    require_patient_access(principal, patient_id, scope="write")
    with session_scope() as session:
        row = session.get(PatientRow, patient_id)
        if row is None or row.deleted_at is not None:
            raise StageError("patient", "patient_not_found",
                             "patient not found", 404)
        row.deleted_at = _now()
        row.updated_at = row.deleted_at
        hospital_id = row.hospital_id
    _audit(principal, hospital_id=hospital_id, patient_id=patient_id,
           action="patient_delete", resource=f"patient:{patient_id}")
    return {"status": "deleted", "patient_id": patient_id}


def patient_records(principal: Principal, patient_id: str, *,
                    limit: int = 50, offset: int = 0) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    from app.store import store
    require_patient_access(principal, patient_id, scope="read")
    rows = store.list_records(patient_id, limit=limit, offset=offset)
    return {"records": [sanitize(row) for row in rows], "count": len(rows)}


def patient_observations(principal: Principal, patient_id: str, *,
                         limit: int = 50, offset: int = 0
                         ) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    from app.store import store
    require_patient_access(principal, patient_id, scope="read")
    rows = store.list_observations(patient_id, limit=limit, offset=offset)
    return {"observations": [sanitize(row) for row in rows],
            "count": len(rows)}


def patient_reports(principal: Principal, patient_id: str, *, use_ai=True) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    from app.services import assistant
    from app.services.care import care_for, with_care
    from app.store import store
    patient = require_patient_access(principal, patient_id, scope="read")
    promoted = assistant.list_promoted_scenarios(principal, patient_id, for_patient=True)
    plan = care_for(patient_id)
    status = {"deterministic": "True"}
    report = with_care(store.get_report(patient_id), plan, patient=patient if use_ai else None,
                       status=status)
    return {
        "report": sanitize(report),
        "validation_status": status,
        "care_plan": sanitize(plan),
        "fusion": sanitize(store.get_fusion(patient_id)),
        "twin_state": sanitize(store.get_twin_state(patient_id)),
        "promoted_scenarios": sanitize(promoted),
    }


def patient_audit(principal: Principal, patient_id: str, *,
                  limit: int = 100, offset: int = 0) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    require_patient_access(principal, patient_id, scope="read")
    limit = max(1, min(int(limit), 500))
    with session_scope() as session:
        rows = session.scalars(
            select(AuditEntryRow)
            .where(AuditEntryRow.patient_id == patient_id)
            .order_by(AuditEntryRow.timestamp.desc())
            .limit(limit).offset(max(0, int(offset)))).all()
        entries = [{
            "id": row.id,
            "kind": row.kind,
            "timestamp": row.timestamp,
            "actor_user_id": row.actor_user_id,
            "action": row.action,
            "resource": row.resource,
            "payload": sanitize(row.payload),
        } for row in rows]
        count = session.scalar(
            select(func.count()).select_from(AuditEntryRow).where(
                AuditEntryRow.patient_id == patient_id))
        return {"entries": entries, "count": int(count or 0)}


def create_access_grant(principal: Principal, patient_id: str, *,
                        user_id: Optional[str] = None,
                        email: Optional[str] = None,
                        scope: str = "read",
                        expires_at: Optional[float] = None) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    patient = require_patient_access(principal, patient_id, scope="write")
    if scope not in ("read", "write", "full"):
        raise StageError("patient", "invalid_grant_scope",
                         "scope must be read, write, or full", 422)
    now = _now()
    with session_scope() as session:
        grantee = None
        if user_id:
            grantee = session.get(UserRow, user_id)
        elif email:
            grantee = session.scalar(select(UserRow).where(
                UserRow.email_normalized == normalize_email(email)))
        if grantee is None or grantee.deleted_at is not None:
            raise StageError("patient", "grantee_not_found",
                             "grantee user not found", 404)
        existing = session.scalar(select(PatientAccessGrantRow).where(
            PatientAccessGrantRow.patient_id == patient_id,
            PatientAccessGrantRow.grantee_user_id == grantee.id))
        if existing is None:
            existing = PatientAccessGrantRow(
                id=str(uuid.uuid4()), patient_id=patient_id,
                grantee_user_id=grantee.id,
                granted_by_user_id=(principal.user_id
                                    if principal.is_user else None),
                scope=scope, status="active", expires_at=expires_at,
                created_at=now, updated_at=now)
            session.add(existing)
        else:
            existing.scope = scope
            existing.status = "active"
            existing.expires_at = expires_at
            existing.updated_at = now
        session.flush()
        out = {
            "grant_id": existing.id,
            "patient_id": patient_id,
            "grantee_user_id": grantee.id,
            "grantee_email": grantee.email,
            "scope": existing.scope,
            "status": existing.status,
            "expires_at": existing.expires_at,
            "created_at": existing.created_at,
        }
    _audit(principal, hospital_id=patient.hospital_id, patient_id=patient_id,
           action="access_grant_create",
           resource=f"patient:{patient_id}",
           payload={"grantee_user_id": out["grantee_user_id"],
                    "scope": scope})
    return out


def list_access_grants(principal: Principal, patient_id: str
                       ) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    require_patient_access(principal, patient_id, scope="read")
    with session_scope() as session:
        rows = session.scalars(select(PatientAccessGrantRow).where(
            PatientAccessGrantRow.patient_id == patient_id,
            PatientAccessGrantRow.status == "active")).all()
        grants = []
        for row in rows:
            user = session.get(UserRow, row.grantee_user_id)
            grants.append({
                "grant_id": row.id,
                "patient_id": row.patient_id,
                "grantee_user_id": row.grantee_user_id,
                "grantee_email": user.email if user else None,
                "scope": row.scope,
                "status": row.status,
                "expires_at": row.expires_at,
                "created_at": row.created_at,
            })
        return {"grants": grants, "count": len(grants)}


def delete_access_grant(principal: Principal, patient_id: str,
                        grant_id: str) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    patient = require_patient_access(principal, patient_id, scope="write")
    with session_scope() as session:
        row = session.get(PatientAccessGrantRow, grant_id)
        if row is None or row.patient_id != patient_id:
            raise StageError("patient", "grant_not_found",
                             "access grant not found", 404)
        row.status = "revoked"
        row.updated_at = _now()
    _audit(principal, hospital_id=patient.hospital_id, patient_id=patient_id,
           action="access_grant_revoke", resource=f"patient:{patient_id}",
           payload={"grant_id": grant_id})
    return {"grant_id": grant_id, "status": "revoked"}


def export_patient(principal: Principal, patient_id: str) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    from app.store import store
    row = require_patient_access(principal, patient_id, scope="read")
    return sanitize({
        "patient": _patient_dict(row),
        "records": store.list_records(patient_id, limit=200),
        "observations": store.list_observations(patient_id, limit=200),
        "report": store.get_report(patient_id),
        "fusion": store.get_fusion(patient_id),
        "twin_state": store.get_twin_state(patient_id),
        "exported_at": _now(),
        "format": "cardiotwin-export-v1",
    })


# ---------------------------------------------------------------------------
# Link Codes, Doctor Assignment, and Patient Triage
# ---------------------------------------------------------------------------

def _link_code_dict(row: HospitalLinkCodeRow) -> Dict[str, Any]:
    return {
        "code_id": row.id,
        "code": row.code,
        "hospital_id": row.hospital_id,
        "created_by_user_id": row.created_by_user_id,
        "doctor_id": row.doctor_id,
        "max_uses": row.max_uses,
        "use_count": row.use_count,
        "expires_at": row.expires_at,
        "revoked_at": row.revoked_at,
        "qr_payload": f"cardiotwin://link?code={row.code}&hospital_id={row.hospital_id}",
        "created_at": row.created_at,
    }


def create_link_code(principal: Principal, hospital_id: str, *,
                     doctor_id: Optional[str] = None,
                     max_uses: Optional[int] = 1,
                     ttl_days: int = 7) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id, allowed_roles=STAFF_ROLES)
    ensure_identity_schema()
    now = _now()
    ttl = max(1, min(int(ttl_days or 7), 90)) * 86400
    expires_at = now + ttl

    with session_scope() as session:
        if doctor_id:
            doctor_membership = session.scalar(
                select(MembershipRow).where(
                    MembershipRow.hospital_id == hospital_id,
                    MembershipRow.user_id == doctor_id,
                    MembershipRow.status == "active",
                )
            )
            if doctor_membership is None or doctor_membership.role not in STAFF_ROLES:
                raise StageError("tenant", "doctor_not_found",
                                 "assigned doctor must be an active staff member of this hospital", 404)

        alphabet = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
        code = None
        for _ in range(15):
            token = "".join(secrets.choice(alphabet) for _ in range(6))
            candidate = f"CT-{token}"
            if session.scalar(select(HospitalLinkCodeRow).where(HospitalLinkCodeRow.code == candidate)) is None:
                code = candidate
                break
        if code is None:
            code = f"CT-{uuid.uuid4().hex[:8].upper()}"

        row = HospitalLinkCodeRow(
            id=str(uuid.uuid4()),
            code=code,
            hospital_id=hospital_id,
            created_by_user_id=principal.user_id if principal.is_user else None,
            doctor_id=doctor_id,
            max_uses=max_uses if max_uses and max_uses > 0 else None,
            use_count=0,
            expires_at=expires_at,
            created_at=now,
        )
        session.add(row)
        session.flush()
        out = _link_code_dict(row)

    _audit(principal, hospital_id=hospital_id, patient_id=None,
           action="link_code_create", resource=f"hospital:{hospital_id}:code:{code}",
           payload={"code": code, "doctor_id": doctor_id, "max_uses": max_uses})
    return out


def list_link_codes(principal: Principal, hospital_id: str) -> List[Dict[str, Any]]:
    require_hospital_access(principal, hospital_id, allowed_roles=STAFF_ROLES)
    ensure_identity_schema()
    with session_scope() as session:
        rows = session.scalars(
            select(HospitalLinkCodeRow)
            .where(HospitalLinkCodeRow.hospital_id == hospital_id)
            .order_by(HospitalLinkCodeRow.created_at.desc())
        ).all()
        return [_link_code_dict(row) for row in rows]


def revoke_link_code(principal: Principal, hospital_id: str, code_id: str) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id, allowed_roles=STAFF_ROLES)
    ensure_identity_schema()
    now = _now()
    with session_scope() as session:
        row = session.get(HospitalLinkCodeRow, code_id)
        if row is None or row.hospital_id != hospital_id:
            raise StageError("tenant", "code_not_found", "link code not found", 404)
        row.revoked_at = now
        out = _link_code_dict(row)

    _audit(principal, hospital_id=hospital_id, patient_id=None,
           action="link_code_revoke", resource=f"link_code:{code_id}")
    return out


def claim_link_code(principal: Principal, code_str: str) -> Dict[str, Any]:
    ensure_identity_schema()
    if not (principal.is_user or principal.is_dev):
        raise StageError("auth", "forbidden", "user authentication required to link hospital", 401)

    code_clean = str(code_str or "").strip().upper()
    now = _now()
    with session_scope() as session:
        code_row = session.scalar(
            select(HospitalLinkCodeRow).where(HospitalLinkCodeRow.code == code_clean)
        )
        if code_row is None:
            raise StageError("tenant", "invalid_code", "link code is invalid or does not exist", 404)
        if code_row.revoked_at is not None:
            raise StageError("tenant", "code_revoked", "link code has been revoked", 410)
        if code_row.expires_at <= now:
            raise StageError("tenant", "code_expired", "link code has expired", 410)
        if code_row.max_uses and code_row.use_count >= code_row.max_uses:
            raise StageError("tenant", "code_exhausted", "link code has already reached its maximum uses", 410)

        hospital_id = code_row.hospital_id
        hospital = session.get(HospitalRow, hospital_id)
        if hospital is None or hospital.deleted_at is not None or hospital.status != "active":
            raise StageError("tenant", "hospital_unavailable", "hospital is not active", 400)

        user_id = principal.user_id
        patient = session.get(PatientRow, user_id)
        if patient is None:
            grant = session.scalar(
                select(PatientAccessGrantRow).where(
                    PatientAccessGrantRow.grantee_user_id == user_id,
                    PatientAccessGrantRow.status == "active",
                )
            )
            if grant:
                patient = session.get(PatientRow, grant.patient_id)

        if patient is None:
            patient = PatientRow(
                patient_id=user_id,
                hospital_id=hospital_id,
                assigned_doctor_id=code_row.doctor_id,
                full_name=principal.full_name or "Patient",
                records={}, priors={}, observations=[],
                twin_static={}, twin_rule_derived={}, twin_context={},
                consent_status="granted",
                retention_policy="derived_only",
                created_at=now, updated_at=now,
            )
            session.add(patient)

            grant = PatientAccessGrantRow(
                id=str(uuid.uuid4()),
                patient_id=user_id,
                grantee_user_id=user_id,
                granted_by_user_id=user_id,
                scope="full",
                status="active",
                created_at=now, updated_at=now,
            )
            session.add(grant)
        else:
            patient.hospital_id = hospital_id
            if code_row.doctor_id:
                patient.assigned_doctor_id = code_row.doctor_id
            patient.updated_at = now

        membership = session.scalar(
            select(MembershipRow).where(
                MembershipRow.hospital_id == hospital_id,
                MembershipRow.user_id == user_id,
            )
        )
        if membership is None:
            membership = MembershipRow(
                id=str(uuid.uuid4()),
                hospital_id=hospital_id,
                user_id=user_id,
                role="patient",
                status="active",
                created_at=now, updated_at=now,
            )
            session.add(membership)
        elif membership.status != "active":
            membership.status = "active"
            membership.updated_at = now

        code_row.use_count += 1
        session.flush()

        patient_id = patient.patient_id
        assigned_doctor_id = patient.assigned_doctor_id

    _audit(principal, hospital_id=hospital_id, patient_id=patient_id,
           action="patient_link_hospital", resource=f"patient:{patient_id}",
           payload={"code": code_clean, "hospital_id": hospital_id, "assigned_doctor_id": assigned_doctor_id})

    return {
        "status": "linked",
        "patient_id": patient_id,
        "hospital_id": hospital_id,
        "assigned_doctor_id": assigned_doctor_id,
        "message": "Successfully linked to hospital profile",
    }


def assign_patient_doctor(principal: Principal, patient_id: str,
                          doctor_id: Optional[str]) -> Dict[str, Any]:
    from app.security.rbac import require_patient_access
    patient_row = require_patient_access(principal, patient_id, scope="write")
    hospital_id = patient_row.hospital_id
    if not hospital_id:
        raise StageError("patient", "no_hospital", "patient is not linked to any hospital", 400)

    require_hospital_access(principal, hospital_id, allowed_roles=STAFF_ROLES)
    ensure_identity_schema()
    now = _now()
    with session_scope() as session:
        patient = session.get(PatientRow, patient_id)
        if patient is None or patient.deleted_at is not None:
            raise StageError("patient", "patient_not_found", "patient not found", 404)

        if doctor_id:
            membership = session.scalar(
                select(MembershipRow).where(
                    MembershipRow.hospital_id == hospital_id,
                    MembershipRow.user_id == doctor_id,
                    MembershipRow.status == "active",
                )
            )
            if membership is None or membership.role not in STAFF_ROLES:
                raise StageError("tenant", "doctor_not_found",
                                 "assigned doctor must be an active clinician or admin in this hospital", 404)

        patient.assigned_doctor_id = doctor_id
        patient.updated_at = now
        session.flush()
        out = _patient_dict(patient)

    _audit(principal, hospital_id=hospital_id, patient_id=patient_id,
           action="patient_assign_doctor", resource=f"patient:{patient_id}",
           payload={"assigned_doctor_id": doctor_id})
    return out


def _latest_sensor(observations: List[Dict[str, Any]], now: float) -> Optional[Dict[str, Any]]:
    """A delayed sync must not displace the current reading on the board."""
    return max(
        (obs for obs in observations
         if not obs.get("historical") and obs.get("processing_status") == "processed"
         and 0 < (obs.get("capture_start_us") or 0) <= now * 1e6),
        key=lambda obs: obs["capture_start_us"], default=None)


def hospital_triage(principal: Principal, hospital_id: str, *,
                    doctor_id: Optional[str] = None,
                    assigned_to_me: bool = False,
                    risk_category: Optional[str] = None,
                    alert_only: bool = False,
                    limit: int = 50, offset: int = 0) -> Dict[str, Any]:
    require_hospital_access(principal, hospital_id, allowed_roles=STAFF_ROLES)
    ensure_identity_schema()
    from app.store import store
    from ehr.clinical_scores import bp_category, mean_arterial_pressure
    from twin.care import care_plan, day

    now = _now()
    target_doctor_id = principal.user_id if assigned_to_me and principal.is_user else doctor_id
    requested_category = (risk_category or "").strip().casefold()

    with session_scope() as session:
        query = select(PatientRow).where(
            PatientRow.hospital_id == hospital_id,
            PatientRow.deleted_at.is_(None),
        )
        if target_doctor_id:
            query = query.where(PatientRow.assigned_doctor_id == target_doctor_id)

        all_patients = session.scalars(query.order_by(PatientRow.created_at.desc())).all()

        doctor_ids = {p.assigned_doctor_id for p in all_patients if p.assigned_doctor_id}
        doctor_names = {}
        if doctor_ids:
            docs = session.scalars(select(UserRow).where(UserRow.id.in_(doctor_ids))).all()
            for doc in docs:
                doctor_names[doc.id] = doc.full_name or doc.email

        triage_items: List[Dict[str, Any]] = []
        counts = {
            "crisis": 0,
            "stage_2": 0,
            "stage_1": 0,
            "elevated": 0,
            "normal": 0,
            "unknown": 0,
            "emergency_alert": 0,
        }

        for p in all_patients:
            # Use the same acquisition-time and source rules as the care view.
            # A model-only chart can show an estimate but never a BP category.
            records = list((p.records or {}).values()) or store.list_records(p.patient_id, limit=1000)
            records = [r for r in records if isinstance(r, dict)
                       and r.get("patient_id", p.patient_id) == p.patient_id]
            plan = care_plan(records, [], now)
            cuff = max((r for r in records if r.get("status") == "validated"
                        and (r.get("care_context") or {}).get("bp_source") == "clinic_cuff"
                        and isinstance(r.get("measurement_timestamp"), (int, float))
                        and 0 < r["measurement_timestamp"] <= now),
                       key=lambda r: r["measurement_timestamp"], default=None)
            observations = p.observations or []
            if not observations and not settings.database_url:
                observations = store.list_observations(p.patient_id)
            sensor = _latest_sensor(observations, now)
            category = "Unknown"
            clinic_reading = None
            source = None
            sbp = dbp = hr = map_val = obs_time = None
            if cuff:
                values = cuff["static"]
                sbp, dbp, hr = values["sbp"], values["dbp"], values.get("heart_rate")
                obs_time = cuff["measurement_timestamp"]
                source = "clinic_cuff"
                category = bp_category(sbp, dbp)
                map_val = mean_arterial_pressure(sbp, dbp)
                clinic_reading = {"measurement_timestamp": obs_time, "sbp": sbp,
                                  "dbp": dbp, "heart_rate": hr}

            # Display a newer capture as an estimate. Category and clinical
            # alerts continue to use the measured cuff values above.
            if (sensor and sensor.get("plausible") and sensor.get("pressures")
                    and sensor["capture_start_us"] / 1e6 > (obs_time or 0)):
                pressure = sensor["pressures"]
                sbp, dbp, map_val = pressure["SBP"], pressure["DBP"], pressure.get("MAP")
                hr = sensor.get("hr_bpm")
                obs_time = sensor["capture_start_us"] / 1e6
                source = "research_estimate"
            elif not cuff and not sensor:
                # Older charts may have a report without a stored capture.
                report = p.last_report or store.get_report(p.patient_id) or {}
                if report.get("pressure"):
                    pressure = report["pressure"]
                    sbp, dbp = (pressure.get(k, {}).get("value") for k in ("SBP", "DBP"))
                    map_val = pressure.get("MAP", {}).get("value")
                    hr = (report.get("theta") or {}).get("HR", {}).get("value")
                    obs_time = report.get("generated_from_timestamp")
                    source = "research_estimate"

            cat_lower = category.lower()
            if "crisis" in cat_lower:
                cat_key = "crisis"
                cat_label = "Crisis"
            elif "stage 2" in cat_lower:
                cat_key = "stage_2"
                cat_label = "Stage 2"
            elif "stage 1" in cat_lower:
                cat_key = "stage_1"
                cat_label = "Stage 1"
            elif "elevated" in cat_lower:
                cat_key = "elevated"
                cat_label = "Elevated"
            elif "normal" in cat_lower:
                cat_key = "normal"
                cat_label = "Normal"
            else:
                cat_key = "unknown"
                cat_label = "Unknown"

            counts[cat_key] += 1

            alerts: List[str] = []
            has_emergency = plan["review"] in ("emergency_symptoms", "urgent_cuff_review")
            if has_emergency or plan["review"] == "low_cuff_review":
                alerts.append(plan["next_action"])
            if source == "research_estimate":
                alerts.append("Unconfirmed estimate. Check with a validated cuff.")
            if clinic_reading and day(clinic_reading["measurement_timestamp"]) == day(now):
                cuff_hr = clinic_reading["heart_rate"]
                if cuff_hr is not None and (cuff_hr > 120 or cuff_hr < 45):
                    alerts.append(f"Review recorded heart rate ({int(cuff_hr)} bpm) with a clinician.")
                    has_emergency = True

            days_since = None
            if obs_time is not None:
                days_since = round((now - float(obs_time)) / 86400.0, 1)
                if days_since > 14.0:
                    alerts.append(f"Stale Vitals: No readings recorded in {days_since} days")
            else:
                alerts.append("No vitals recorded yet")

            if has_emergency:
                counts["emergency_alert"] += 1

            if requested_category and requested_category not in (
                    cat_key, cat_label.casefold(), category.casefold()):
                continue
            if alert_only and not has_emergency:
                continue

            triage_items.append({
                "patient_id": p.patient_id,
                "hospital_id": p.hospital_id,
                "full_name": p.full_name,
                "external_id": p.external_id,
                "assigned_doctor_id": p.assigned_doctor_id,
                "assigned_doctor_name": doctor_names.get(p.assigned_doctor_id),
                "risk_category": cat_label,
                "latest_clinic_cuff": clinic_reading,
                "latest_recorded_bp": plan["latest_recorded_bp"],
                "reading_source": source,
                "review": plan["review"],
                "next_action": plan["next_action"],
                "has_emergency_alert": has_emergency,
                "alert_reasons": alerts,
                "latest_sbp": float(sbp) if sbp is not None else None,
                "latest_dbp": float(dbp) if dbp is not None else None,
                "latest_hr": float(hr) if hr is not None else None,
                "latest_map": float(map_val) if map_val is not None else None,
                "last_observation_time": float(obs_time) if obs_time is not None else None,
                "days_since_last_reading": days_since,
                "created_at": p.created_at,
            })

    priority_order = {"Crisis": 0, "Stage 2": 1, "Stage 1": 2, "Elevated": 3, "Normal": 4, "Unknown": 5}
    triage_items.sort(key=lambda x: (not x["has_emergency_alert"], priority_order.get(x["risk_category"], 9), -(x["last_observation_time"] or 0)))

    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    paginated = triage_items[offset:offset + limit]

    return {
        "hospital_id": hospital_id,
        "total_patients": len(all_patients),
        "crisis_count": counts["crisis"],
        "stage_2_count": counts["stage_2"],
        "stage_1_count": counts["stage_1"],
        "elevated_count": counts["elevated"],
        "normal_count": counts["normal"],
        "unknown_count": counts["unknown"],
        "emergency_alert_count": counts["emergency_alert"],
        "patients": paginated,
        "count": len(triage_items),
    }

