"""User identity, sessions, password reset, and hospital membership service.

All writes use the shared SQLAlchemy transaction boundary. Passwords are
Argon2id hashes; refresh tokens are stored only as SHA-256 hashes.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import inspect, select, text, update

from app.db import Base, configure, get_engine, get_session_factory, session_scope
from app.errors import StageError
from app.persistence_models import (
    HospitalRow,
    MembershipRow,
    PasswordResetTokenRow,
    RefreshSessionRow,
    UserRow,
)
from app.security.passwords import (
    dummy_verify,
    hash_password,
    needs_rehash,
    verify_password,
)
from app.security.tokens import (
    create_access_token,
    hash_refresh_token,
    new_refresh_token,
    refresh_ttl_seconds,
)
from deployment.config import settings


def _ensure_incremental_columns(engine) -> None:
    """Backfill migration-0007 columns on pre-existing dev/SQLite databases."""
    additions = {
        "patients": (
            ("phone_number", "VARCHAR(32)"),
            ("preferred_channel", "VARCHAR(16) NOT NULL DEFAULT 'sms'"),
            ("push_token", "VARCHAR(255)"),
        ),
        "assistant_scenarios": (
            ("accepted_recommendations", "JSON NOT NULL DEFAULT '[]'"),
        ),
    }
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table, cols in additions.items():
            if table not in existing_tables:
                continue
            present = {col["name"] for col in inspector.get_columns(table)}
            for name, col_sql in cols:
                if name not in present:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {col_sql}"))


def configure_identity_database(url: Optional[str] = None) -> None:
    """Configure the shared relational engine (tests/deployment helper)."""
    database_url = url or settings.database_url or "sqlite:///:memory:"
    configure(database_url)
    engine = get_engine()
    Base.metadata.create_all(engine)
    _ensure_incremental_columns(engine)


def ensure_identity_schema() -> None:
    try:
        get_session_factory()
    except RuntimeError:
        configure_identity_database()
        return
    engine = get_engine()
    Base.metadata.create_all(engine)
    _ensure_incremental_columns(engine)


def normalize_email(email: str) -> str:
    return str(email).strip().lower()


def _validate_password(password: str) -> None:
    if len(password) < settings.password_min_length:
        raise StageError(
            "auth", "weak_password",
            f"password must be at least {settings.password_min_length} characters",
            422)
    if len(password) > 256:
        raise StageError("auth", "weak_password",
                         "password must be at most 256 characters", 422)
    if not any(c.isalpha() for c in password) or not any(c.isdigit()
                                                        for c in password):
        raise StageError("auth", "weak_password",
                         "password must contain a letter and a digit", 422)


def _memberships(session, user_id: str) -> List[Dict[str, Any]]:
    rows = session.scalars(
        select(MembershipRow).where(
            MembershipRow.user_id == user_id,
            MembershipRow.status == "active",
        ).order_by(MembershipRow.created_at.asc())).all()
    hospitals = {
        row.id: row for row in session.scalars(
            select(HospitalRow).where(
                HospitalRow.id.in_([m.hospital_id for m in rows]))).all()
    } if rows else {}
    return [{
        "hospital_id": row.hospital_id,
        "hospital_name": getattr(hospitals.get(row.hospital_id), "name", None),
        "role": row.role,
        "status": row.status,
    } for row in rows]


def _roles_for(user: UserRow, memberships: List[Dict[str, Any]]) -> List[str]:
    roles = {m["role"] for m in memberships}
    if user.account_type == "patient":
        roles.add("patient")
    return sorted(roles)


def _user_dict(row: UserRow, session) -> Dict[str, Any]:
    memberships = _memberships(session, row.id)
    return {
        "id": row.id,
        "email": row.email,
        "full_name": row.full_name,
        "account_type": row.account_type,
        "status": row.status,
        "email_verified": bool(row.email_verified),
        "mfa_enabled": bool(row.mfa_enabled),
        "memberships": memberships,
        "roles": _roles_for(row, memberships),
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "last_login_at": row.last_login_at,
    }


def _new_session(session, user: UserRow, *, family_id: Optional[str],
                 device_metadata: Optional[Dict[str, Any]],
                 ip_address: Optional[str], user_agent: Optional[str]
                 ) -> Tuple[RefreshSessionRow, str]:
    now = time.time()
    token = new_refresh_token()
    row = RefreshSessionRow(
        id=str(uuid.uuid4()),
        user_id=user.id,
        family_id=family_id or str(uuid.uuid4()),
        token_hash=hash_refresh_token(token),
        session_version=int(user.session_version or 0),
        issued_at=now,
        expires_at=now + refresh_ttl_seconds(),
        device_metadata=device_metadata or {},
        ip_address=ip_address,
        user_agent=(user_agent or "")[:512] or None,
        last_used_at=now,
    )
    session.add(row)
    session.flush()
    return row, token


def _token_response(user: UserRow, session_row: RefreshSessionRow,
                    refresh_token: str, session) -> Dict[str, Any]:
    memberships = _memberships(session, user.id)
    roles = _roles_for(user, memberships)
    hospital_id = memberships[0]["hospital_id"] if memberships else None
    access_token, expires_in = create_access_token(
        user_id=user.id,
        session_id=session_row.id,
        hospital_id=hospital_id,
        roles=roles,
        session_version=int(user.session_version or 0),
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "refresh_token": refresh_token,
        "user": _user_dict(user, session),
    }


def register_user(*, email: str, password: str, full_name: Optional[str] = None,
                  account_type: str = "staff",
                  hospital_name: Optional[str] = None,
                  device_metadata: Optional[Dict[str, Any]] = None,
                  ip_address: Optional[str] = None,
                  user_agent: Optional[str] = None) -> Dict[str, Any]:
    ensure_identity_schema()
    if account_type not in ("staff", "patient"):
        raise StageError("auth", "invalid_account_type",
                         "account_type must be staff or patient", 422)
    if account_type == "patient" and hospital_name:
        raise StageError(
            "auth", "patient_cannot_create_hospital",
            "patient accounts cannot create a hospital; register as staff or "
            "ask an administrator to link the patient record", 422)
    _validate_password(password)
    normalized = normalize_email(email)
    with session_scope() as session:
        existing = session.scalar(
            select(UserRow).where(UserRow.email_normalized == normalized))
        if existing is not None:
            raise StageError("auth", "email_unavailable",
                             "that email address cannot be registered", 409)
        now = time.time()
        user = UserRow(
            id=str(uuid.uuid4()),
            email=str(email).strip(),
            email_normalized=normalized,
            password_hash=hash_password(password),
            full_name=(full_name or "").strip() or None,
            account_type=account_type,
            status="active",
            email_verified=False,
            mfa_enabled=False,
            session_version=0,
            created_at=now,
            updated_at=now,
        )
        session.add(user)
        session.flush()
        if hospital_name:
            hospital = HospitalRow(
                id=str(uuid.uuid4()),
                name=str(hospital_name).strip()[:200],
                status="active",
                settings={},
                created_at=now,
                updated_at=now,
            )
            session.add(hospital)
            session.flush()
            session.add(MembershipRow(
                id=str(uuid.uuid4()),
                hospital_id=hospital.id,
                user_id=user.id,
                role="hospital_admin",
                status="active",
                created_at=now,
                updated_at=now,
            ))
            session.flush()
        session_row, refresh_token = _new_session(
            session, user, family_id=None, device_metadata=device_metadata,
            ip_address=ip_address, user_agent=user_agent)
        return _token_response(user, session_row, refresh_token, session)


def login(*, email: str, password: str,
          device_metadata: Optional[Dict[str, Any]] = None,
          ip_address: Optional[str] = None,
          user_agent: Optional[str] = None) -> Dict[str, Any]:
    ensure_identity_schema()
    normalized = normalize_email(email)
    with session_scope() as session:
        user = session.scalar(
            select(UserRow).where(UserRow.email_normalized == normalized))
        if user is None or user.deleted_at is not None:
            dummy_verify(password)
            raise StageError("auth", "invalid_credentials",
                             "email or password is incorrect", 401)
        if not verify_password(user.password_hash, password):
            raise StageError("auth", "invalid_credentials",
                             "email or password is incorrect", 401)
        if user.status != "active":
            raise StageError("auth", "account_disabled",
                             "this account is not active", 403)
        now = time.time()
        if needs_rehash(user.password_hash):
            user.password_hash = hash_password(password)
        user.last_login_at = now
        user.updated_at = now
        session_row, refresh_token = _new_session(
            session, user, family_id=None, device_metadata=device_metadata,
            ip_address=ip_address, user_agent=user_agent)
        return _token_response(user, session_row, refresh_token, session)


def refresh_session(*, refresh_token: str,
                    device_metadata: Optional[Dict[str, Any]] = None,
                    ip_address: Optional[str] = None,
                    user_agent: Optional[str] = None) -> Dict[str, Any]:
    ensure_identity_schema()
    token_hash = hash_refresh_token(refresh_token)
    now = time.time()
    with session_scope() as session:
        row = session.scalar(
            select(RefreshSessionRow).where(
                RefreshSessionRow.token_hash == token_hash))
        if row is None:
            raise StageError("auth", "invalid_refresh_token",
                             "refresh token is invalid", 401)
        if row.revoked_at is not None:
            session.execute(
                update(RefreshSessionRow)
                .where(RefreshSessionRow.family_id == row.family_id)
                .values(revoked_at=now))
            # Persist the family revocation before the StageError rolls back
            # the current transaction.
            session.commit()
            raise StageError("auth", "token_reuse_detected",
                             "refresh token reuse detected; session revoked", 401)
        if row.expires_at <= now:
            row.revoked_at = now
            session.commit()
            raise StageError("auth", "refresh_expired",
                             "refresh token has expired", 401)
        user = session.get(UserRow, row.user_id)
        if (user is None or user.deleted_at is not None
                or user.status != "active"):
            raise StageError("auth", "account_disabled",
                             "this account is not active", 403)
        if int(row.session_version) != int(user.session_version or 0):
            row.revoked_at = now
            session.commit()
            raise StageError("auth", "session_revoked",
                             "session has been revoked", 401)
        row.revoked_at = now
        row.last_used_at = now
        new_row, new_token = _new_session(
            session, user, family_id=row.family_id,
            device_metadata=device_metadata,
            ip_address=ip_address, user_agent=user_agent)
        row.replaced_by = new_row.id
        return _token_response(user, new_row, new_token, session)


def logout(*, refresh_token: str) -> Dict[str, Any]:
    ensure_identity_schema()
    token_hash = hash_refresh_token(refresh_token)
    now = time.time()
    with session_scope() as session:
        row = session.scalar(
            select(RefreshSessionRow).where(
                RefreshSessionRow.token_hash == token_hash))
        if row is not None:
            session.execute(
                update(RefreshSessionRow)
                .where(RefreshSessionRow.family_id == row.family_id)
                .values(revoked_at=now))
    return {"status": "logged_out"}


def revoke_all_sessions(user_id: str) -> None:
    ensure_identity_schema()
    now = time.time()
    with session_scope() as session:
        user = session.get(UserRow, user_id)
        if user is None:
            return
        user.session_version = int(user.session_version or 0) + 1
        user.updated_at = now
        session.execute(
            update(RefreshSessionRow)
            .where(RefreshSessionRow.user_id == user_id,
                   RefreshSessionRow.revoked_at.is_(None))
            .values(revoked_at=now))


def list_sessions(user_id: str) -> List[Dict[str, Any]]:
    ensure_identity_schema()
    with session_scope() as session:
        rows = session.scalars(
            select(RefreshSessionRow)
            .where(RefreshSessionRow.user_id == user_id)
            .order_by(RefreshSessionRow.issued_at.desc())).all()
        return [{
            "id": row.id,
            "family_id": row.family_id,
            "issued_at": row.issued_at,
            "expires_at": row.expires_at,
            "revoked_at": row.revoked_at,
            "ip_address": row.ip_address,
            "user_agent": row.user_agent,
            "device_metadata": row.device_metadata or {},
            "active": row.revoked_at is None and row.expires_at > time.time(),
        } for row in rows]


def revoke_session(user_id: str, session_id: str) -> Dict[str, Any]:
    ensure_identity_schema()
    now = time.time()
    with session_scope() as session:
        row = session.get(RefreshSessionRow, session_id)
        if row is None or row.user_id != user_id:
            raise StageError("auth", "session_not_found",
                             "session not found", 404)
        row.revoked_at = row.revoked_at or now
        return {"status": "revoked", "session_id": session_id}


def request_password_reset(email: str) -> Dict[str, Any]:
    ensure_identity_schema()
    normalized = normalize_email(email)
    token: Optional[str] = None
    with session_scope() as session:
        user = session.scalar(
            select(UserRow).where(UserRow.email_normalized == normalized))
        if user is not None and user.deleted_at is None and user.status == "active":
            raw = new_refresh_token()
            now = time.time()
            session.add(PasswordResetTokenRow(
                id=str(uuid.uuid4()),
                user_id=user.id,
                token_hash=hash_refresh_token(raw),
                created_at=now,
                expires_at=now + settings.password_reset_ttl_s,
            ))
            if settings.expose_reset_token:
                token = raw
    response: Dict[str, Any] = {
        "message": "If that address exists, a reset link has been issued."}
    if token is not None:
        response["reset_token"] = token
        response["warning"] = "development-only token exposure"
    return response


def confirm_password_reset(*, token: str, new_password: str) -> Dict[str, Any]:
    ensure_identity_schema()
    _validate_password(new_password)
    token_hash = hash_refresh_token(token)
    now = time.time()
    with session_scope() as session:
        row = session.scalar(
            select(PasswordResetTokenRow).where(
                PasswordResetTokenRow.token_hash == token_hash))
        if row is None or row.used_at is not None or row.expires_at <= now:
            raise StageError("auth", "invalid_reset_token",
                             "reset token is invalid or expired", 401)
        user = session.get(UserRow, row.user_id)
        if user is None or user.deleted_at is not None:
            raise StageError("auth", "invalid_reset_token",
                             "reset token is invalid or expired", 401)
        user.password_hash = hash_password(new_password)
        user.session_version = int(user.session_version or 0) + 1
        user.updated_at = now
        row.used_at = now
        session.execute(
            update(RefreshSessionRow)
            .where(RefreshSessionRow.user_id == user.id,
                   RefreshSessionRow.revoked_at.is_(None))
            .values(revoked_at=now))
    return {"status": "password_updated"}


def get_user(user_id: str) -> Dict[str, Any]:
    ensure_identity_schema()
    with session_scope() as session:
        user = session.get(UserRow, user_id)
        if user is None or user.deleted_at is not None:
            raise StageError("auth", "user_not_found", "user not found", 404)
        return _user_dict(user, session)


def update_user(user_id: str, *, full_name: Optional[str] = None) -> Dict[str, Any]:
    ensure_identity_schema()
    with session_scope() as session:
        user = session.get(UserRow, user_id)
        if user is None or user.deleted_at is not None:
            raise StageError("auth", "user_not_found", "user not found", 404)
        if full_name is not None:
            user.full_name = full_name.strip()[:200] or None
        user.updated_at = time.time()
        return _user_dict(user, session)
