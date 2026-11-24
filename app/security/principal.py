"""Single principal dependency exposing identity, memberships, and roles."""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Optional, Tuple

from fastapi import Depends, Header

from app.db import session_scope
from app.errors import StageError
from app.persistence_models import MembershipRow, RefreshSessionRow, UserRow
from app.security.tokens import decode_access_token
from app.services.identity import ensure_identity_schema
from deployment.config import settings


@dataclass(frozen=True)
class Principal:
    user_id: str
    email: Optional[str]
    full_name: Optional[str]
    account_type: str
    status: str
    auth_method: str
    session_id: Optional[str]
    hospital_id: Optional[str]
    memberships: Tuple[Dict[str, Any], ...]
    roles: FrozenSet[str]

    @property
    def is_service(self) -> bool:
        return self.auth_method == "api_key" or self.account_type == "service"

    @property
    def is_dev(self) -> bool:
        return self.auth_method == "dev"

    @property
    def is_user(self) -> bool:
        return self.auth_method == "bearer" and self.account_type in (
            "staff", "patient")

    @property
    def hospital_ids(self) -> Tuple[str, ...]:
        return tuple(m["hospital_id"] for m in self.memberships)

    def has_role(self, *roles: str) -> bool:
        return bool(self.roles.intersection(roles))

    def membership(self, hospital_id: str) -> Optional[Dict[str, Any]]:
        for item in self.memberships:
            if item["hospital_id"] == hospital_id:
                return item
        return None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "email": self.email,
            "full_name": self.full_name,
            "account_type": self.account_type,
            "status": self.status,
            "auth_method": self.auth_method,
            "session_id": self.session_id,
            "hospital_id": self.hospital_id,
            "memberships": list(self.memberships),
            "roles": sorted(self.roles),
        }


def _memberships(session, user_id: str) -> Tuple[Dict[str, Any], ...]:
    rows = session.query(MembershipRow).filter(
        MembershipRow.user_id == user_id,
        MembershipRow.status == "active",
    ).order_by(MembershipRow.created_at.asc()).all()
    return tuple({
        "hospital_id": row.hospital_id,
        "role": row.role,
        "status": row.status,
    } for row in rows)


def _claims_principal(claims: Dict[str, Any]) -> Principal:
    ensure_identity_schema()
    user_id = str(claims.get("sub") or "")
    session_id = claims.get("sid")
    now = time.time()
    with session_scope() as session:
        user = session.get(UserRow, user_id)
        if user is None or user.deleted_at is not None or user.status != "active":
            raise StageError("auth", "account_disabled",
                             "account is not active", 401)
        session_row = (session.get(RefreshSessionRow, session_id)
                       if session_id else None)
        if (session_row is None or session_row.user_id != user.id
                or session_row.revoked_at is not None
                or session_row.expires_at <= now):
            raise StageError("auth", "session_revoked",
                             "session is revoked or expired", 401)
        if int(claims.get("ver", -1)) != int(user.session_version or 0):
            raise StageError("auth", "session_revoked",
                             "session version is stale", 401)
        memberships = _memberships(session, user.id)
        member_ids = {m["hospital_id"] for m in memberships}
        requested_hospital = claims.get("hid")
        hospital_id = (requested_hospital if requested_hospital in member_ids
                       else (memberships[0]["hospital_id"] if memberships
                             else None))
        roles = {m["role"] for m in memberships}
        if user.account_type == "patient":
            roles.add("patient")
        return Principal(
            user_id=user.id,
            email=user.email,
            full_name=user.full_name,
            account_type=user.account_type,
            status=user.status,
            auth_method="bearer",
            session_id=session_id,
            hospital_id=hospital_id,
            memberships=memberships,
            roles=frozenset(roles),
        )


def get_principal(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
) -> Principal:
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise StageError("auth", "invalid_authorization",
                             "Authorization must be a Bearer token", 401)
        claims = decode_access_token(token.strip())
        return _claims_principal(claims)

    if x_api_key:
        expected = settings.api_key
        if not expected or not secrets.compare_digest(
                x_api_key.encode(), expected.encode()):
            raise StageError("auth", "invalid_api_key",
                             "missing or invalid X-API-Key", 401)
        return Principal(
            user_id="service",
            email=None,
            full_name=None,
            account_type="service",
            status="active",
            auth_method="api_key",
            session_id=None,
            hospital_id=None,
            memberships=(),
            roles=frozenset({"service"}),
        )

    if (not settings.auth_required and not settings.api_key
            and not settings.jwt_secret_configured):
        return Principal(
            user_id="dev-local",
            email=None,
            full_name=None,
            account_type="service",
            status="active",
            auth_method="dev",
            session_id=None,
            hospital_id=None,
            memberships=(),
            roles=frozenset({"service"}),
        )

    raise StageError("auth", "authentication_required",
                     "authentication is required", 401)


def require_user_principal(
    principal: Principal = Depends(get_principal),
) -> Principal:
    if not principal.is_user:
        raise StageError("auth", "user_identity_required",
                         "this endpoint requires a user session", 401)
    return principal


def require_service_principal(
    principal: Principal = Depends(get_principal),
) -> Principal:
    if not (principal.is_service or principal.is_dev):
        raise StageError("auth", "service_identity_required",
                         "this endpoint requires a service credential", 403)
    return principal
