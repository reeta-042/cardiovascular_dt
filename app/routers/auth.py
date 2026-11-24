"""Authentication and session endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Request

from app.auth_models import (
    LoginRequest,
    LogoutRequest,
    PasswordResetConfirm,
    PasswordResetRequest,
    PasswordResetRequestResponse,
    RefreshRequest,
    RegisterRequest,
    SessionListResponse,
    SessionResponse,
    TokenResponse,
)
from app.security.principal import Principal, require_user_principal
from app.security.rate_limit import enforce_auth_rate_limit
from app.services import identity

router = APIRouter(prefix="/auth", tags=["auth"])


def _ip(request: Request) -> Optional[str]:
    if request.client is None:
        return None
    return request.client.host


def _ua(request: Request) -> Optional[str]:
    return request.headers.get("user-agent")


@router.post("/register", response_model=TokenResponse, status_code=201)
def register(payload: RegisterRequest, request: Request):
    ip = _ip(request)
    enforce_auth_rate_limit(f"register:{ip or 'unknown'}")
    return identity.register_user(
        email=str(payload.email),
        password=payload.password,
        full_name=payload.full_name,
        account_type=payload.account_type,
        hospital_name=payload.hospital_name,
        device_metadata=payload.device_metadata,
        ip_address=ip,
        user_agent=_ua(request),
    )


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, request: Request):
    ip = _ip(request)
    enforce_auth_rate_limit(f"login-ip:{ip or 'unknown'}")
    enforce_auth_rate_limit(
        f"login-account:{identity.normalize_email(str(payload.email))}")
    return identity.login(
        email=str(payload.email),
        password=payload.password,
        device_metadata=payload.device_metadata,
        ip_address=ip,
        user_agent=_ua(request),
    )


@router.post("/refresh", response_model=TokenResponse)
def refresh(payload: RefreshRequest, request: Request):
    enforce_auth_rate_limit(f"refresh:{_ip(request) or 'unknown'}")
    return identity.refresh_session(
        refresh_token=payload.refresh_token,
        device_metadata=payload.device_metadata,
        ip_address=_ip(request),
        user_agent=_ua(request),
    )


@router.post("/logout")
def logout(payload: LogoutRequest):
    return identity.logout(refresh_token=payload.refresh_token)


@router.post("/password/reset/request",
             response_model=PasswordResetRequestResponse)
def password_reset_request(payload: PasswordResetRequest, request: Request):
    enforce_auth_rate_limit(
        f"reset-request:{identity.normalize_email(str(payload.email))}")
    return identity.request_password_reset(str(payload.email))


@router.post("/password/reset/confirm")
def password_reset_confirm(payload: PasswordResetConfirm):
    enforce_auth_rate_limit(f"reset-confirm:{payload.token[:16]}")
    return identity.confirm_password_reset(
        token=payload.token, new_password=payload.new_password)


@router.get("/sessions", response_model=SessionListResponse)
def sessions(principal: Principal = Depends(require_user_principal)):
    return {"sessions": identity.list_sessions(principal.user_id)}


@router.delete("/sessions/{session_id}", response_model=SessionResponse)
def delete_session(session_id: str,
                   principal: Principal = Depends(require_user_principal)):
    identity.revoke_session(principal.user_id, session_id)
    entries = identity.list_sessions(principal.user_id)
    for entry in entries:
        if entry["id"] == session_id:
            return entry
    return {
        "id": session_id,
        "family_id": "",
        "issued_at": 0.0,
        "expires_at": 0.0,
        "revoked_at": None,
        "ip_address": None,
        "user_agent": None,
        "device_metadata": {},
        "active": False,
    }
