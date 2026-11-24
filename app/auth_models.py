"""Pydantic contracts for identity, sessions, and account profile endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(min_length=1, max_length=256)
    full_name: Optional[str] = Field(default=None, max_length=200)
    account_type: Literal["staff", "patient"] = "staff"
    hospital_name: Optional[str] = Field(default=None, max_length=200)
    device_metadata: Dict[str, Any] = Field(default_factory=dict)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(min_length=1, max_length=256)
    device_metadata: Dict[str, Any] = Field(default_factory=dict)


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: str = Field(min_length=1, max_length=512)
    device_metadata: Dict[str, Any] = Field(default_factory=dict)


class LogoutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: str = Field(min_length=1, max_length=512)


class PasswordResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr


class PasswordResetConfirm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str = Field(min_length=1, max_length=512)
    new_password: str = Field(min_length=1, max_length=256)


class UpdateUserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_name: Optional[str] = Field(default=None, max_length=200)


class MembershipResponse(BaseModel):
    hospital_id: str
    hospital_name: Optional[str] = None
    role: str
    status: str


class UserResponse(BaseModel):
    id: str
    email: EmailStr
    full_name: Optional[str] = None
    account_type: str
    status: str
    email_verified: bool
    mfa_enabled: bool
    memberships: List[MembershipResponse] = Field(default_factory=list)
    roles: List[str] = Field(default_factory=list)
    created_at: Optional[float] = None
    updated_at: Optional[float] = None
    last_login_at: Optional[float] = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    refresh_token: str
    user: UserResponse


class SessionResponse(BaseModel):
    id: str
    family_id: str
    issued_at: float
    expires_at: float
    revoked_at: Optional[float] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    device_metadata: Dict[str, Any] = Field(default_factory=dict)
    active: bool


class SessionListResponse(BaseModel):
    sessions: List[SessionResponse]


class PasswordResetRequestResponse(BaseModel):
    message: str
    reset_token: Optional[str] = None
    warning: Optional[str] = None


class MessageResponse(BaseModel):
    status: str
    message: Optional[str] = None
