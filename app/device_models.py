"""Device and edge-sync contracts."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class DeviceRegister(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Optional[str] = Field(default=None, max_length=200)
    model: Optional[str] = Field(default=None, max_length=100)
    firmware: Optional[str] = Field(default=None, max_length=100)
    patient_id: Optional[str] = Field(default=None, max_length=255)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DeviceUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Optional[str] = Field(default=None, max_length=200)
    model: Optional[str] = Field(default=None, max_length=100)
    firmware: Optional[str] = Field(default=None, max_length=100)
    patient_id: Optional[str] = Field(default=None, max_length=255)
    status: Optional[Literal["active", "inactive", "maintenance"]] = None


class DevicePair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(min_length=1, max_length=255)


class DeviceResponse(BaseModel):
    device_id: str
    hospital_id: str
    patient_id: Optional[str] = None
    label: Optional[str] = None
    firmware: Optional[str] = None
    model: Optional[str] = None
    status: str
    paired_at: Optional[float] = None
    revoked_at: Optional[float] = None
    last_seen_at: Optional[float] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[float] = None
    updated_at: Optional[float] = None
