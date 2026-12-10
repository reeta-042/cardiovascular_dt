"""Follow-up appointment scheduling & SMS/push patient notification endpoints."""

from __future__ import annotations

import hmac
import os
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Header, Query
from pydantic import BaseModel, ConfigDict, Field

from app.errors import StageError
from app.security.principal import Principal, get_principal
from app.security.rbac import STAFF_ROLES
from app.services import notifications
from deployment.config import settings

router = APIRouter(tags=["notifications"])


class AppointmentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scheduled_at: Optional[float] = None
    follow_up_in_days: Optional[float] = Field(default=None, gt=0, le=365)
    reason: Optional[str] = Field(default=None, max_length=300)
    remind_before_hours: float = Field(default=24.0, ge=0, le=720)
    notes: Optional[str] = Field(default=None, max_length=500)
    auto_queue_reminder: bool = True
    channel: Optional[Literal["sms", "push", "both"]] = None


class AppointmentUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Optional[Literal["scheduled", "completed", "missed", "cancelled"]] = None
    scheduled_at: Optional[float] = None
    reason: Optional[str] = Field(default=None, max_length=300)
    notes: Optional[str] = Field(default=None, max_length=500)


class NotificationSendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["status_update", "appointment_reminder", "custom"] = "status_update"
    message: Optional[str] = Field(default=None, max_length=640)
    channel: Optional[Literal["sms", "push", "both"]] = None
    phone_number: Optional[str] = Field(default=None, max_length=32)


@router.post("/patients/{patient_id}/appointments", status_code=201)
def create_appointment(patient_id: str, payload: AppointmentCreateRequest,
                       principal: Principal = Depends(get_principal)):
    return notifications.create_appointment(
        principal, patient_id, **payload.model_dump())


@router.get("/patients/{patient_id}/appointments")
def list_appointments(
    patient_id: str,
    status: Optional[Literal["scheduled", "completed", "missed", "cancelled"]] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    principal: Principal = Depends(get_principal),
):
    return notifications.list_appointments(
        principal, patient_id, status=status, limit=limit)


@router.patch("/appointments/{appointment_id}")
def update_appointment(appointment_id: str, payload: AppointmentUpdateRequest,
                       principal: Principal = Depends(get_principal)):
    return notifications.update_appointment(
        principal, appointment_id, **payload.model_dump(exclude_none=True))


@router.post("/patients/{patient_id}/notifications/send", status_code=201)
def send_notification(patient_id: str, payload: NotificationSendRequest,
                      principal: Principal = Depends(get_principal)):
    return notifications.send_notification(
        principal, patient_id, **payload.model_dump())


@router.get("/patients/{patient_id}/notifications")
def list_notifications(patient_id: str,
                       limit: int = Query(default=100, ge=1, le=300),
                       principal: Principal = Depends(get_principal)):
    return notifications.list_notifications(principal, patient_id, limit=limit)


@router.post("/notifications/dispatch-due")
def dispatch_due(
    limit: int = Query(default=100, ge=1, le=500),
    x_cron_secret: Optional[str] = Header(default=None, alias="X-Cron-Secret"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    expected = os.environ.get("CARDIOTWIN_CRON_SECRET") or settings.cron_secret
    if expected and x_cron_secret and hmac.compare_digest(x_cron_secret, expected):
        return notifications.dispatch_due_notifications(limit=limit)
    principal = get_principal(authorization=authorization, x_api_key=x_api_key)
    if principal.is_user and not principal.roles.intersection(STAFF_ROLES):
        raise StageError("notifications", "forbidden",
                         "staff role or valid X-Cron-Secret required", 403)
    return notifications.dispatch_due_notifications(limit=limit)
