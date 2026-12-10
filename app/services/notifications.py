"""Follow-up appointment scheduling & dual-channel patient notifications.

Supports smartphone app push notifications (Expo Push / FCM) and automatically
falls back to plain-language SMS (Termii, Africa's Talking, Twilio, or local
zero-cost ``sandbox`` logging when credentials are unset) so patients with
basic feature phones still receive status summaries and return-visit reminders.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select

from app.db import session_scope
from app.errors import StageError
from app.persistence_models import (
    AppointmentRow,
    AuditEntryRow,
    HospitalRow,
    NotificationRow,
    PatientRow,
)
from app.security.principal import Principal
from app.security.rbac import STAFF_ROLES, require_patient_access
from app.services.identity import ensure_identity_schema
from app.store import store
from deployment.config import settings
from physiology.numerical_windkessel import pressure_dict

logger = logging.getLogger("cardiotwin.notifications")

VALID_APPOINTMENT_STATUSES = frozenset({"scheduled", "completed", "missed", "cancelled"})
VALID_CHANNELS = frozenset({"sms", "push", "both"})
HTTP_TIMEOUT_S = 10.0


def _now() -> float:
    return time.time()


def _fmt_visit_time(ts: float) -> str:
    return time.strftime("%a %d %b %Y, %H:%M UTC", time.gmtime(float(ts)))


def _require_staff(principal: Principal, detail: str) -> None:
    if principal.is_user and not principal.roles.intersection(STAFF_ROLES):
        raise StageError("notifications", "forbidden", detail, 403)


def _appointment_dict(row: AppointmentRow) -> Dict[str, Any]:
    return {
        "appointment_id": row.appointment_id,
        "patient_id": row.patient_id,
        "hospital_id": row.hospital_id,
        "created_by_user_id": row.created_by_user_id,
        "scheduled_at": row.scheduled_at,
        "scheduled_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(row.scheduled_at)),
        "reason": row.reason,
        "status": row.status,
        "remind_before_hours": row.remind_before_hours,
        "notes": row.notes,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def _mask_recipient(channel: str, recipient: Optional[str]) -> Optional[str]:
    if not recipient:
        return None
    if channel == "push":
        return recipient[:16] + "..." if len(recipient) > 19 else recipient
    return recipient


def _notification_dict(row: NotificationRow) -> Dict[str, Any]:
    return {
        "notification_id": row.notification_id,
        "patient_id": row.patient_id,
        "hospital_id": row.hospital_id,
        "appointment_id": row.appointment_id,
        "channel": row.channel,
        "provider": row.provider,
        "recipient": _mask_recipient(row.channel, row.recipient),
        "kind": row.kind,
        "message": row.message,
        "status": row.status,
        "scheduled_for": row.scheduled_for,
        "scheduled_for_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(row.scheduled_for)),
        "sent_at": row.sent_at,
        "external_id": row.external_id,
        "error": row.error,
        "created_at": row.created_at,
    }


def _sms_provider() -> str:
    return (os.environ.get("SMS_PROVIDER") or settings.sms_provider or "sandbox").strip().lower()


def _push_provider(token: str) -> str:
    if token.startswith(("ExponentPushToken[", "ExpoPushToken[")):
        return "expo"
    if os.environ.get("FCM_SERVER_KEY") or settings.fcm_server_key:
        return "fcm"
    return "sandbox"


def _resolve_targets(
    patient_phone: Optional[str],
    push_token: Optional[str],
    preferred_channel: Optional[str],
    requested_channel: Optional[str] = None,
) -> List[Tuple[str, str, Optional[str]]]:
    """Return list of ``(channel, provider, recipient)`` delivery routes.

    Automatically falls back from ``push`` to ``sms`` when a patient does not
    have a smartphone push token registered.
    """
    choice = (requested_channel or preferred_channel or "sms").strip().lower()
    if choice not in VALID_CHANNELS:
        raise StageError("notifications", "invalid_channel",
                         "channel must be 'sms', 'push', or 'both'", 422)
    sms_prov = _sms_provider()
    targets: List[Tuple[str, str, Optional[str]]] = []
    if choice == "push":
        if push_token:
            targets.append(("push", _push_provider(push_token), push_token))
        elif patient_phone:
            targets.append(("sms", sms_prov, patient_phone))
    elif choice == "sms":
        if patient_phone:
            targets.append(("sms", sms_prov, patient_phone))
    else:  # both
        if push_token:
            targets.append(("push", _push_provider(push_token), push_token))
        if patient_phone:
            targets.append(("sms", sms_prov, patient_phone))
    return targets


def _deliver_sms(provider: str, phone: str, message: str) -> Tuple[str, Optional[str]]:
    sender = os.environ.get("SMS_SENDER_ID") or settings.sms_sender_id or "CardioSynx"
    api_key = os.environ.get("SMS_API_KEY") or settings.sms_api_key

    if provider == "termii" and api_key:
        payload = {
            "to": phone.lstrip("+"),
            "from": sender,
            "sms": message,
            "type": "plain",
            "channel": "generic",
            "api_key": api_key,
        }
        req = urllib.request.Request(
            "https://v3.api.termii.com/api/sms/send",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return "sent", str(data.get("message_id") or data.get("message_id_str") or "") or None

    if provider == "africastalking" and api_key:
        username = os.environ.get("SMS_USERNAME") or settings.sms_username or "sandbox"
        url = (
            "https://api.sandbox.africastalking.com/version1/messaging"
            if username == "sandbox"
            else "https://api.africastalking.com/version1/messaging"
        )
        form = urllib.parse.urlencode({
            "username": username,
            "to": phone,
            "message": message,
            "from": sender,
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=form,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded",
                "apiKey": api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        recips = ((data.get("SMSMessageData") or {}).get("Recipients") or [])
        ext_id = str(recips[0].get("messageId")) if recips and recips[0].get("messageId") else None
        return "sent", ext_id

    if provider == "twilio":
        sid = os.environ.get("TWILIO_ACCOUNT_SID") or settings.twilio_account_sid
        token = os.environ.get("TWILIO_AUTH_TOKEN") or settings.twilio_auth_token
        from_num = os.environ.get("TWILIO_FROM_NUMBER") or settings.twilio_from_number
        if sid and token and from_num:
            auth_b64 = base64.b64encode(f"{sid}:{token}".encode("utf-8")).decode("ascii")
            form = urllib.parse.urlencode({
                "To": phone,
                "From": from_num,
                "Body": message,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
                data=form,
                headers={
                    "Authorization": f"Basic {auth_b64}",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return "sent", str(data.get("sid") or "") or None

    logger.info("SMS sandbox delivery to=%s len=%d", phone, len(message))
    return "sandbox_logged", f"sandbox-{uuid.uuid4().hex[:10]}"


def _deliver_push(provider: str, token: str, title: str, message: str) -> Tuple[str, Optional[str]]:
    if provider == "expo":
        req = urllib.request.Request(
            "https://exp.host/--/api/v2/push/send",
            data=json.dumps({"to": token, "title": title, "body": message, "sound": "default"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ticket = data.get("data") if isinstance(data.get("data"), dict) else {}
        return "sent", str(ticket.get("id") or "") or None

    fcm_key = os.environ.get("FCM_SERVER_KEY") or settings.fcm_server_key
    if provider == "fcm" and fcm_key:
        req = urllib.request.Request(
            "https://fcm.googleapis.com/fcm/send",
            data=json.dumps({
                "to": token,
                "notification": {"title": title, "body": message},
            }).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"key={fcm_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        results = data.get("results") or []
        ext_id = str(results[0].get("message_id")) if results and results[0].get("message_id") else None
        return "sent", ext_id

    logger.info("Push sandbox delivery token=%s len=%d", _mask_recipient("push", token), len(message))
    return "sandbox_logged", f"sandbox-{uuid.uuid4().hex[:10]}"


def _dispatch_row(row: NotificationRow, now: float) -> None:
    if not row.recipient:
        row.status = "failed"
        row.error = f"missing recipient for {row.channel}"
        return
    title = (
        "CardioSynx Visit Reminder"
        if row.kind == "appointment_reminder"
        else "CardioSynx Health Update"
    )
    try:
        if row.channel == "push":
            status, ext_id = _deliver_push(row.provider, row.recipient, title, row.message)
        else:
            status, ext_id = _deliver_sms(row.provider, row.recipient, row.message)
        row.status = status
        row.external_id = ext_id
        row.sent_at = now
        row.error = None
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError) as exc:
        row.status = "failed"
        row.error = str(exc)[:280]


def _default_status_message(
    patient_id: str,
    patient_name: Optional[str],
    hospital_name: Optional[str],
    next_visit_ts: Optional[float],
) -> str:
    clinic = hospital_name or "your clinic"
    greeting = f"Hello {patient_name.split()[0]}, " if patient_name and patient_name.strip() else "Hello, "
    twin = store.get_twin_state(patient_id)
    vital_part = "your recent heart check has been recorded."
    if twin and twin.get("theta_mean") and len(twin["theta_mean"]) >= 4:
        th = [float(x) for x in twin["theta_mean"][:4]]
        p = pressure_dict(th[0], th[1], th[2], th[3])
        vital_part = (
            f"your latest CardioSynx check shows BP ~{p['SBP']:.0f}/{p['DBP']:.0f} mmHg "
            f"and pulse {th[2]:.0f} bpm."
        )
    visit_part = f" Next checkup: {_fmt_visit_time(next_visit_ts)}." if next_visit_ts else ""
    return f"{greeting}{vital_part}{visit_part} Visit {clinic} if you feel dizzy or have chest pain."[:300]


def _reminder_message(
    patient_name: Optional[str],
    hospital_name: Optional[str],
    scheduled_at: float,
    reason: Optional[str],
) -> str:
    clinic = hospital_name or "your clinic"
    greeting = f"Hello {patient_name.split()[0]}, " if patient_name and patient_name.strip() else "Hello, "
    why = f" ({reason.strip()[:80]})" if reason and reason.strip() else ""
    return f"{greeting}reminder to return to {clinic} on {_fmt_visit_time(scheduled_at)}{why}. - CardioSynx"[:300]


def create_appointment(
    principal: Principal,
    patient_id: str,
    *,
    scheduled_at: Optional[float] = None,
    follow_up_in_days: Optional[float] = None,
    reason: Optional[str] = None,
    remind_before_hours: float = 24.0,
    notes: Optional[str] = None,
    auto_queue_reminder: bool = True,
    channel: Optional[str] = None,
) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="write")
    _require_staff(principal, "only clinic staff can schedule follow-up appointments")
    ensure_identity_schema()
    now = _now()
    if scheduled_at is None:
        if follow_up_in_days is None:
            raise StageError("notifications", "schedule_required",
                             "provide scheduled_at or follow_up_in_days", 422)
        target_ts = now + float(follow_up_in_days) * 86400.0
    else:
        target_ts = float(scheduled_at)
    if target_ts <= now - 300.0:
        raise StageError("notifications", "invalid_schedule",
                         "scheduled_at cannot be in the past", 422)
    remind_h = max(0.0, min(float(remind_before_hours), 720.0))

    queued_dicts: List[Dict[str, Any]] = []
    with session_scope() as session:
        patient = session.get(PatientRow, patient_id)
        if patient is None or patient.deleted_at is not None:
            raise StageError("patient", "patient_not_found", "patient not found", 404)
        hospital = session.get(HospitalRow, patient.hospital_id) if patient.hospital_id else None
        hospital_name = hospital.name if hospital else None

        appt_id = str(uuid.uuid4())
        appt = AppointmentRow(
            appointment_id=appt_id,
            patient_id=patient_id,
            hospital_id=patient.hospital_id,
            created_by_user_id=principal.user_id if principal.is_user else None,
            scheduled_at=target_ts,
            reason=reason.strip()[:300] if reason else None,
            status="scheduled",
            remind_before_hours=remind_h,
            notes=notes.strip()[:500] if notes else None,
            created_at=now,
            updated_at=now,
        )
        session.add(appt)

        if auto_queue_reminder:
            targets = _resolve_targets(
                patient.phone_number, patient.push_token,
                patient.preferred_channel, requested_channel=channel,
            )
            remind_at = max(now, target_ts - remind_h * 3600.0)
            body = _reminder_message(patient.full_name, hospital_name, target_ts, reason)
            for ch, prov, recipient in targets:
                nrow = NotificationRow(
                    notification_id=str(uuid.uuid4()),
                    patient_id=patient_id,
                    hospital_id=patient.hospital_id,
                    appointment_id=appt_id,
                    channel=ch,
                    provider=prov,
                    recipient=recipient,
                    kind="appointment_reminder",
                    message=body,
                    status="queued",
                    scheduled_for=remind_at,
                    created_at=now,
                )
                session.add(nrow)
                queued_dicts.append(_notification_dict(nrow))

        session.add(AuditEntryRow(
            patient_id=patient_id,
            kind="appointment_create",
            payload={
                "appointment_id": appt_id,
                "scheduled_at": target_ts,
                "reminders_queued": len(queued_dicts),
            },
            timestamp=now,
            actor_user_id=principal.user_id if principal.is_user else None,
            hospital_id=patient.hospital_id,
            action="appointment_create",
            resource=f"appointment:{appt_id}",
        ))
        out = _appointment_dict(appt)

    out["queued_reminders"] = queued_dicts
    return out


def list_appointments(
    principal: Principal,
    patient_id: str,
    *,
    status: Optional[str] = None,
    limit: int = 50,
) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="read")
    ensure_identity_schema()
    cap = max(1, min(int(limit), 200))
    with session_scope() as session:
        q = select(AppointmentRow).where(AppointmentRow.patient_id == patient_id)
        if status:
            if status not in VALID_APPOINTMENT_STATUSES:
                raise StageError("notifications", "invalid_status",
                                 "unsupported appointment status", 422)
            q = q.where(AppointmentRow.status == status)
        rows = session.scalars(q.order_by(AppointmentRow.scheduled_at.asc()).limit(cap)).all()
        items = [_appointment_dict(r) for r in rows]
    return {"appointments": items, "count": len(items)}


def update_appointment(
    principal: Principal,
    appointment_id: str,
    *,
    status: Optional[str] = None,
    scheduled_at: Optional[float] = None,
    reason: Optional[str] = None,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    ensure_identity_schema()
    with session_scope() as session:
        row = session.get(AppointmentRow, appointment_id)
        if row is None:
            raise StageError("notifications", "appointment_not_found",
                             "appointment not found", 404)
        patient_id = row.patient_id
    require_patient_access(principal, patient_id, scope="write")
    _require_staff(principal, "only clinic staff can update appointments")

    now = _now()
    with session_scope() as session:
        row = session.get(AppointmentRow, appointment_id)
        if row is None:
            raise StageError("notifications", "appointment_not_found",
                             "appointment not found", 404)
        if status is not None:
            if status not in VALID_APPOINTMENT_STATUSES:
                raise StageError("notifications", "invalid_status",
                                 "unsupported appointment status", 422)
            row.status = status
            if status in ("cancelled", "completed"):
                pending = session.scalars(
                    select(NotificationRow).where(
                        NotificationRow.appointment_id == appointment_id,
                        NotificationRow.status == "queued",
                    )
                ).all()
                for n in pending:
                    n.status = "cancelled"
        if scheduled_at is not None:
            row.scheduled_at = float(scheduled_at)
        if reason is not None:
            row.reason = reason.strip()[:300] or None
        if notes is not None:
            row.notes = notes.strip()[:500] or None
        row.updated_at = now
        session.add(AuditEntryRow(
            patient_id=row.patient_id,
            kind="appointment_update",
            payload={"appointment_id": appointment_id, "status": row.status},
            timestamp=now,
            actor_user_id=principal.user_id if principal.is_user else None,
            hospital_id=row.hospital_id,
            action="appointment_update",
            resource=f"appointment:{appointment_id}",
        ))
        return _appointment_dict(row)


def send_notification(
    principal: Principal,
    patient_id: str,
    *,
    kind: str = "status_update",
    message: Optional[str] = None,
    channel: Optional[str] = None,
    phone_number: Optional[str] = None,
) -> Dict[str, Any]:
    """Send an immediate plain-language SMS and/or push alert to a patient."""
    require_patient_access(principal, patient_id, scope="write")
    _require_staff(principal, "only clinic staff can send patient notifications")
    ensure_identity_schema()
    now = _now()

    with session_scope() as session:
        patient = session.get(PatientRow, patient_id)
        if patient is None or patient.deleted_at is not None:
            raise StageError("patient", "patient_not_found", "patient not found", 404)
        hospital = session.get(HospitalRow, patient.hospital_id) if patient.hospital_id else None
        hospital_name = hospital.name if hospital else None
        effective_phone = phone_number.strip() if phone_number else patient.phone_number
        targets = _resolve_targets(
            effective_phone, patient.push_token,
            patient.preferred_channel, requested_channel=channel,
        )
        if not targets:
            raise StageError(
                "notifications", "no_contact_channel",
                "patient has no phone_number or push_token on file", 422,
            )

        body = " ".join(message.split())[:640] if message and message.strip() else ""
        if not body:
            next_appt = session.scalars(
                select(AppointmentRow).where(
                    AppointmentRow.patient_id == patient_id,
                    AppointmentRow.status == "scheduled",
                    AppointmentRow.scheduled_at >= now,
                ).order_by(AppointmentRow.scheduled_at.asc()).limit(1)
            ).first()
            body = _default_status_message(
                patient_id, patient.full_name, hospital_name,
                next_appt.scheduled_at if next_appt else None,
            )

        sent_rows: List[Dict[str, Any]] = []
        for ch, prov, recipient in targets:
            nrow = NotificationRow(
                notification_id=str(uuid.uuid4()),
                patient_id=patient_id,
                hospital_id=patient.hospital_id,
                channel=ch,
                provider=prov,
                recipient=recipient,
                kind=(kind or "status_update")[:32],
                message=body,
                status="queued",
                scheduled_for=now,
                created_at=now,
            )
            _dispatch_row(nrow, now)
            session.add(nrow)
            sent_rows.append(_notification_dict(nrow))

        session.add(AuditEntryRow(
            patient_id=patient_id,
            kind="notification_send",
            payload={
                "kind": kind,
                "deliveries": [
                    {"channel": d["channel"], "provider": d["provider"], "status": d["status"]}
                    for d in sent_rows
                ],
            },
            timestamp=now,
            actor_user_id=principal.user_id if principal.is_user else None,
            hospital_id=patient.hospital_id,
            action="notification_send",
            resource=f"patient:{patient_id}",
        ))

    return {"patient_id": patient_id, "deliveries": sent_rows, "count": len(sent_rows)}


def list_notifications(
    principal: Principal,
    patient_id: str,
    *,
    limit: int = 100,
) -> Dict[str, Any]:
    require_patient_access(principal, patient_id, scope="read")
    ensure_identity_schema()
    cap = max(1, min(int(limit), 300))
    with session_scope() as session:
        rows = session.scalars(
            select(NotificationRow)
            .where(NotificationRow.patient_id == patient_id)
            .order_by(NotificationRow.created_at.desc())
            .limit(cap)
        ).all()
        items = [_notification_dict(r) for r in rows]
    return {"notifications": items, "count": len(items)}


def dispatch_due_notifications(*, now: Optional[float] = None,
                               limit: int = 100) -> Dict[str, Any]:
    """Send all queued notifications whose ``scheduled_for`` timestamp is due."""
    ensure_identity_schema()
    cutoff = _now() if now is None else float(now)
    cap = max(1, min(int(limit), 500))
    counts = {"processed": 0, "sent": 0, "sandbox_logged": 0, "failed": 0}
    dispatched: List[Dict[str, Any]] = []
    with session_scope() as session:
        rows = session.scalars(
            select(NotificationRow).where(
                NotificationRow.status == "queued",
                NotificationRow.scheduled_for <= cutoff,
            ).order_by(NotificationRow.scheduled_for.asc()).limit(cap)
        ).all()
        for row in rows:
            _dispatch_row(row, cutoff)
            counts["processed"] += 1
            if row.status in counts:
                counts[row.status] += 1
            dispatched.append(_notification_dict(row))
    return {**counts, "as_of": cutoff, "notifications": dispatched}
