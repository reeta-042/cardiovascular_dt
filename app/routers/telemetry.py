"""Real-time telemetry WebSocket streaming endpoint."""

from __future__ import annotations

import logging
import secrets
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from jwt import InvalidTokenError

from app.errors import StageError
from app.security.principal import Principal, _claims_principal
from app.security.rbac import require_patient_access
from app.security.tokens import decode_access_token
from app.services.telemetry import telemetry_manager
from deployment.config import settings

logger = logging.getLogger("cardiotwin.telemetry")
router = APIRouter(tags=["telemetry"])


def _resolve_ws_principal(token: Optional[str] = None,
                          x_api_key: Optional[str] = None) -> Principal:
    if token:
        try:
            claims = decode_access_token(token.strip())
            return _claims_principal(claims)
        except (InvalidTokenError, StageError) as exc:
            raise StageError("auth", "invalid_token",
                             f"invalid or expired WebSocket token: {exc}", 401) from exc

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

    if not settings.auth_required and not settings.api_key:
        return Principal(
            user_id="dev-user",
            email="dev@cardiotwin.local",
            full_name="Development User",
            account_type="staff",
            status="active",
            auth_method="dev",
            session_id=None,
            hospital_id="dev-hospital",
            memberships=({"hospital_id": "dev-hospital", "role": "hospital_admin"},),
            roles=frozenset({"hospital_admin", "clinician"}),
        )

    raise StageError("auth", "unauthorized",
                     "token or API key is required for WebSocket access", 401)


@router.websocket("/ws/telemetry/{patient_id}")
async def websocket_telemetry(
    websocket: WebSocket,
    patient_id: str,
    token: Optional[str] = Query(default=None),
    x_api_key: Optional[str] = Query(default=None),
    role: str = Query(default="subscriber"),
):
    """Bidirectional WebSocket for live patient telemetry streaming and subscription.

    - role='publisher': (Mobile app / edge sensor) streams live frames up to cloud.
    - role='subscriber': (Doctor web dashboard / viewer) receives live broadcast frames.
    """
    normalized_role = "publisher" if role.lower() == "publisher" else "subscriber"
    scope = "write" if normalized_role == "publisher" else "read"

    try:
        principal = _resolve_ws_principal(token=token, x_api_key=x_api_key)
        require_patient_access(principal, patient_id, scope=scope)
    except StageError as exc:
        await websocket.close(code=1008, reason=exc.message[:120])
        return
    except Exception:
        await websocket.close(code=1008, reason="Authentication failed")
        return

    await telemetry_manager.connect(websocket, patient_id, role=normalized_role)
    try:
        # Handshake confirmation
        await websocket.send_json({
            "type": "connected",
            "patient_id": patient_id,
            "role": normalized_role,
            "timestamp": time.time(),
            "subscribers": telemetry_manager.subscriber_count(patient_id),
            "publishers": telemetry_manager.publisher_count(patient_id),
        })

        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type", "telemetry")

            if msg_type == "ping":
                await websocket.send_json({"type": "pong", "timestamp": time.time()})
                continue

            if normalized_role == "publisher":
                # Ensure server timestamp is stamped
                if "timestamp" not in data:
                    data["timestamp"] = time.time()
                data["patient_id"] = patient_id

                # Broadcast to all subscribed viewers
                relayed = await telemetry_manager.broadcast(patient_id, data, sender=websocket)
                await websocket.send_json({
                    "type": "ack",
                    "status": "relayed",
                    "subscribers_reached": relayed,
                    "timestamp": time.time(),
                })
            else:
                # Subscriber sent a frame; echo back confirmation
                await websocket.send_json({
                    "type": "ack",
                    "status": "received",
                    "timestamp": time.time(),
                })

    except WebSocketDisconnect:
        telemetry_manager.disconnect(websocket, patient_id)
    except Exception as exc:
        logger.warning(f"WebSocket error on patient {patient_id}: {exc}")
        telemetry_manager.disconnect(websocket, patient_id)
