"""Offline edge device sync over binary packets."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Tuple

from fastapi import APIRouter, Header, Request

from app.errors import StageError
from app.routers.sensor import _process_packet
from app.security.principal import Principal
from app.services import devices

router = APIRouter(prefix="/edge", tags=["edge"])


def _device_principal(device_id: str, credential: str
                      ) -> Tuple[Principal, Dict[str, Any]]:
    device = devices.authenticate_device(device_id, credential)
    return Principal(
        user_id=f"device:{device['device_id']}",
        email=None, full_name=device.get("label"),
        account_type="service", status="active",
        auth_method="device", session_id=None,
        hospital_id=device["hospital_id"], memberships=(),
        roles=frozenset({"service"}),
    ), device


@router.get("/status")
def sync_status(
        x_device_id: str = Header(...),
        x_device_credential: str = Header(...)):
    _, device = _device_principal(x_device_id, x_device_credential)
    return {"status": "paired", "device": device}


@router.post("/sync")
async def sync(
        request: Request,
        x_device_id: str = Header(...),
        x_device_credential: str = Header(...),
    ):
    principal, device = _device_principal(x_device_id, x_device_credential)
    content_type = request.headers.get("content-type", "")
    if not content_type.startswith("multipart/form-data"):
        raise StageError("edge", "sync_requires_multipart",
                         "edge sync expects multipart packet files", 422)
    form = await request.form()
    files = [file for file in form.getlist("files") if hasattr(file, "read")]
    if not files:
        raise StageError("edge", "file_missing",
                         "edge sync needs one or more 'files' parts", 422)
    raw_snapshot = form.get("snapshot_version")
    try:
        snapshot_version = int(raw_snapshot) if raw_snapshot else None
        if snapshot_version is not None and not 0 <= snapshot_version <= 2_147_483_647:
            raise ValueError
    except (TypeError, ValueError):
        raise StageError("edge", "invalid_snapshot_version",
                         "snapshot_version must be an integer", 422) from None
    digest = hashlib.sha256()
    results = []
    for file in files:
        data = await file.read()
        digest.update(data)
        meta = {
            "patient_id": device["patient_id"],
            "device_id": device["device_id"],
            "offline": True,
            "idempotency_key": "ctb1:" + hashlib.sha256(data).hexdigest(),
        }
        try:
            row, _, duplicate = _process_packet(data, meta, principal)
            results.append({
                "filename": getattr(file, "filename", None),
                "status": "accepted",
                "duplicate": duplicate,
                "upload_id": row["upload_id"],
                "processing_status": row["status"],
                "packet_sha256": row["packet_sha256"],
            })
        except StageError as exc:
            results.append({
                "filename": getattr(file, "filename", None),
                "status": "rejected",
                "error": exc.to_dict(),
            })
    sync = devices.record_edge_sync(
        patient_id=device["patient_id"],
        hospital_id=device.get("hospital_id"),
        device_id=device["device_id"], payload_hash=digest.hexdigest(),
        results=results, snapshot_version=snapshot_version)
    return {"device_id": device["device_id"], **sync, "results": results,
            "count": len(results)}
