"""Device administration API."""

from __future__ import annotations

import hashlib
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request

from app.device_models import (
    AvailableDevice,
    DevicePair,
    DeviceRegister,
    DeviceResponse,
    DeviceUpdate,
    RegisteredDevice,
)
from app.errors import StageError
from app.routers.sensor import _process_packet
from app.security.principal import Principal, get_principal
from app.security.rbac import require_patient_access
from app.services import devices
from app.store import store

router = APIRouter(tags=["devices"])


@router.get("/hospitals/{hospital_id}/devices",
            response_model=list[DeviceResponse])
def list_devices(hospital_id: str,
                 limit: int = Query(default=50, ge=1, le=200),
                 offset: int = Query(default=0, ge=0),
                 principal: Principal = Depends(get_principal)):
    return devices.list_devices(principal, hospital_id, limit=limit,
                                offset=offset)


@router.post("/hospitals/{hospital_id}/devices", status_code=201, response_model=RegisteredDevice)
def register_device(hospital_id: str, payload: DeviceRegister,
                    principal: Principal = Depends(get_principal)):
    """Register the wearable once. Omit patient_id to offer it to linked patients."""
    return devices.register_device(
        principal, hospital_id, **payload.model_dump())


@router.get("/devices/{device_id}", response_model=DeviceResponse)
def get_device(device_id: str,
               principal: Principal = Depends(get_principal)):
    return devices.get_device(principal, device_id)


@router.patch("/devices/{device_id}", response_model=DeviceResponse)
def update_device(device_id: str, payload: DeviceUpdate,
                  principal: Principal = Depends(get_principal)):
    return devices.update_device(principal, device_id,
                                 **payload.model_dump(exclude_none=True))


@router.post("/devices/{device_id}/pair", response_model=DeviceResponse)
def pair_device(device_id: str, payload: DevicePair,
                principal: Principal = Depends(get_principal)):
    return devices.pair_device(principal, device_id, payload.patient_id)


@router.post("/devices/{device_id}/rotate-credential")
def rotate_credential(device_id: str,
                      principal: Principal = Depends(get_principal)):
    return devices.rotate_credential(principal, device_id)


@router.post("/devices/{device_id}/revoke")
def revoke_device(device_id: str,
                  principal: Principal = Depends(get_principal)):
    return devices.revoke_device(principal, device_id)


@router.post("/devices/{device_id}/unpair", response_model=DeviceResponse)
def unpair_device(device_id: str,
                  principal: Principal = Depends(get_principal)):
    return devices.unpair_device(principal, device_id)


@router.get("/patients/{patient_id}/devices/available", response_model=list[AvailableDevice])
def available_devices(patient_id: str, limit: int = Query(default=50, ge=1, le=200),
                      offset: int = Query(default=0, ge=0),
                      principal: Principal = Depends(get_principal)):
    """List free kits at the patient's linked hospital, independent of Bluetooth range."""
    return devices.available_devices(principal, patient_id, limit=limit, offset=offset)


@router.post("/patients/{patient_id}/devices/{device_id}/pair", response_model=DeviceResponse)
def patient_pair(patient_id: str, device_id: UUID, principal: Principal = Depends(get_principal)):
    """Reserve the selected wearable for the signed-in patient. Refresh on 409."""
    return devices.patient_pairing(principal, patient_id, str(device_id), release=False)


@router.post("/patients/{patient_id}/devices/{device_id}/unpair", response_model=AvailableDevice)
def patient_unpair(patient_id: str, device_id: UUID, principal: Principal = Depends(get_principal)):
    """Release the patient's current wearable after the last recording has synced."""
    return devices.patient_pairing(principal, patient_id, str(device_id), release=True)


@router.get("/patients/{patient_id}/devices",
            response_model=list[DeviceResponse])
def list_patient_devices(patient_id: str,
                         limit: int = Query(default=50, ge=1, le=200),
                         offset: int = Query(default=0, ge=0),
                         principal: Principal = Depends(get_principal)):
    return devices.list_patient_devices(principal, patient_id, limit, offset)


@router.get("/patients/{patient_id}/edge-snapshot")
def edge_snapshot(patient_id: str,
                  principal: Principal = Depends(get_principal)):
    require_patient_access(principal, patient_id, scope="read")
    state = store.get_twin_state(patient_id)
    report = store.get_report(patient_id)
    if state is None and report is None:
        return {
            "patient_id": patient_id,
            "snapshot_version": 0,
            "twin_state": {},
            "report": {},
        }
    from twin.edge_snapshot import save_snapshot
    from twin.state_schema import State
    return {
        "patient_id": patient_id,
        # Advisory version in seconds for the existing 32-bit sync field.
        "snapshot_version": int((state or {}).get("last_updated", 0)),
        "snapshot": save_snapshot(State.from_dict(state)) if state else None,
        "twin_state": state,
        "report": report,
    }


@router.post("/patients/{patient_id}/edge-sync")
async def patient_edge_sync(patient_id: str, request: Request,
                            principal: Principal = Depends(get_principal)):
    require_patient_access(principal, patient_id, scope="write")
    content_type = request.headers.get("content-type", "")
    if not content_type.startswith("multipart/form-data"):
        raise StageError("edge", "sync_requires_multipart",
                         "edge sync expects multipart packet files", 422)
    form = await request.form()
    files = [file for file in form.getlist("files") if hasattr(file, "read")]
    if not files:
        raise StageError("edge", "file_missing",
                         "edge sync needs one or more 'files' parts", 422)
    digest = hashlib.sha256()
    results = []
    for file in files:
        data = await file.read()
        digest.update(data)
        meta = {
            "patient_id": patient_id,
            "device_id": None,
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
                **exc.to_dict(),
            })
    sync = devices.record_edge_sync(
        patient_id=patient_id, hospital_id=None, device_id=None,
        payload_hash=digest.hexdigest(), results=results)
    return {"patient_id": patient_id, **sync, "results": results,
            "count": len(results)}


@router.get("/patients/{patient_id}/edge-sync/{sync_id}")
def get_patient_edge_sync(patient_id: str, sync_id: str,
                          principal: Principal = Depends(get_principal)):
    return devices.get_edge_sync(principal, patient_id, sync_id)
