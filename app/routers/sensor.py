"""Binary sensor packet intake and upload status API."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.api_models import (
    SensorObservationResponse,
    SensorUploadResponse,
    SensorUploadResultResponse,
)
from app.db import session_scope
from app.errors import StageError
from app.persistence_models import DeviceRow, PatientRow
from app.security.principal import Principal, get_principal
from app.security.rbac import PATIENT, has_active_consent, require_patient_access
from app.services import observations, raw_store, uploads
from deployment.config import settings
from sensor.binary_packet import decode_packet, packet_sha256
from sensor.binary_packet_schema import PacketRejected

router = APIRouter(prefix="/sensor", tags=["sensor"])

_FORM_META_KEYS = ("patient_id", "device_id", "idempotency_key",
                   "sequence", "consent_version", "hospital_id")


def _limit() -> int:
    return max(1, settings.max_upload_mb) * 1024 * 1024


async def _read_request(request: Request) -> tuple[bytes, Dict[str, Any]]:
    content_type = request.headers.get("content-type", "")
    meta: Dict[str, Any] = {}
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file") or form.get("packet")
        if upload is None or not hasattr(upload, "read"):
            raise StageError("sensor", "file_missing",
                             "multipart upload needs a 'file' packet part", 422)
        data = await upload.read()
        for name in _FORM_META_KEYS:
            value = form.get(name)
            if value is not None and str(value) != "":
                meta[name] = str(value)
        if meta.get("sequence") is not None:
            try:
                meta["sequence"] = int(meta["sequence"])
            except ValueError as exc:
                raise StageError("sensor", "invalid_sequence",
                                 "sequence must be an integer", 422) from exc
    else:
        data = await request.body()
        header_map = {
            "patient_id": "x-patient-id",
            "device_id": "x-device-id",
            "idempotency_key": "idempotency-key",
            "consent_version": "x-consent-version",
        }
        for name, header in header_map.items():
            value = request.headers.get(header)
            if value:
                meta[name] = value
    if not data:
        raise StageError("sensor", "empty_packet", "empty sensor packet", 422)
    if len(data) > _limit():
        raise StageError("sensor", "packet_too_large",
                         f"packet exceeds {settings.max_upload_mb} MB", 413)
    if request.headers.get("x-offline-capture") == "1":
        meta["offline"] = True
    return data, meta


def _parse(data: bytes):
    try:
        return decode_packet(data, max_bytes=_limit())
    except PacketRejected as exc:
        raise StageError("sensor", exc.code.value, exc.message, 422,
                         exc.details) from exc


def _check_device(principal: Principal, device_id: str, patient: PatientRow) -> str:
    """Check the packet against the authorized chart, never a client-supplied clinic."""
    allow_unpaired = (principal.is_user
                      and not settings.device_pairing_required(patient.hospital_id))
    with session_scope() as session:
        row = session.get(DeviceRow, device_id)
        if row is None:
            if allow_unpaired:
                return "unpaired_test"
            if principal.is_dev or (not settings.auth_required and not principal.is_user):
                return "unregistered_dev"
            raise StageError("sensor", "device_not_paired",
                             "packet device is not registered", 403,
                             {"device_id": device_id})

        paired = row.patient_id == patient.patient_id and row.status == "active"
        test_device = (allow_unpaired and row.patient_id is None
                       and row.status in ("unpaired", "active"))
        if (row.revoked_at is not None or row.hospital_id != patient.hospital_id
                or not (paired or test_device)):
            raise StageError("sensor", "device_not_paired",
                             "device is not paired to this patient", 403)
        row.last_seen_at = time.time()
        return "paired" if paired else "unpaired_test"


def _upload_response(row: Dict[str, Any],
                     duplicate: bool = False) -> Dict[str, Any]:
    result = row.get("validation_result") or {}
    retention = {
        "policy": row.get("retention_policy"),
        "stored": bool(row.get("raw_object_key")),
        "object_key": row.get("raw_object_key"),
        "encryption": row.get("encryption_mode"),
        "expires_at": row.get("retention_expires_at"),
        "reason": result.get("raw_retention_reason"),
        "error": result.get("raw_retention_error"),
    }
    return {
        "upload_id": row["upload_id"],
        "patient_id": row["patient_id"],
        "device_id": row.get("device_id"),
        "device_pairing": result.get("device_pairing"),
        "status": row["status"],
        "duplicate": duplicate,
        "packet_id": result.get("packet_id") or "",
        "packet_sha256": row["packet_sha256"],
        "packet_format_version": row.get("format_version") or 1,
        "packet_size": row.get("packet_size") or 0,
        "sample_rate_hz": row.get("sample_rate_hz"),
        "ecg_count": row.get("ecg_count"),
        "ppg_count": row.get("ppg_count"),
        "capture_start_us": row.get("captured_at_us"),
        "quality": row.get("quality"),
        "observation_id": result.get("observation_id"),
        "processing_status": result.get("processing_status"),
        "estimate_provenance": result.get("estimate_provenance"),
        "historical": result.get("historical", False),
        "fusion_mode": result.get("fusion_mode"),
        "pressures": result.get("pressures"),
        "hr_bpm": result.get("hr_bpm"),
        "plausible": result.get("plausible"),
        "raw_retention": retention,
    }


def _duplicate(row):
    if row["status"] == "rejected":
        raise StageError("sensor", row["error_code"], row["error_message"], 422,
                         {"upload_id": row["upload_id"]})
    return row, row.get("observation"), True


def _process_packet(data: bytes, meta: Dict[str, Any],
                    principal: Principal) -> tuple[Dict[str, Any], Optional[Dict[str, Any]], bool]:
    packet = _parse(data)
    packet_meta = packet.to_metadata_dict()
    packet_patient = str(packet.metadata.patient_id)
    patient_id = str(meta.get("patient_id") or packet_patient)
    if patient_id != packet_patient:
        raise StageError("sensor", "patient_mismatch",
                         "packet patient_id does not match request patient_id",
                         422)
    meta_device = meta.get("device_id")
    if meta_device and str(meta_device).lower() != str(packet.metadata.device_id):
        raise StageError("sensor", "device_mismatch",
                         "packet device_id does not match request device_id",
                         422)
    patient = require_patient_access(principal, patient_id, scope="write")
    device_id = str(packet.metadata.device_id)
    device_pairing = _check_device(principal, device_id, patient)
    hospital_id = patient.hospital_id
    consent_status = patient.consent_status
    retention_policy = patient.retention_policy

    sha = packet_sha256(data)
    check_consent = principal.account_type == PATIENT or meta.get("offline") or device_pairing == "unpaired_test"
    if check_consent and not has_active_consent(patient):
        raise StageError("sensor", "consent_required", "Check current patient consent.", 403)
    idem = meta.get("idempotency_key")
    if idem:
        previous = uploads.find_by_idempotency(idem)
        if previous is not None:
            if previous["patient_id"] != patient_id:
                raise StageError("sensor", "idempotency_conflict",
                                 "idempotency key belongs to another patient",
                                 409)
            if previous["packet_sha256"] != sha:
                raise StageError("sensor", "idempotency_conflict",
                                 "This key refers to a different capture.", 409)
            return _duplicate(previous)
    previous = uploads.find_by_sha256(patient_id, sha)
    if previous is not None:
        return _duplicate(previous)

    upload_id = str(uuid.uuid4())
    base = {
        "upload_id": upload_id,
        "patient_id": patient_id,
        "device_id": device_id,
        "hospital_id": hospital_id,
        "status": "received",
        "sequence": meta.get("sequence"),
        "captured_at_us": packet.metadata.capture_start_us,
        "packet_sha256": sha,
        "packet_size": len(data),
        "format_version": packet.metadata.format_version,
        "sample_rate_hz": packet.metadata.sample_rate_hz,
        "ecg_count": packet.metadata.ecg_count,
        "ppg_count": packet.metadata.ppg_count,
        "consent_version": meta.get("consent_version"),
        "validation_result": {
            "device_pairing": device_pairing,
            "packet_id": str(packet.metadata.packet_id),
            "packet_format": "cardiotwin-binary-sensor-packet",
            "channels": packet_meta["channel_layout"],
        },
        "idempotency_key": idem,
    }
    uploads.create_upload(base)

    if not packet.metadata.has_ecg or not packet.metadata.has_ppg:
        message = ("both ECG and PPG channels are required for a fusion-ready "
                   "observation")
        uploads.update_upload(
            upload_id, status="rejected", error_code="missing_channel",
            error_message=message)
        raise StageError("sensor", "missing_channel", message, 422,
                         {"upload_id": upload_id})
    if packet.metadata.ecg_count != packet.metadata.ppg_count:
        message = ("ECG and PPG must contain the same number of samples for a "
                   "simultaneous window")
        uploads.update_upload(
            upload_id, status="rejected", error_code="unequal_channel_lengths",
            error_message=message)
        raise StageError("sensor", "unequal_channel_lengths", message, 422,
                         {"ecg_count": packet.metadata.ecg_count,
                          "ppg_count": packet.metadata.ppg_count,
                          "upload_id": upload_id})

    try:
        observation = observations.observe_patient(
            patient_id, packet.ecg, packet.ppg,
            fs=float(packet.metadata.sample_rate_hz),
            packet_meta={
                **packet_meta,
                "upload_id": upload_id,
                "packet_sha256": sha,
                "duration_seconds": packet.duration_seconds,
                "channels": [name for name, present in (
                    ("ecg", packet.metadata.has_ecg),
                    ("ppg", packet.metadata.has_ppg)) if present],
            })
    except StageError as exc:
        uploads.update_upload(upload_id, status="rejected", error_code=exc.code,
                              error_message=exc.message)
        exc.details["upload_id"] = upload_id
        raise
    raw = raw_store.maybe_store_raw(
        data, upload_id=upload_id, patient_id=patient_id,
        hospital_id=hospital_id, consent_status=consent_status,
        retention_policy=retention_policy,
        raw_requested=packet.metadata.raw_retention_requested)
    validation = dict(base["validation_result"])
    for key in ("observation_id", "estimate_provenance", "historical", "processing_status"):
        validation[key] = observation.get(key)
    validation["raw_retention_reason"] = raw.get("reason")
    validation["raw_retention_error"] = raw.get("error")
    if observation.get("fusion_mode") is not None:
        validation["fusion_mode"] = observation.get("fusion_mode")
    if observation.get("pressures") is not None:
        validation["pressures"] = observation.get("pressures")
    if observation.get("hr_bpm") is not None:
        validation["hr_bpm"] = observation.get("hr_bpm")
    if observation.get("plausible") is not None:
        validation["plausible"] = observation.get("plausible")
    updated = uploads.update_upload(
        upload_id, status=observation["processing_status"], processed_at=observation["timestamp"],
        quality=observation["quality"],
        observation=observation,
        validation_result=validation,
        raw_object_key=raw.get("object_key"),
        raw_sha256=raw.get("raw_sha256"),
        raw_size=raw.get("raw_size"),
        retention_policy=raw.get("retention_policy") or retention_policy,
        retention_expires_at=raw.get("retention_expires_at"),
        encryption_mode=raw.get("encryption_mode"),
    )
    return updated, observation, False


@router.post("/observe", response_model=SensorObservationResponse)
async def observe(request: Request,
                  principal: Principal = Depends(get_principal)):
    data, meta = await _read_request(request)
    _, observation, _ = _process_packet(data, meta, principal)
    return observation


@router.post("/uploads", status_code=202,
             response_model=SensorUploadResponse)
async def create_upload(request: Request,
                        principal: Principal = Depends(get_principal)):
    data, meta = await _read_request(request)
    row, _, duplicate = _process_packet(data, meta, principal)
    return _upload_response(row, duplicate=duplicate)


@router.post("/uploads/sync")
async def sync_uploads(request: Request,
                       principal: Principal = Depends(get_principal)):
    content_type = request.headers.get("content-type", "")
    if not content_type.startswith("multipart/form-data"):
        raise StageError("sensor", "sync_requires_multipart",
                         "offline sync expects multipart packet files", 422)
    form = await request.form()
    files = [file for file in form.getlist("files") if hasattr(file, "read")]
    if not files:
        raise StageError("sensor", "file_missing",
                         "offline sync needs one or more 'files' parts", 422)
    results = []
    for file in files:
        data = await file.read()
        try:
            row, _, duplicate = _process_packet(data, {"offline": True}, principal)
            results.append({
                "filename": getattr(file, "filename", None),
                "status": "accepted",
                "duplicate": duplicate,
                "upload": _upload_response(row, duplicate=duplicate),
            })
        except StageError as exc:
            results.append({
                "filename": getattr(file, "filename", None),
                "status": "rejected",
                **exc.to_dict(),
            })
    return {"results": results, "count": len(results)}


@router.get("/uploads/{upload_id}", response_model=SensorUploadResponse)
def get_upload(upload_id: str,
               principal: Principal = Depends(get_principal)):
    row = uploads.get_upload(upload_id)
    if row is None:
        raise StageError("sensor", "upload_not_found",
                         "sensor upload not found", 404)
    require_patient_access(principal, row["patient_id"], scope="read")
    return _upload_response(row)


@router.get("/uploads/{upload_id}/result",
            response_model=SensorUploadResultResponse)
def upload_result(upload_id: str,
                  principal: Principal = Depends(get_principal)):
    row = uploads.get_upload(upload_id)
    if row is None:
        raise StageError("sensor", "upload_not_found",
                         "sensor upload not found", 404)
    require_patient_access(principal, row["patient_id"], scope="read")
    error = None
    if row.get("error_code"):
        error = {"code": row["error_code"], "message": row.get("error_message")}
    return {
        "upload_id": upload_id,
        "status": row["status"],
        "result": row.get("observation"),
        "error": error,
    }


@router.get("/uploads/{upload_id}/report")
def capture_report(upload_id: str, principal: Principal = Depends(get_principal)):
    """Small immutable capture result for the authenticated clinic app after sync."""
    if not (principal.is_user or principal.is_dev):
        raise StageError("sensor", "login_required", "Sign in to retrieve this report.", 403)
    row = uploads.get_upload(upload_id)
    if not row:
        raise StageError("sensor", "upload_not_found", "Capture not found.", 404)
    pid = row["patient_id"]
    patient = require_patient_access(principal, pid, scope="read")
    if not has_active_consent(patient):
        raise StageError("sensor", "consent_required", "Check current patient consent.", 403)
    headers = {"Cache-Control": "private, no-store"}
    identity = {"upload_id": upload_id, "patient_id": pid,
                "packet_sha256": row["packet_sha256"], "capture_start_us": row["captured_at_us"]}
    if row["status"] == "received":
        return JSONResponse({**identity, "status": "waiting"}, status_code=202,
                            headers={**headers, "Retry-After": "15"})
    obs = row.get("observation") or {}
    if row["status"] != "processed" or not obs.get("pressures"):
        raise StageError("sensor", "report_unavailable", "Capture requires review.", 422)
    # Never substitute the patient's latest report for this packet.
    return JSONResponse({
        **identity, "status": "ready", "observation_id": obs["observation_id"],
        "mode": obs["fusion_mode"], "historical": obs.get("historical", False),
        "quality": obs["quality"], "clinically_validated": False,
        "pressures": obs["pressures"] if obs["plausible"] else None,
        "hr_bpm": obs["hr_bpm"] if obs["plausible"] else None,
        "review_required": True,
        "notice": ("Experimental estimate for this capture. Confirm BP with a validated cuff."
                   if obs["plausible"] else "Estimate withheld. Repeat the recording and check BP."),
    }, headers=headers)
