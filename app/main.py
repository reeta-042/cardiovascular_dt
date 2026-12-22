"""CardioTwin FastAPI service.

Pipeline: EHR record/prior -> sensor observation -> Bayesian fusion ->
event-twin state -> analysis report. Every response carries the validation
status of the stages that produced it.
"""

from __future__ import annotations

import json
import secrets
import time
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api_models import (
    AgentRequest,
    AgentResponse,
    EhrRecordRequest,
    FusionRequest,
    FusionResponse,
    HealthResponse,
    PredictRequest,
    PriorRequest,
    PriorResponse,
)
from app.errors import StageError
from app.routers import assistant as assistant_router
from app.routers import auth as auth_router
from app.routers import devices as devices_router
from app.routers import edge as edge_router
from app.routers import hospitals as hospitals_router
from app.routers import notifications as notifications_router
from app.routers import patients as patients_router
from app.routers import sensor as sensor_router
from app.routers import telemetry as telemetry_router
from app.routers import users as users_router
from app.security.principal import Principal, get_principal
from app.security.rbac import require_patient_access
from app.services import assistant, uploads
from app.services.care import care_for, with_care
from app.services.observations import (
    auto_fuse_observation,
)
from app.services.observations import (
    refresh_analysis as _refresh_analysis,
)
from app.store import store
from deployment.config import settings
from deployment.health import (
    component_status,
    liveness_status,
    readiness_status,
)
from ehr.pipeline import compile_ehr_record
from ehr.prior_builder import PriorBuildError, build_ehr_prior
from ehr.schemas import EhrRecord
from ehr.validation import validate_value
from twin.prognosis import assess as assess_prognosis
from twin.sensor_observation import ObservationError
from twin.state_schema import EHRUpdateEvent, State

API_VERSION = "cardiotwin-api-v1"
STAGES = ("ehr", "sensor", "fusion", "twin", "analysis", "store")


def _check_record(record):
    # Applies to structured, OCR and compatibility records before changing state.
    existing = store.get_record(record["record_id"])
    if existing and existing["patient_id"] != record["patient_id"]:
        raise StageError("ehr", "record_conflict", "Record ID is unavailable.", 409)
    ts = record["measurement_timestamp"]
    if not 0 < ts <= time.time():
        raise StageError("ehr", "invalid_time", "Supply a past or current measurement time.", 422)
    values = record["static"]
    for key in ("sbp", "dbp", "heart_rate", "age"):
        if key in values and not validate_value(key, values[key])[0]:
            raise StageError("ehr", "invalid_vital", f"Check {key} before resubmitting.", 422)
    if "sbp" in values and "dbp" in values and values["sbp"] <= values["dbp"]:
        raise StageError("ehr", "invalid_vital", "SBP must exceed DBP. Check the entry.", 422)


def _save_record(out, care=None):
    _check_record(out)
    if care and care.get("bp_source") and not {"sbp", "dbp"} <= out["static"].keys():
        raise StageError("ehr", "invalid_vital", "Check both numeric cuff readings.", 422)
    if care:
        out["care_context"] = care
    out["intake_status"] = "saved"
    out["bp_prior_status"] = {
        "validated": "eligible", "needs_review": "review", "rejected": "insufficient_vitals",
    }[out["status"]]
    store.put_record(out)
    _record_event(out)
    if care:
        plan = care_for(out["patient_id"])
        return {**out, "care_review": plan["review"], "next_action": plan["next_action"]}
    return out


def _record_event(record: Dict[str, Any]) -> None:
    """Project a validated EHR record into the patient's event twin once."""
    if record.get("status") != "validated":
        return
    patient_id = str(record["patient_id"])
    record_id = str(record["record_id"])
    if any(isinstance(event, EHRUpdateEvent)
           and event.session_id == record_id
           for event in store.get_twin_events(patient_id)):
        return
    state = store.get_twin_state(patient_id)
    if state and record["measurement_timestamp"] < state["last_updated"]:
        # A late document belongs in its original place in the care timeline.
        # Never move the live filter backwards or refresh its clock artificially.
        cached = store.get_prior(patient_id)
        if not cached or cached["timestamp"] < record["measurement_timestamp"]:
            try:
                store.put_prior(patient_id, record_id, build_ehr_prior(record).to_dict())
            except PriorBuildError:
                pass
        return
    event = EHRUpdateEvent(
        patient_id=patient_id,
        timestamp=float(record["measurement_timestamp"]),
        session_id=record_id,
        source=str(record.get("source") or "ehr"),
        quality=record.get("quality") or {},
        static=dict(record.get("static") or {}),
        rule_derived=dict(record.get("ehr_derived") or {}),
        context=dict(record.get("provenance") or {}),
    )
    state = store.apply_twin_event(event)
    _refresh_analysis(patient_id, state, record)
    # Shortcut: automatically build & cache the Windkessel EHR prior whenever a
    # validated record arrives so subsequent sensor uploads fuse without an
    # extra manual POST /ehr/priors round-trip.
    try:
        prior = build_ehr_prior(record)
        prior_dict = prior.to_dict()
        store.put_prior(patient_id, prior_dict.get("record_id") or record_id,
                        prior_dict)
    except PriorBuildError:
        pass


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = settings.api_key
    if expected and not (x_api_key and secrets.compare_digest(
            x_api_key.encode(), expected.encode())):
        raise StageError("auth", "invalid_api_key",
                         "missing or invalid X-API-Key", 401)


def _json_error(stage: str, code: str, message: str, status: int = 422,
                details: Optional[Dict[str, Any]] = None):
    return JSONResponse(status_code=status,
                        content=StageError(stage, code, message, status,
                                           details).to_dict())


def _compile(payload: EhrRecordRequest) -> Dict[str, Any]:
    has_structured = bool(payload.structured_static)
    has_ocr = bool(payload.tesseract_text or payload.easyocr_text)
    if has_structured and has_ocr:
        raise StageError("ehr", "intake_mode_conflict",
                         "supply exactly one intake mode: structured_static "
                         "or OCR text, not both", 422)
    care = (payload.care_context.model_dump(mode="json", exclude_none=True)
            if payload.care_context is not None else {})
    if care.get("bp_source") and not {"sbp", "dbp"} <= set(payload.structured_static or {}):
        raise StageError("ehr", "cuff_pair_required",
                         "A cuff source needs structured SBP and DBP in this same record.", 422)
    if payload.measurement_timestamp is not None and not 0 < payload.measurement_timestamp <= time.time():
        raise StageError("ehr", "invalid_time", "Supply a past or current measurement time.", 422)
    if not has_structured and not has_ocr and not care:
        raise StageError("ehr", "intake_mode_required",
                         "supply structured_static, OCR text or care_context", 422)
    try:
        record = compile_ehr_record(
            patient_id=payload.patient_id,
            record_id=payload.record_id,
            measurement_timestamp=payload.measurement_timestamp,
            tesseract_text=payload.tesseract_text,
            tesseract_conf=payload.tesseract_conf,
            easyocr_text=payload.easyocr_text,
            easyocr_conf=payload.easyocr_conf,
            structured_static=None if has_ocr else (payload.structured_static or {}),
            context=payload.context,
            source=payload.source,
        )
    except ValueError as exc:
        raise StageError("ehr", "record_compile_failed", str(exc), 422) from exc
    return _save_record(record.to_dict(), care)


def _prior_for(patient_id: str, record: Optional[Dict[str, Any]],
               record_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if record is not None:
        if record.get("status") != "validated":
            raise StageError("ehr", "prior_blocked",
                             "The BP prior requires a complete reviewed record.", 422)
        try:
            prior = build_ehr_prior(record)
        except PriorBuildError as exc:
            raise StageError("ehr", "prior_blocked", str(exc), 422,
                             {"record_id": record.get("record_id")}) from exc
        out = prior.to_dict()
        store.put_prior(patient_id, out.get("record_id") or
                        record.get("record_id") or "", out)
        return out
    if record_id is not None:
        stored = store.get_record(record_id)
        if stored is None or stored.get("patient_id") != patient_id:
            raise StageError("ehr", "record_not_found",
                             f"record {record_id!r} not found", 404)
        prior = _prior_for(patient_id, stored, None)
        return prior
    return store.get_prior(patient_id)


def _validated_record(raw: Dict[str, Any],
                      expected_patient: Optional[str] = None) -> Dict[str, Any]:
    """Validate a client-supplied record through the same schema contract.

    Status is recomputed from evidence (never trusted), so a raw dict cannot
    smuggle a `validated` record past `assess_status`.
    """
    try:
        record = EhrRecord.from_dict(raw)
    except (TypeError, ValueError) as exc:
        raise StageError("ehr", "record_invalid", str(exc), 422) from exc
    if expected_patient and record.patient_id != expected_patient:
        raise StageError(
            "ehr", "patient_mismatch",
            f"record belongs to {record.patient_id!r}, not {expected_patient!r}",
            422)
    out = record.to_dict()
    _check_record(out)
    return out


def _sensor_for(patient_id: str, req: FusionRequest) -> Dict[str, Any]:
    if req.sensor is not None:
        return req.sensor.model_dump()
    if req.sensor_upload_id is not None:
        row = uploads.get_upload(req.sensor_upload_id)
        if row is None:
            raise StageError("sensor", "upload_not_found",
                             "sensor upload not found", 404)
        if row["patient_id"] != patient_id:
            raise StageError("sensor", "patient_mismatch",
                             "sensor upload belongs to another patient", 422)
        if not row.get("observation"):
            raise StageError("sensor", "upload_not_processed",
                             "sensor upload has no processed result", 422)
        return row["observation"]
    if req.observation_id is not None:
        stored = store.get_observation(patient_id, req.observation_id)
        if stored is None:
            raise StageError("sensor", "observation_not_found",
                             "sensor observation not found", 404)
        return stored
    stored = store.latest_observation(patient_id)
    if stored is None:
        raise StageError("sensor", "observation_required",
                         "upload a binary packet or call /sensor/observe "
                         "first", 422)
    return stored


def _fusion(patient_id: str, req: FusionRequest,
            principal: Principal) -> Dict[str, Any]:
    patient = require_patient_access(principal, patient_id, scope="write")
    writer = patient if getattr(req, "include_report", True) else None
    record = (_validated_record(req.record, expected_patient=patient_id)
              if req.record is not None else None)
    if record is None and req.record_id is not None:
        record = store.get_record(req.record_id)
        if record is None or record.get("patient_id") != patient_id:
            raise StageError("ehr", "record_not_found",
                             f"record {req.record_id!r} not found", 404)
    if record is not None:
        _record_event(record)

    prior = req.prior.model_dump() if req.prior is not None else None
    prior_fallback_reason: Optional[str] = None
    if prior is None:
        try:
            prior = _prior_for(patient_id, record, req.record_id)
        except StageError as exc:
            # Allow demographic-only records (status == "rejected", e.g. only
            # age/sex/smoker with no cuff BP) to pivot cleanly to sensor-only
            # inference on /predict and /fuse; conflicting needs_review records
            # remain blocked, and POST /ehr/priors remains strictly 422.
            if (exc.code == "prior_blocked"
                    and isinstance(record, dict)
                    and record.get("status") == "rejected"):
                prior = None
                prior_fallback_reason = "insufficient_vitals"
            else:
                raise

    now = float(req.timestamp if req.timestamp is not None else time.time())

    # Score the requested capture. Never assimilate it a second time on /predict.
    if req.sensor is None:
        if req.sensor_upload_id is not None or req.observation_id is not None:
            sensor = _sensor_for(patient_id, req)
        else:
            twin_state = store.get_twin_state(patient_id)
            if (twin_state is not None and prior is None and
                    record is None and req.record_id is None and
                    store.latest_observation(patient_id) is None):
                state = State.from_dict(twin_state)
                source_record = record or {}
                bundle = _refresh_analysis(patient_id, state, source_record)
                bundle["report"] = with_care(bundle["report"], care_for(patient_id), patient=writer)
                pressures = {
                    key: value["value"]
                    for key, value in bundle["report"]["pressure"].items()
                }
                return {
                    "api_version": API_VERSION,
                    "patient_id": patient_id,
                    "fusion": {
                        "mean": state.theta_mean.tolist(),
                        "covariance": state.theta_cov.tolist(),
                        "quality": state.prior.quality if state.prior else 0.0,
                        "version": "twin-state-v1",
                        "provenance": {"mode": "event_twin"},
                        "pressures": pressures,
                        "plausible": True,
                    },
                    "pressures": pressures,
                    "plausible": True,
                    **bundle,
                    "validation_status": {"deterministic": "True"},
                }
            sensor = _sensor_for(patient_id, req)
    else:
        sensor = req.sensor.model_dump()

    try:
        result = auto_fuse_observation(
            patient_id, sensor, prior=prior, record=record, model=req.model,
            timestamp=now, use_cached_prior=False, skipped_reason=prior_fallback_reason)
    except (ValueError, KeyError, TypeError, ObservationError) as exc:
        raise StageError("fusion", "fusion_failed", str(exc), 422) from exc
    result["report"] = with_care(result["report"], care_for(patient_id), patient=writer)
    return {
        "api_version": API_VERSION, "patient_id": patient_id, **result,
        "validation_status": {"deterministic": "True"},
    }


def create_app() -> FastAPI:
    auth = [Depends(require_api_key)]
    app = FastAPI(title="CardioTwin", version=API_VERSION,
                  docs_url="/docs", redoc_url="/redoc")
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["X-Content-SHA256", "Content-Disposition", "Retry-After"],
            allow_credentials=False,
        )

    @app.middleware("http")
    async def _secure_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault(
            "Cache-Control", "no-store" if request.url.path.startswith(
                "/auth") else "no-cache")
        return response

    @app.exception_handler(StageError)
    async def _stage_error(_: Request, exc: StageError):
        return JSONResponse(status_code=exc.status_code,
                            content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        return _json_error("request", "validation_error",
                           "request body failed validation", 422,
                           {"errors": json.loads(
                               json.dumps(exc.errors(), default=str))})

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception):
        return _json_error("internal", "unexpected_error",
                           f"{type(exc).__name__}: {exc}", 500)

    app.include_router(auth_router.router)
    app.include_router(users_router.router)
    app.include_router(hospitals_router.router)
    app.include_router(patients_router.router)
    app.include_router(sensor_router.router)
    app.include_router(devices_router.router)
    app.include_router(edge_router.router)
    app.include_router(assistant_router.router)
    app.include_router(telemetry_router.router)
    app.include_router(notifications_router.router)

    @app.get("/health/live")
    def health_live():
        return liveness_status()

    @app.get("/health/ready")
    def health_ready():
        body = readiness_status()
        return JSONResponse(
            status_code=200 if body["ready"] else 503, content=body)

    @app.get("/health", response_model=HealthResponse)
    def health():
        return component_status()

    @app.post("/ehr/records", status_code=201, dependencies=auth)
    async def create_record(request: Request,
                            principal: Principal = Depends(get_principal)):
        content_type = request.headers.get("content-type", "")
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise StageError("ehr", "file_missing",
                                 "multipart upload needs a 'file' part", 422)
            content_type = str(getattr(upload, "content_type", "") or "")
            allowed = ("application/pdf", "image/png", "image/jpeg",
                       "image/tiff", "image/webp")
            if content_type and content_type not in allowed:
                raise StageError("ehr", "unsupported_document_type",
                                 "document must be PDF, PNG, JPEG, TIFF, or "
                                 "WebP", 415)
            data = await upload.read()
            limit = settings.max_upload_mb * 1024 * 1024
            if len(data) > limit:
                raise StageError("ehr", "file_too_large",
                                 f"upload exceeds {settings.max_upload_mb} MB",
                                 413)
            patient_id = str(form.get("patient_id") or "")
            if not patient_id:
                raise StageError("ehr", "patient_id_required",
                                 "multipart upload needs patient_id", 422)
            require_patient_access(principal, patient_id, scope="write")
            try:
                context = json.loads(str(form.get("context") or "{}"))
            except json.JSONDecodeError as exc:
                raise StageError("ehr", "invalid_context",
                                 f"context is not JSON: {exc}", 422) from exc
            ts = form.get("measurement_timestamp")
            try:
                record = compile_ehr_record(
                    patient_id=patient_id,
                    record_id=form.get("record_id") or None,
                    measurement_timestamp=float(ts) if ts else None,
                    document=data,
                    context=context,
                    source="ehr_upload")
            except ValueError as exc:
                raise StageError("ehr", "record_compile_failed", str(exc), 422) from exc
            return _save_record(record.to_dict())

        try:
            payload = EhrRecordRequest.model_validate(await request.json())
        except (json.JSONDecodeError, ValueError) as exc:
            raise StageError("request", "invalid_json", str(exc), 422) from exc
        require_patient_access(principal, payload.patient_id, scope="write")
        record = _compile(payload)
        return record

    @app.post("/ehr/priors", dependencies=auth, response_model=PriorResponse)
    def create_prior(payload: PriorRequest,
                     principal: Principal = Depends(get_principal)):
        record = (_validated_record(payload.record,
                                    expected_patient=payload.patient_id)
                  if payload.record is not None else None)
        patient_id = payload.patient_id
        if record is None and payload.record_id is not None:
            record = store.get_record(payload.record_id)
            if record is None or (patient_id and record.get("patient_id") != patient_id):
                raise StageError("ehr", "record_not_found",
                                 f"record {payload.record_id!r} not found", 404)
        if record is None:
            raise StageError("ehr", "record_required",
                             "supply record or record_id", 422)
        patient_id = patient_id or record.get("patient_id")
        require_patient_access(principal, patient_id, scope="write")
        if record.get("status") != "validated":
            raise StageError("ehr", "prior_blocked",
                             "The BP prior requires a complete reviewed record.", 422)
        if payload.record is not None and store.get_record(record["record_id"]) is None:
            store.put_record(record)
        _record_event(record)
        try:
            prior = (build_ehr_prior(record, as_of=payload.as_of)
                     if payload.as_of is not None else build_ehr_prior(record))
        except PriorBuildError as exc:
            raise StageError("ehr", "prior_blocked", str(exc), 422,
                             {"record_id": record.get("record_id")}) from exc
        out = prior.to_dict()
        store.put_prior(patient_id, out.get("record_id") or
                        record.get("record_id") or "", out)
        return out

    @app.post("/patients/{patient_id}/fuse", dependencies=auth,
              response_model=FusionResponse)
    def patient_fuse(patient_id: str, payload: FusionRequest,
                     principal: Principal = Depends(get_principal)):
        return _fusion(patient_id, payload, principal)

    @app.post("/patients/{patient_id}/predict", dependencies=auth,
              response_model=FusionResponse)
    def patient_predict(patient_id: str, payload: PredictRequest,
                        principal: Principal = Depends(get_principal)):
        result = _fusion(patient_id, payload, principal)
        if not payload.include_report:
            result.pop("report", None)
        return result

    @app.get("/patients/{patient_id}/care-plan", dependencies=auth)
    def patient_care_plan(patient_id: str, principal: Principal = Depends(get_principal)):
        require_patient_access(principal, patient_id, scope="read")
        return {"patient_id": patient_id, **care_for(patient_id)}

    @app.get("/patients/{patient_id}/analysis", dependencies=auth)
    def patient_analysis(patient_id: str, ai: bool = True,
                         principal: Principal = Depends(get_principal)):
        patient = require_patient_access(principal, patient_id, scope="read")
        report = store.get_report(patient_id)
        state = store.get_twin_state(patient_id)
        if report is None and state is None:
            raise StageError("analysis", "report_not_found",
                             "no report yet: call /predict first", 404)
        events = store.get_twin_events(patient_id)
        prognosis = assess_prognosis(events)
        plan = care_for(patient_id)
        enriched = with_care(report, plan, patient=patient if ai else None)
        ps = (enriched or {}).get("patient_summary") or {}
        val_status: Dict[str, Any] = {
            "deterministic": "True",
            "explanation_source": ps.get("source") or "deterministic_rules",
        }
        if ps.get("model"):
            val_status["explanation_model"] = ps["model"]
        return {
            "api_version": API_VERSION,
            "patient_id": patient_id,
            "report": enriched,
            "twin_state": state,
            "care_plan": plan,
            "state_kind": "longitudinal_filter",
            "event_count": len(events),
            "prognosis": prognosis,
            "validation_status": val_status,
        }

    @app.post("/patients/{patient_id}/agent/request",
              dependencies=auth, response_model=AgentResponse)
    def patient_agent_request(patient_id: str, payload: AgentRequest,
                              principal: Principal = Depends(get_principal)):
        return assistant.message(principal, patient_id, payload.text)

    return app


app = create_app()
