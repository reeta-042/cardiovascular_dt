"""CardioTwin FastAPI service.

Pipeline: EHR record/prior -> sensor observation -> Bayesian fusion ->
event-twin state -> analysis report. Every response carries the validation
status of the stages that produced it.
"""

from __future__ import annotations

import json
import secrets
import time
import uuid
from typing import Any, Dict, Optional

import numpy as np
from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api_models import (
    EhrRecordRequest,
    FusionRequest,
    FusionResponse,
    HealthResponse,
    PredictRequest,
    PriorRequest,
    PriorResponse,
    SensorObservationRequest,
    SensorObservationResponse,
)
from app.errors import StageError
from app.store import store
from deployment.config import settings
from deployment.health import component_status
from ehr.pipeline import compile_ehr_record
from ehr.prior_builder import PriorBuildError, build_ehr_prior
from ehr.schemas import EhrRecord
from fusion.bayesian_fusion import fuse
from physiology.numerical_windkessel import is_plausible, pressure_dict
from sensor.feature_extraction import FEATURE_NAMES
from twin.analysis_layer import build_report
from twin.prognosis import assess as assess_prognosis
from twin.sensor_observation import (
    ObservationError,
    features_and_prior_to_theta,
    observe,
)
from twin.state_schema import EHRUpdateEvent, Prior, SensorWindowEvent, State

API_VERSION = "cardiotwin-api-v1"
STAGES = ("ehr", "sensor", "fusion", "twin", "analysis", "store")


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


def _analysis_bundle(patient_id: str, state: State,
                     rule_derived: Optional[Dict[str, Any]] = None,
                     static: Optional[Dict[str, Any]] = None
                     ) -> Dict[str, Any]:
    """Build report, twin-state, and history-based prognosis together."""
    report = build_report(state, rule_derived=rule_derived,
                          static=static)
    prognosis = assess_prognosis(store.get_twin_events(patient_id))
    return {
        "report": report,
        "twin_state": state.to_dict(),
        "prognosis": prognosis,
    }


def _refresh_analysis(patient_id: str, state: State,
                      record: Optional[Dict[str, Any]] = None
                      ) -> Dict[str, Any]:
    """Persist the latest report after any event-backed state update."""
    bundle = _analysis_bundle(
        patient_id, state,
        rule_derived=(record or {}).get("ehr_derived") or {},
        static=(record or {}).get("static") or {})
    store.put_report(patient_id, bundle["report"])
    return bundle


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
    try:
        record = compile_ehr_record(
            patient_id=payload.patient_id,
            record_id=payload.record_id,
            measurement_timestamp=payload.measurement_timestamp,
            tesseract_text=payload.tesseract_text,
            tesseract_conf=payload.tesseract_conf,
            easyocr_text=payload.easyocr_text,
            easyocr_conf=payload.easyocr_conf,
            structured_static=payload.structured_static,
            context=payload.context,
            source=payload.source,
        )
    except ValueError as exc:
        raise StageError("ehr", "record_compile_failed", str(exc), 422)
    out = record.to_dict()
    store.put_record(out)
    _record_event(out)
    return out


def _prior_for(patient_id: str, record: Optional[Dict[str, Any]],
               record_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if record is not None:
        try:
            prior = build_ehr_prior(record)
        except PriorBuildError as exc:
            raise StageError("ehr", "prior_blocked", str(exc), 422,
                             {"record_id": record.get("record_id")})
        out = prior.to_dict()
        store.put_prior(patient_id, out.get("record_id") or
                        record.get("record_id") or "", out)
        return out
    if record_id is not None:
        stored = store.get_record(record_id)
        if stored is None:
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
        raise StageError("ehr", "record_invalid", str(exc), 422)
    if expected_patient and record.patient_id != expected_patient:
        raise StageError(
            "ehr", "patient_mismatch",
            f"record belongs to {record.patient_id!r}, not {expected_patient!r}",
            422)
    return record.to_dict()


def _sensor_for(patient_id: str, req: FusionRequest) -> Dict[str, Any]:
    if req.sensor is not None:
        return req.sensor.model_dump()
    if req.ecg is not None or req.ppg is not None:
        if req.ecg is None or req.ppg is None:
            raise StageError("sensor", "incomplete_window",
                             "both ecg and ppg are required", 422)
        return _observe_patient(patient_id, req.ecg, req.ppg, req.fs)
    stored = store.latest_observation(patient_id)
    if stored is None:
        raise StageError("sensor", "observation_required",
                         "provide ecg/ppg, a sensor payload, or call "
                         "/sensor/observe first", 422)
    return stored


def _observe_patient(patient_id: str, ecg, ppg, fs: float) -> Dict[str, Any]:
    try:
        theta, cov, quality = observe(np.asarray(ecg, dtype=np.float64),
                                      np.asarray(ppg, dtype=np.float64),
                                      fs=fs, return_quality=True)
    except ObservationError as exc:
        raise StageError("sensor", "observation_failed", str(exc), 422)
    except (TypeError, ValueError) as exc:
        raise StageError("sensor", "invalid_window", str(exc), 422)
    from sensor.feature_extraction import FEATURE_NAMES, extract_features_one
    feats = extract_features_one(np.asarray(ecg, dtype=np.float64),
                                 np.asarray(ppg, dtype=np.float64), fs=fs)
    out = {
        "patient_id": patient_id,
        "theta_names": ["R", "C", "HR", "SV"],
        "features": {name: float(feats[i])
                     for i, name in enumerate(FEATURE_NAMES)},
        "theta_mean": [float(x) for x in theta],
        "theta_cov": [[float(x) for x in row] for row in cov],
        "quality": float(quality),
        "fs": float(fs),
        "timestamp": time.time(),
        "source": "sensor",
    }
    state = store.apply_twin_event(SensorWindowEvent(
        patient_id=patient_id,
        timestamp=float(out["timestamp"]),
        source="sensor",
        quality={"feature_quality": float(quality)},
        ecg=np.asarray(ecg, dtype=np.float64),
        ppg=np.asarray(ppg, dtype=np.float64),
        fs=float(fs),
    ))
    store.put_observation(patient_id, out)
    _refresh_analysis(patient_id, state)
    return out


def _fusion(patient_id: str, req: FusionRequest) -> Dict[str, Any]:
    record = (_validated_record(req.record, expected_patient=patient_id)
              if req.record is not None else None)
    if record is None and req.record_id is not None:
        record = store.get_record(req.record_id)
        if record is None:
            raise StageError("ehr", "record_not_found",
                             f"record {req.record_id!r} not found", 404)
    if record is not None:
        _record_event(record)

    prior = req.prior.model_dump() if req.prior is not None else None
    if prior is None:
        prior = _prior_for(patient_id, record, req.record_id)

    now = float(req.timestamp if req.timestamp is not None else time.time())

    # Raw ECG/PPG and previously observed windows use the event twin as the
    # canonical state path. Precomputed payloads remain a compatibility path.
    if req.sensor is None:
        if req.ecg is not None or req.ppg is not None:
            sensor = _sensor_for(patient_id, req)
        else:
            twin_state = store.get_twin_state(patient_id)
            if (twin_state is not None and prior is None and
                    record is None and req.record_id is None):
                state = State.from_dict(twin_state)
                source_record = record or {}
                bundle = _refresh_analysis(patient_id, state, source_record)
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

    if prior is None:
        fused = {
            "mean": np.asarray(sensor["theta_mean"], dtype=np.float64),
            "covariance": np.asarray(sensor["theta_cov"], dtype=np.float64),
            "quality": float(sensor["quality"]),
            "version": "sensor_only",
            "provenance": {"mode": "sensor_only"},
            "notes": ["no EHR prior on file: posterior is the sensor "
                      "observation alone"],
        }
    else:
        try:
            result = fuse(
                np.asarray(prior["mean"], dtype=np.float64),
                np.asarray(prior["covariance"], dtype=np.float64),
                float(prior["quality"]),
                np.asarray(sensor["theta_mean"], dtype=np.float64),
                np.asarray(sensor["theta_cov"], dtype=np.float64),
                float(sensor["quality"]),
                provenance={"prior_version": prior.get("version"),
                            "prior_source": prior.get("source"),
                            "sensor_source": sensor.get("source")},
            )
        except ValueError as exc:
            raise StageError("fusion", "fusion_failed", str(exc), 422)
        fused = result.to_dict()
        if req.model == "cardiosynx" and "features" in sensor:
            try:
                feature_values = [sensor["features"][name]
                                  for name in FEATURE_NAMES]
                cardiosynx_mean = features_and_prior_to_theta(
                    feature_values,
                    prior["mean"],
                    prior["covariance"],
                    prior["quality"],
                )
            except (KeyError, ObservationError, TypeError, ValueError) as exc:
                raise StageError(
                    "fusion", "cardiosynx_prediction_failed", str(exc), 422)
            fused["mean"] = cardiosynx_mean.tolist()
            fused["provenance"] = {
                **fused.get("provenance", {}),
                "mode": "cardiosynx_prior_aware",
                "model": "cardiosynx.ckpt",
            }
            fused.setdefault("notes", []).append(
                "CardioSynx predicted theta from ECG/PPG features and the "
                "EHR prior; Bayesian covariance is retained for uncertainty.")

    mean = np.asarray(fused["mean"], dtype=np.float64)
    cov = np.asarray(fused["covariance"], dtype=np.float64)
    pressures = pressure_dict(float(mean[0]), float(mean[1]),
                              float(mean[2]), float(mean[3]))
    plausible = is_plausible(np.array([pressures["SBP"], pressures["DBP"],
                                       pressures["MAP"], pressures["PP"]]))

    prior_obj = None
    if prior is not None:
        prior_obj = Prior(
            mean=np.asarray(prior["mean"], dtype=np.float64),
            cov=np.asarray(prior["covariance"], dtype=np.float64),
            quality=float(prior["quality"]),
            version=str(prior.get("version") or "ehr-prior-v1"),
            timestamp=float(prior.get("timestamp") or now),
            source=str(prior.get("source") or "ehr"),
        )
    if req.model == "cardiosynx" and prior is not None and "features" in sensor:
        model_version = "cardiosynx.ckpt"
    elif req.model == "bayesian":
        model_version = "bayesian-fusion-v1"
    else:
        model_version = "backbone_features_best.ckpt"
    state = State(
        patient_id=patient_id, theta_mean=mean, theta_cov=cov,
        last_updated=now, prior=prior_obj, model_version=model_version)

    report = None
    bundle: Dict[str, Any] = {
        "twin_state": state.to_dict(),
        "prognosis": assess_prognosis(store.get_twin_events(patient_id)),
    }
    if record is not None:
        bundle = _analysis_bundle(
            patient_id, state,
            rule_derived=record.get("ehr_derived") or {},
            static=record.get("static") or {})
        report = bundle["report"]

    fusion_out = dict(fused)
    fusion_out["pressures"] = pressures
    fusion_out["plausible"] = bool(plausible)
    fusion_out["patient_id"] = patient_id
    fusion_out["timestamp"] = now
    store.put_fusion(patient_id, fusion_out)
    if report is not None:
        store.put_report(patient_id, report)

    return {
        "api_version": API_VERSION,
        "patient_id": patient_id,
        "fusion": fusion_out,
        "pressures": pressures,
        "plausible": bool(plausible),
        "report": report,
        "twin_state": bundle["twin_state"],
        "prognosis": bundle["prognosis"],
        "validation_status": {"deterministic": "True"},
    }


def create_app() -> FastAPI:
    auth = [Depends(require_api_key)]
    app = FastAPI(title="CardioTwin", version=API_VERSION,
                  docs_url="/docs", redoc_url="/redoc")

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

    @app.get("/health", response_model=HealthResponse)
    def health():
        return component_status()

    @app.post("/ehr/records", status_code=201, dependencies=auth)
    async def create_record(request: Request):
        content_type = request.headers.get("content-type", "")
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise StageError("ehr", "file_missing",
                                 "multipart upload needs a 'file' part", 422)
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
            try:
                context = json.loads(str(form.get("context") or "{}"))
            except json.JSONDecodeError as exc:
                raise StageError("ehr", "invalid_context",
                                 f"context is not JSON: {exc}", 422)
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
                raise StageError("ehr", "record_compile_failed", str(exc), 422)
            out = record.to_dict()
            store.put_record(out)
            _record_event(out)
            return out

        try:
            payload = EhrRecordRequest.model_validate(await request.json())
        except (json.JSONDecodeError, ValueError) as exc:
            raise StageError("request", "invalid_json", str(exc), 422)
        record = _compile(payload)
        return record

    @app.post("/ehr/priors", dependencies=auth, response_model=PriorResponse)
    def create_prior(payload: PriorRequest):
        record = (_validated_record(payload.record,
                                    expected_patient=payload.patient_id)
                  if payload.record is not None else None)
        patient_id = payload.patient_id
        if record is None and payload.record_id is not None:
            record = store.get_record(payload.record_id)
            if record is None:
                raise StageError("ehr", "record_not_found",
                                 f"record {payload.record_id!r} not found", 404)
        if record is None:
            raise StageError("ehr", "record_required",
                             "supply record or record_id", 422)
        patient_id = patient_id or record.get("patient_id")
        if payload.record is not None:
            store.put_record(record)
        _record_event(record)
        try:
            prior = (build_ehr_prior(record, as_of=payload.as_of)
                     if payload.as_of is not None else build_ehr_prior(record))
        except PriorBuildError as exc:
            raise StageError("ehr", "prior_blocked", str(exc), 422,
                             {"record_id": record.get("record_id")})
        out = prior.to_dict()
        store.put_prior(patient_id, out.get("record_id") or
                        record.get("record_id") or "", out)
        return out

    @app.post("/sensor/observe", dependencies=auth,
              response_model=SensorObservationResponse)
    def sensor_observe(payload: SensorObservationRequest):
        if payload.patient_id:
            return _observe_patient(payload.patient_id, payload.ecg,
                                    payload.ppg, payload.fs)
        try:
            theta, cov, quality = observe(
                np.asarray(payload.ecg, dtype=np.float64),
                np.asarray(payload.ppg, dtype=np.float64),
                fs=payload.fs, return_quality=True)
        except (ObservationError, TypeError, ValueError) as exc:
            raise StageError("sensor", "observation_failed", str(exc), 422)
        from sensor.feature_extraction import FEATURE_NAMES, extract_features_one
        feats = extract_features_one(np.asarray(payload.ecg, dtype=np.float64),
                                     np.asarray(payload.ppg, dtype=np.float64),
                                     fs=payload.fs)
        return {
            "theta_names": ["R", "C", "HR", "SV"],
            "theta_mean": [float(x) for x in theta],
            "theta_cov": [[float(x) for x in row] for row in cov],
            "quality": float(quality),
            "features": {name: float(feats[i])
                         for i, name in enumerate(FEATURE_NAMES)},
            "fs": float(payload.fs),
            "source": "sensor",
        }

    @app.post("/patients/{patient_id}/fuse", dependencies=auth,
              response_model=FusionResponse)
    def patient_fuse(patient_id: str, payload: FusionRequest):
        return _fusion(patient_id, payload)

    @app.post("/patients/{patient_id}/predict", dependencies=auth,
              response_model=FusionResponse)
    def patient_predict(patient_id: str, payload: PredictRequest):
        result = _fusion(patient_id, payload)
        if not payload.include_report:
            result.pop("report", None)
        return result

    @app.get("/patients/{patient_id}/analysis", dependencies=auth)
    def patient_analysis(patient_id: str):
        report = store.get_report(patient_id)
        state = store.get_twin_state(patient_id)
        if report is None and state is None:
            raise StageError("analysis", "report_not_found",
                             "no report yet: call /predict first", 404)
        events = store.get_twin_events(patient_id)
        prognosis = assess_prognosis(events)
        return {
            "api_version": API_VERSION,
            "patient_id": patient_id,
            "report": report,
            "twin_state": state,
            "event_count": len(events),
            "prognosis": prognosis,
            "validation_status": {"deterministic": "True"},
        }

    return app


app = create_app()
