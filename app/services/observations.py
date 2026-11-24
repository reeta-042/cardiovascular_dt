"""Sensor observation -> event-twin -> report orchestration."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Optional

import numpy as np

from app.errors import StageError
from app.store import store
from sensor.feature_extraction import FEATURE_NAMES, extract_features_one
from twin.analysis_layer import build_report
from twin.prognosis import assess as assess_prognosis
from twin.sensor_observation import (
    ObservationError,
    features_and_prior_to_theta,
    observe,
)
from twin.state_schema import SensorWindowEvent, State


def analysis_bundle(patient_id: str, state: State,
                    rule_derived: Optional[Dict[str, Any]] = None,
                    static: Optional[Dict[str, Any]] = None
                    ) -> Dict[str, Any]:
    report = build_report(state, rule_derived=rule_derived, static=static)
    prognosis = assess_prognosis(store.get_twin_events(patient_id))
    return {
        "report": report,
        "twin_state": state.to_dict(),
        "prognosis": prognosis,
    }


def refresh_analysis(patient_id: str, state: State,
                     record: Optional[Dict[str, Any]] = None
                     ) -> Dict[str, Any]:
    bundle = analysis_bundle(
        patient_id, state,
        rule_derived=(record or {}).get("ehr_derived") or {},
        static=(record or {}).get("static") or {})
    store.put_report(patient_id, bundle["report"])
    return bundle


def observe_patient(patient_id: str, ecg, ppg, fs: float, *,
                    packet_meta: Optional[Dict[str, Any]] = None
                    ) -> Dict[str, Any]:
    ecg_array = np.asarray(ecg, dtype=np.float64)
    ppg_array = np.asarray(ppg, dtype=np.float64)
    if ecg_array.size == 0 or ppg_array.size == 0:
        raise StageError("sensor", "missing_channel",
                         "both ECG and PPG channels are required", 422)
    try:
        theta, cov, quality = observe(ecg_array, ppg_array, fs=fs,
                                      return_quality=True)
    except ObservationError as exc:
        raise StageError("sensor", "observation_failed", str(exc), 422) from exc
    except (TypeError, ValueError) as exc:
        raise StageError("sensor", "invalid_window", str(exc), 422) from exc
    feats = extract_features_one(ecg_array, ppg_array, fs=fs)
    observation_id = str(uuid.uuid4())
    packet_meta = packet_meta or {}
    out = {
        "observation_id": observation_id,
        "upload_id": packet_meta.get("upload_id"),
        "packet_id": packet_meta.get("packet_id"),
        "device_id": packet_meta.get("device_id"),
        "capture_start_us": packet_meta.get("capture_start_us"),
        "sample_rate_hz": packet_meta.get("sample_rate_hz"),
        "packet_sha256": packet_meta.get("packet_sha256"),
        "packet_format_version": packet_meta.get("format_version"),
        "channels": packet_meta.get("channels", ["ecg", "ppg"]),
        "duration_seconds": packet_meta.get(
            "duration_seconds", float(max(ecg_array.size, ppg_array.size))
            / float(fs)),
        "processing_status": "processed",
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
    state = None
    if (store.get_twin_state(patient_id) is not None
            or store.get_prior(patient_id) is not None):
        state = store.apply_twin_event(SensorWindowEvent(
            patient_id=patient_id,
            timestamp=float(out["timestamp"]),
            source="sensor",
            quality={"feature_quality": float(quality)},
            ecg=ecg_array,
            ppg=ppg_array,
            fs=float(fs),
        ))
    store.put_observation(patient_id, out)
    if state is not None:
        refresh_analysis(patient_id, state)
    return out


def theta_from_features(feature_values, prior_mean, prior_cov, prior_quality):
    return features_and_prior_to_theta(
        feature_values, prior_mean, prior_cov, prior_quality)
