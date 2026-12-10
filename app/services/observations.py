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


def _decimate_peak_preserving(arr: np.ndarray, step: int) -> np.ndarray:
    """Downsample ECG while preserving sharp QRS R-wave/S-wave extrema per bin."""
    if step <= 1 or arr.size <= 2:
        return arr
    trimmed_len = (arr.size // step) * step
    if trimmed_len == 0:
        return arr[:1]
    blocks = arr[:trimmed_len].reshape(-1, step)
    baseline = float(np.median(arr[:trimmed_len]))
    idx = np.argmax(np.abs(blocks - baseline), axis=1)
    return blocks[np.arange(blocks.shape[0]), idx]


def _downsample_waveform(ecg_array: np.ndarray, ppg_array: np.ndarray,
                         fs: float, ecg_target_fs: float = 100.0,
                         ppg_target_fs: float = 50.0,
                         max_seconds: float = 30.0) -> Optional[Dict[str, Any]]:
    """Return a synchronized preview strip covering up to the full 30 s capture.

    Uses peak-preserving decimation at ~100 Hz for ECG (protecting sharp QRS
    amplitudes for 30 s AFib/rhythm review in the specialist profile) and ~50 Hz
    for lower-frequency optical PPG.
    """
    fs_f = float(fs)
    n = int(min(ecg_array.size, ppg_array.size))
    if fs_f <= 0.0 or n < 10:
        return None
    total_duration_s = round(float(n) / fs_f, 3)
    max_samples = min(n, max(10, int(round(fs_f * max_seconds))))
    ecg_seg = np.asarray(ecg_array[:max_samples], dtype=np.float64)
    ppg_seg = np.asarray(ppg_array[:max_samples], dtype=np.float64)
    if not (np.all(np.isfinite(ecg_seg)) and np.all(np.isfinite(ppg_seg))):
        return None
    ecg_step = max(1, int(round(fs_f / ecg_target_fs)))
    ppg_step = max(1, int(round(fs_f / ppg_target_fs)))
    ecg_ds = _decimate_peak_preserving(ecg_seg, ecg_step)
    ppg_ds = ppg_seg[::ppg_step]
    ecg_eff_fs = fs_f / float(ecg_step)
    ppg_eff_fs = fs_f / float(ppg_step)
    duration_s = round(float(len(ecg_ds)) / ecg_eff_fs, 3) if ecg_eff_fs > 0 else 0.0
    return {
        "fs_hz": round(ecg_eff_fs, 2),
        "ecg_fs_hz": round(ecg_eff_fs, 2),
        "ppg_fs_hz": round(ppg_eff_fs, 2),
        "native_fs_hz": round(fs_f, 2),
        "duration_s": duration_s,
        "total_duration_s": total_duration_s,
        "truncated": max_samples < n,
        "ecg": [round(float(v), 4) for v in ecg_ds],
        "ppg": [round(float(v), 4) for v in ppg_ds],
    }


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
        "waveform_preview": _downsample_waveform(ecg_array, ppg_array, fs),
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
