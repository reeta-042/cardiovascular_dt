"""Sensor observation -> event-twin -> report orchestration."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, Optional

import numpy as np

from app.errors import StageError
from app.store import store
from ehr.prior_builder import build_ehr_prior, PriorBuildError
from fusion.bayesian_fusion import MIN_QUALITY, fuse
from physiology.numerical_windkessel import is_plausible, pressure_dict
from sensor.feature_extraction import FEATURE_NAMES, extract_features_one
from twin.analysis_layer import build_report
from twin.prognosis import assess as assess_prognosis
from twin.sensor_observation import (
    ObservationError,
    features_and_prior_to_theta,
    observe,
)
from twin.state_schema import Prior, SensorEstimateEvent, State


def latest_validated_record(
    patient_id: str,
    record_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Return the referenced or most recent validated EHR record for a patient."""
    if record_id:
        rec = store.get_record(str(record_id))
        if rec and rec.get("status") == "validated" and str(rec.get("patient_id")) == patient_id:
            return rec
    for rec in store.list_records(patient_id, limit=25):
        if rec.get("status") == "validated":
            return rec
    return None


def auto_fuse_observation(
    patient_id: str,
    observation: Dict[str, Any],
    *,
    prior: Optional[Dict[str, Any]] = None,
    record: Optional[Dict[str, Any]] = None,
    model: str = "cardiosynx",
    timestamp: Optional[float] = None,
    use_cached_prior: bool = True,
    skipped_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Run canonical fusion (cardiosynx v2b + Bayesian covariance, or sensor_only),
    solve exact Windkessel pressures, and persist latest fusion + analysis report.

    Leaves the event-sourced twin_state untouched so replay_twin_state() stays exact.
    """
    now = float(timestamp if timestamp is not None else observation.get("timestamp") or time.time())
    if not MIN_QUALITY <= float(observation["quality"]) <= 1:
        raise StageError("sensor", "insufficient_quality",
                         "Check sensor contact and repeat the recording.", 422)
    if prior is None and use_cached_prior:
        prior = store.get_prior(patient_id)
    capture = (observation.get("capture_start_us") or 0) / 1e6
    if capture:
        now = capture
        if prior is not None and not 0 < (prior.get("timestamp") or 0) < capture:
            prior, record, skipped_reason = None, None, "no_earlier_anchor"
        elif prior and prior.get("record_id"):
            anchor = store.get_record(prior["record_id"])
            if anchor and (anchor["patient_id"] != patient_id
                           or not 0 < anchor["measurement_timestamp"] < capture):
                prior, record, skipped_reason = None, None, "no_earlier_anchor"
            elif anchor:
                try:
                    prior = build_ehr_prior(anchor, as_of=capture).to_dict()
                except PriorBuildError:
                    prior, skipped_reason = None, "prior_blocked"
    if prior is not None and float(prior["quality"]) < MIN_QUALITY:
        prior, skipped_reason = None, "insufficient_prior_quality"
    if prior and record is None:
        record = latest_validated_record(patient_id, prior.get("record_id"))
    if capture and record and record.get("measurement_timestamp", 0) >= capture:
        record = None

    if prior is None:
        fused: Dict[str, Any] = {
            "mean": np.asarray(observation["theta_mean"], dtype=np.float64).tolist(),
            "covariance": np.asarray(observation["theta_cov"], dtype=np.float64).tolist(),
            "quality": float(observation["quality"]),
            "version": "sensor_only",
            "provenance": {
                "mode": "sensor_only",
                "model": "cardiosynx_sensor.ckpt",
            },
            "notes": ["sensor_only"],
        }
        if skipped_reason:
            fused["provenance"]["ehr_prior_skipped"] = skipped_reason
        model_version = "cardiosynx_sensor.ckpt"
        prior_obj = None
    else:
        result = fuse(
            np.asarray(prior["mean"], dtype=np.float64),
            np.asarray(prior["covariance"], dtype=np.float64),
            float(prior["quality"]),
            np.asarray(observation["theta_mean"], dtype=np.float64),
            np.asarray(observation["theta_cov"], dtype=np.float64),
            float(observation["quality"]),
            provenance={
                "mode": "bayesian",
                "prior_version": prior.get("version"),
                "prior_record_id": prior.get("record_id"),
                "prior_timestamp": prior.get("timestamp"),
                "prior_source": prior.get("source"),
                "sensor_source": observation.get("source"),
            },
        )
        fused = result.to_dict()
        model_version = "bayesian-fusion-v1"
        if model == "cardiosynx" and "features" in observation:
            feature_values = [observation["features"][name] for name in FEATURE_NAMES]
            cardiosynx_mean = features_and_prior_to_theta(
                feature_values,
                prior["mean"],
                prior["covariance"],
                prior["quality"],
            )
            fused["mean"] = cardiosynx_mean.tolist()
            fused["provenance"] = {
                **fused.get("provenance", {}),
                "mode": "cardiosynx_prior_aware",
                "model": "cardiosynx.ckpt",
            }
            fused.setdefault("notes", []).append(
                "CardioSynx predicted theta from ECG/PPG features and the "
                "EHR prior; Bayesian covariance is an uncalibrated proxy."
            )
            model_version = "cardiosynx.ckpt"
        prior_obj = Prior(
            mean=np.asarray(prior["mean"], dtype=np.float64),
            cov=np.asarray(prior["covariance"], dtype=np.float64),
            quality=float(prior["quality"]),
            version=str(prior.get("version") or "ehr-prior-v2-windkessel-calibrated"),
            timestamp=float(prior.get("timestamp") or now),
            source=str(prior.get("source") or "ehr"),
        )

    mean = np.asarray(fused["mean"], dtype=np.float64)
    cov = np.asarray(fused["covariance"], dtype=np.float64)
    pressures = pressure_dict(float(mean[0]), float(mean[1]), float(mean[2]), float(mean[3]))
    plausible = bool(is_plausible(np.array([
        pressures["SBP"], pressures["DBP"], pressures["MAP"], pressures["PP"],
    ])))

    report_state = State(
        patient_id=patient_id,
        theta_mean=mean,
        theta_cov=cov,
        last_updated=now,
        prior=prior_obj,
        model_version=model_version,
    )
    bundle = analysis_bundle(
        patient_id,
        report_state,
        rule_derived=(record or {}).get("ehr_derived") or {},
        static=(record or {}).get("static") or {},
    )
    fused["provenance"]["observation_id"] = observation.get("observation_id")
    fused["provenance"]["capture_start_us"] = observation.get("capture_start_us")
    fusion_out = dict(fused)
    fusion_out["pressures"] = pressures
    fusion_out["plausible"] = plausible
    fusion_out["patient_id"] = patient_id
    fusion_out["timestamp"] = now
    current = store.get_twin_state(patient_id)
    historical = bool(current and now < current["last_updated"])
    fusion_out["provenance"]["historical"] = historical
    bundle["report"]["estimate_provenance"] = dict(fusion_out["provenance"])
    if not historical:
        store.put_fusion(patient_id, fusion_out)
        store.put_report(patient_id, bundle["report"])
    return {
        "fusion": fusion_out,
        "pressures": pressures,
        "plausible": plausible,
        "hr_bpm": round(float(mean[2]), 1),
        "fusion_mode": str(fusion_out.get("provenance", {}).get("mode") or "sensor_only"),
        **bundle,
    }


def analysis_bundle(patient_id: str, state: State,
                    rule_derived: Optional[Dict[str, Any]] = None,
                    static: Optional[Dict[str, Any]] = None
                    ) -> Dict[str, Any]:
    report = build_report(state, rule_derived=rule_derived, static=static)
    prognosis = assess_prognosis(e for e in store.get_twin_events(patient_id)
                                 if e.timestamp <= state.last_updated)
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
    capture = (out["capture_start_us"] or 0) / 1e6 or out["timestamp"]
    if capture > out["timestamp"]:
        raise StageError("sensor", "future_capture", "Check the device clock and repeat.", 422)
    if quality < MIN_QUALITY:
        raise StageError("sensor", "insufficient_quality",
                         "Check sensor contact and repeat the recording.", 422)
    # Store the sensor likelihood exactly once, before conditioning on the
    # record. The event log can replay it without the original model or strip.
    current = store.get_twin_state(patient_id)
    out["historical"] = bool(current and capture < current["last_updated"])
    if not out["historical"]:
        store.apply_twin_event(SensorEstimateEvent(
            patient_id=patient_id, timestamp=capture,
            session_id=observation_id, source="cardiosynx_sensor.ckpt",
            quality={"feature_quality": float(quality)},
            theta_mean=theta, theta_cov=cov,
        ))
    try:
        auto = auto_fuse_observation(patient_id, out)
        out.update({key: auto[key] for key in
                    ("fusion_mode", "pressures", "hr_bpm", "plausible")})
        out["visit_theta"] = auto["fusion"]["mean"]
        out["prior_record_id"] = auto["fusion"]["provenance"].get("prior_record_id")
        out["estimate_provenance"] = auto["fusion"]["provenance"]
    except (ValueError, ObservationError, KeyError, TypeError):
        out["processing_status"] = "fusion_failed"
    store.put_observation(patient_id, out)
    return out


def theta_from_features(feature_values, prior_mean, prior_cov, prior_quality):
    return features_and_prior_to_theta(
        feature_values, prior_mean, prior_cov, prior_quality)
