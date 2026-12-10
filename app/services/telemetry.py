"""Real-time telemetry WebSocket streaming & historical trends service."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Set

import numpy as np
from fastapi import WebSocket
from sqlalchemy import select

from app.db import session_scope
from app.errors import StageError
from app.persistence_models import PatientRow
from app.security.principal import Principal
from app.security.rbac import require_patient_access
from app.store import store
from physiology.numerical_windkessel import pressure_dict

logger = logging.getLogger("cardiotwin.telemetry")


class TelemetryConnectionManager:
    """Manages active WebSockets for real-time telemetry streaming."""

    def __init__(self) -> None:
        # patient_id -> set of active WebSockets
        self._connections: Dict[str, Set[WebSocket]] = {}
        # websocket -> role ("publisher" or "subscriber")
        self._roles: Dict[WebSocket, str] = {}

    async def connect(self, websocket: WebSocket, patient_id: str,
                      role: str = "subscriber") -> None:
        await websocket.accept()
        if patient_id not in self._connections:
            self._connections[patient_id] = set()
        self._connections[patient_id].add(websocket)
        self._roles[websocket] = role

    def disconnect(self, websocket: WebSocket, patient_id: str) -> None:
        if patient_id in self._connections:
            self._connections[patient_id].discard(websocket)
            if not self._connections[patient_id]:
                del self._connections[patient_id]
        self._roles.pop(websocket, None)

    async def broadcast(self, patient_id: str, message: Dict[str, Any],
                        sender: Optional[WebSocket] = None) -> int:
        """Relay message to all subscribers of patient_id."""
        receivers = self._connections.get(patient_id, set())
        delivered = 0
        dead: List[WebSocket] = []
        for ws in list(receivers):
            if ws == sender:
                continue
            # Only broadcast to subscribers (viewers/dashboards)
            if self._roles.get(ws) == "subscriber":
                try:
                    await ws.send_json(message)
                    delivered += 1
                except Exception:
                    dead.append(ws)
        for ws in dead:
            self.disconnect(ws, patient_id)
        return delivered

    def subscriber_count(self, patient_id: str) -> int:
        receivers = self._connections.get(patient_id, set())
        return sum(1 for ws in receivers if self._roles.get(ws) == "subscriber")

    def publisher_count(self, patient_id: str) -> int:
        receivers = self._connections.get(patient_id, set())
        return sum(1 for ws in receivers if self._roles.get(ws) == "publisher")


telemetry_manager = TelemetryConnectionManager()


# ---------------------------------------------------------------------------
# Historical vitals trends calculator
# ---------------------------------------------------------------------------

WINDOW_SECONDS: Dict[str, float] = {
    "24h": 86400.0,
    "7d": 7 * 86400.0,
    "30d": 30 * 86400.0,
}


def _round(value: Optional[float], digits: int = 1) -> Optional[float]:
    if value is None or math.isnan(value) or math.isinf(value):
        return None
    return round(float(value), digits)


def get_patient_trends(principal: Principal, patient_id: str,
                       window: str = "7d", resolution: str = "daily"
                       ) -> Dict[str, Any]:
    """Aggregate historical vitals into graph-ready buckets for UI charts."""
    require_patient_access(principal, patient_id, scope="read")

    window_sec = WINDOW_SECONDS.get(window, 7 * 86400.0)
    now = time.time()
    cutoff = now - window_sec

    # Retrieve stored observations
    observations = store.list_observations(patient_id, limit=500)

    # Filter within window
    filtered: List[Dict[str, Any]] = []
    for obs in observations:
        ts = float(obs.get("timestamp") or 0.0)
        if ts <= 0.0 and obs.get("capture_start_us"):
            ts = float(obs["capture_start_us"]) / 1_000_000.0
        if ts >= cutoff:
            filtered.append(obs)

    if not filtered:
        return {
            "patient_id": patient_id,
            "window": window,
            "resolution": resolution,
            "summary": {
                "total_observations": 0,
                "sbp_mean": None,
                "dbp_mean": None,
                "map_mean": None,
                "hr_mean": None,
            },
            "trends": [],
        }

    # Bucket observations by time key
    buckets: Dict[str, Dict[str, List[float]]] = {}
    timestamps: Dict[str, float] = {}

    for obs in filtered:
        ts = float(obs.get("timestamp") or 0.0)
        if ts <= 0.0 and obs.get("capture_start_us"):
            ts = float(obs["capture_start_us"]) / 1_000_000.0

        time_struct = time.gmtime(ts)
        if resolution == "hourly":
            bucket_key = time.strftime("%Y-%m-%d %H:00", time_struct)
            bucket_ts = time.mktime(time.strptime(bucket_key, "%Y-%m-%d %H:00"))
        else:  # daily
            bucket_key = time.strftime("%Y-%m-%d", time_struct)
            bucket_ts = time.mktime(time.strptime(bucket_key, "%Y-%m-%d"))

        if bucket_key not in buckets:
            buckets[bucket_key] = {"sbp": [], "dbp": [], "map": [], "hr": []}
            timestamps[bucket_key] = bucket_ts

        # Extract or simulate pressures from theta
        theta = obs.get("theta_mean")
        if theta and len(theta) >= 4:
            pressures = pressure_dict(float(theta[0]), float(theta[1]),
                                      float(theta[2]), float(theta[3]))
            buckets[bucket_key]["sbp"].append(pressures["SBP"])
            buckets[bucket_key]["dbp"].append(pressures["DBP"])
            buckets[bucket_key]["map"].append(pressures["MAP"])
            buckets[bucket_key]["hr"].append(float(theta[2]))
        elif "features" in obs:
            hr_feat = obs["features"].get("HR_bpm")
            if hr_feat is not None:
                buckets[bucket_key]["hr"].append(float(hr_feat))

    # Build sorted trends list
    trends: List[Dict[str, Any]] = []
    all_sbp, all_dbp, all_map, all_hr = [], [], [], []

    for bucket_key in sorted(buckets.keys()):
        b = buckets[bucket_key]
        sbp_vals = b["sbp"]
        dbp_vals = b["dbp"]
        map_vals = b["map"]
        hr_vals = b["hr"]

        all_sbp.extend(sbp_vals)
        all_dbp.extend(dbp_vals)
        all_map.extend(map_vals)
        all_hr.extend(hr_vals)

        trends.append({
            "timestamp": timestamps[bucket_key],
            "label": bucket_key,
            "count": max(len(sbp_vals), len(hr_vals)),
            "sbp_mean": _round(float(np.mean(sbp_vals))) if sbp_vals else None,
            "sbp_min": _round(float(np.min(sbp_vals))) if sbp_vals else None,
            "sbp_max": _round(float(np.max(sbp_vals))) if sbp_vals else None,
            "dbp_mean": _round(float(np.mean(dbp_vals))) if dbp_vals else None,
            "dbp_min": _round(float(np.min(dbp_vals))) if dbp_vals else None,
            "dbp_max": _round(float(np.max(dbp_vals))) if dbp_vals else None,
            "map_mean": _round(float(np.mean(map_vals))) if map_vals else None,
            "hr_mean": _round(float(np.mean(hr_vals))) if hr_vals else None,
            "hr_min": _round(float(np.min(hr_vals))) if hr_vals else None,
            "hr_max": _round(float(np.max(hr_vals))) if hr_vals else None,
        })

    return {
        "patient_id": patient_id,
        "window": window,
        "resolution": resolution,
        "summary": {
            "total_observations": len(filtered),
            "sbp_mean": _round(float(np.mean(all_sbp))) if all_sbp else None,
            "dbp_mean": _round(float(np.mean(all_dbp))) if all_dbp else None,
            "map_mean": _round(float(np.mean(all_map))) if all_map else None,
            "hr_mean": _round(float(np.mean(all_hr))) if all_hr else None,
        },
        "trends": trends,
    }


# ---------------------------------------------------------------------------
# Unified chronological timeline & CSV export (records + sensor captures)
# ---------------------------------------------------------------------------

TIMELINE_CSV_COLUMNS = (
    "timestamp_iso",
    "source",
    "sbp",
    "dbp",
    "map",
    "pp",
    "hr",
    "r",
    "c",
    "ptt_ms",
    "ecg_ppg_available",
    "bp_category",
)


def _iso_utc(ts: float) -> str:
    if ts <= 0.0:
        return ""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def _record_ts(rec: Dict[str, Any]) -> float:
    for key in ("timestamp", "recorded_at", "created_at"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    prov = rec.get("provenance") if isinstance(rec.get("provenance"), dict) else {}
    val = prov.get("created_at") or prov.get("timestamp")
    if isinstance(val, (int, float)) and val > 0:
        return float(val)
    return 0.0


def _num(val: Any) -> Optional[float]:
    if isinstance(val, dict) and "value" in val:
        val = val["value"]
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
        return None if (math.isnan(out) or math.isinf(out)) else out
    except (TypeError, ValueError):
        return None


def get_patient_timeline(principal: Principal, patient_id: str, *,
                         limit: int = 200) -> Dict[str, Any]:
    """Return a unified chronological timeline combining EHR cuffs and sensors."""
    from ehr.clinical_scores import bp_category, mean_arterial_pressure, pulse_pressure

    require_patient_access(principal, patient_id, scope="read")
    cap = max(1, min(int(limit), 1000))
    entries: List[Dict[str, Any]] = []

    for obs in store.list_observations(patient_id, limit=cap):
        if not isinstance(obs, dict):
            continue
        ts = float(obs.get("timestamp") or 0.0)
        if ts <= 0.0 and obs.get("capture_start_us"):
            ts = float(obs["capture_start_us"]) / 1_000_000.0
        features = obs.get("features") if isinstance(obs.get("features"), dict) else {}
        ptt = _num(features.get("PTT_ms"))
        if ptt is None:
            ptt = _num(features.get("ptt_mean"))
        theta = obs.get("theta_mean")
        sbp = _num(obs.get("sbp"))
        dbp = _num(obs.get("dbp"))
        map_v = None
        pp_v = None
        hr_v = _num(features.get("HR_bpm"))
        r_v = None
        c_v = None
        if isinstance(theta, (list, tuple)) and len(theta) >= 4:
            r_v = _num(theta[0])
            c_v = _num(theta[1])
            hr_v = _num(theta[2]) or hr_v
            sv_v = _num(theta[3])
            if None not in (r_v, c_v, hr_v, sv_v):
                p = pressure_dict(r_v, c_v, hr_v, sv_v)
                sbp = p["SBP"] if sbp is None else sbp
                dbp = p["DBP"] if dbp is None else dbp
                map_v = p["MAP"]
                pp_v = p["PP"]
        if sbp is not None and dbp is not None:
            if map_v is None:
                map_v = mean_arterial_pressure(sbp, dbp)
            if pp_v is None:
                pp_v = pulse_pressure(sbp, dbp)
        wp = obs.get("waveform_preview")
        has_strip = bool(obs.get("has_waveform_preview")) or bool(
            isinstance(wp, dict) and wp.get("ecg") and wp.get("ppg")
        )
        entries.append({
            "timestamp": ts,
            "timestamp_iso": _iso_utc(ts),
            "entry_id": obs.get("observation_id"),
            "source": str(obs.get("source") or "sensor"),
            "sbp": _round(sbp, 1),
            "dbp": _round(dbp, 1),
            "map": _round(map_v, 1),
            "pp": _round(pp_v, 1),
            "hr": _round(hr_v, 1),
            "r": _round(r_v, 3),
            "c": _round(c_v, 3),
            "ptt_ms": _round(ptt, 1),
            "ecg_ppg_available": has_strip,
            "bp_category": bp_category(sbp, dbp) if (sbp is not None and dbp is not None) else None,
        })

    for rec in store.list_records(patient_id, limit=cap):
        if not isinstance(rec, dict) or rec.get("status") == "needs_review":
            continue
        static = rec.get("static") if isinstance(rec.get("static"), dict) else {}
        vitals = rec.get("vitals") if isinstance(rec.get("vitals"), dict) else {}
        sbp = _num(static.get("sbp")) if "sbp" in static else _num(vitals.get("sbp"))
        dbp = _num(static.get("dbp")) if "dbp" in static else _num(vitals.get("dbp"))
        hr_v = (
            _num(static.get("heart_rate"))
            or _num(vitals.get("heart_rate"))
            or _num(vitals.get("hr"))
        )
        if sbp is None and dbp is None and hr_v is None:
            continue
        ts = _record_ts(rec)
        map_v = mean_arterial_pressure(sbp, dbp) if (sbp is not None and dbp is not None) else None
        pp_v = pulse_pressure(sbp, dbp) if (sbp is not None and dbp is not None) else None
        entries.append({
            "timestamp": ts,
            "timestamp_iso": _iso_utc(ts),
            "entry_id": rec.get("record_id"),
            "source": f"ehr:{rec.get('source') or 'cuff'}",
            "sbp": _round(sbp, 1),
            "dbp": _round(dbp, 1),
            "map": _round(map_v, 1),
            "pp": _round(pp_v, 1),
            "hr": _round(hr_v, 1),
            "r": None,
            "c": None,
            "ptt_ms": None,
            "ecg_ppg_available": False,
            "bp_category": bp_category(sbp, dbp) if (sbp is not None and dbp is not None) else None,
        })

    entries.sort(key=lambda item: float(item.get("timestamp") or 0.0))
    if len(entries) > cap:
        entries = entries[-cap:]
    return {
        "patient_id": patient_id,
        "count": len(entries),
        "entries": entries,
    }


def format_timeline_csv(timeline: Dict[str, Any]) -> str:
    """Serialize ``get_patient_timeline()`` output as RFC 4180 CSV text."""
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(TIMELINE_CSV_COLUMNS)
    for row in timeline.get("entries") or []:
        writer.writerow([
            "" if row.get(col) is None else row.get(col)
            for col in TIMELINE_CSV_COLUMNS
        ])
    return buf.getvalue()
