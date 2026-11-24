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
