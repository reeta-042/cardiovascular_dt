"""
twin/edge_snapshot.py -- Layer 5 support (build README Stage 8).

The edge device is a deliberately dumb cache: it stores a compact slice of
the last known state and runs ONLY the shared sensor model + the exact
solver. No prior model, no filter, no medication/disease logic -- the cloud
keeps the real State and ships a fresh snapshot down whenever it syncs.

    save_snapshot(state)                cloud side: compact dict
    load_snapshot(data) -> EdgeState    edge side: minimal cache
    run_edge_fast_path(...)             edge side: observe -> simulate

Everything here is pure and deterministic (the edge cannot take a wall
clock for its own).

TODO(firmware): quantize sensor_observation's FeatureBackbone and port
zerod_model's solver to embedded C (the ESP32 target). OUT OF SCOPE for
this Python repo -- do not attempt the port here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from twin import sensor_observation
from twin.state_schema import THETA_NAMES, State, iso_from_ts, validate_timestamp
from twin.uncertainty import THETA_BOUNDS
from physiology.numerical_windkessel import is_plausible, simulate

__all__ = [
    "EdgeState",
    "STALE_AFTER_HOURS",
    "load_snapshot",
    "run_edge_fast_path",
    "save_snapshot",
]

# PLACEHOLDER: how long a cached state is trusted on the edge before the
# device should insist on a cloud sync. Not clinically derived -- needs a
# product decision informed by real device usage, not claimed here.
STALE_AFTER_HOURS = 24.0

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EdgeState:
    """The minimal cached belief the edge device is allowed to hold.

    theta_mean is a copy at save time, timestamp is when the cloud last
    touched this patient, model_version guards against mixing snapshots
    produced by a different backbone than the edge's own copy.
    """

    patient_id: str
    theta_mean: np.ndarray
    timestamp: float
    stale_after_hours: float = STALE_AFTER_HOURS
    model_version: str = ""

    def __post_init__(self) -> None:
        theta = np.asarray(self.theta_mean, dtype=np.float64).ravel()
        if theta.shape != (4,) or not np.all(np.isfinite(theta)):
            raise ValueError(f"theta_mean must be 4 finite values, got {theta!r}")
        if not np.all(theta >= THETA_BOUNDS[:, 0]) or \
                not np.all(theta <= THETA_BOUNDS[:, 1]):
            raise ValueError(f"theta_mean outside the physiological box: {theta}")
        object.__setattr__(self, "theta_mean", theta)
        object.__setattr__(self, "timestamp",
                           validate_timestamp(self.timestamp, "timestamp"))
        if self.stale_after_hours <= 0.0 or not math.isfinite(self.stale_after_hours):
            raise ValueError("stale_after_hours must be > 0 and finite")

    def age_hours(self, as_of: float) -> float:
        return max((float(as_of) - self.timestamp) / 3600.0, 0.0)

    def is_stale(self, as_of: float = 0.0) -> bool:
        """`as_of` is a timestamp supplied by the caller (the edge has no
        clock of its own); as_of=0 disables the wall-clock dependency and
        reports staleness against the snapshot's own age, i.e. False."""
        if as_of <= 0.0:
            return False
        return self.age_hours(as_of) > self.stale_after_hours

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "patient_id": self.patient_id,
            "timestamp": float(self.timestamp),
            "timestamp_iso": iso_from_ts(self.timestamp),
            "theta_mean": self.theta_mean.tolist(),
            "stale_after_hours": float(self.stale_after_hours),
            "model_version": self.model_version,
        }


def save_snapshot(state: State) -> Dict[str, Any]:
    """Cloud side: a patient State -> the compact cache handed to the edge.

    Deliberately drops theta_cov, dynamics and the prior: the edge should
    not be able to (and does not need to) re-derive the uncertainty story;
    the cloud re-syncs the real State. The covariance is NOT folded in --
    a snapshot is a point, not a posterior.
    """
    if not isinstance(state, State):
        raise ValueError(f"save_snapshot needs a State, got {type(state)!r}")
    return EdgeState(
        patient_id=state.patient_id,
        theta_mean=np.array(state.theta_mean, dtype=np.float64, copy=True),
        timestamp=float(state.last_updated),
        stale_after_hours=STALE_AFTER_HOURS,
        model_version=state.model_version,
    ).to_dict()


def load_snapshot(data: Dict[str, Any]) -> EdgeState:
    """Edge side: the dict that was synced down -> an EdgeState.

    Rejects a snapshot that is missing fields, has a theta outside the
    physiological box, or claims an unsupported schema.
    """
    if not isinstance(data, dict):
        raise ValueError(f"snapshot must be a dict, got {type(data)!r}")
    schema = data.get("schema_version")
    if schema != SCHEMA_VERSION:
        raise ValueError(f"unsupported snapshot schema_version {schema!r}")
    try:
        theta = np.asarray(data["theta_mean"], dtype=np.float64).ravel()
        ts = validate_timestamp(data["timestamp"], "timestamp")
        hours = float(data.get("stale_after_hours", STALE_AFTER_HOURS))
        return EdgeState(
            patient_id=str(data["patient_id"]),
            theta_mean=theta,
            timestamp=ts,
            stale_after_hours=hours,
            model_version=str(data.get("model_version", "")),
        )
    except KeyError as exc:
        raise ValueError(f"snapshot missing required field {exc.args[0]}") \
            from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid snapshot: {exc}") from exc


def run_edge_fast_path(edge: EdgeState, ecg: np.ndarray, ppg: np.ndarray,
                       fs: float, as_of: float = 0.0) -> Dict[str, Any]:
    """The whole edge pipeline: cached theta -> fresh sensor window ->
    exact solver -> an approximate BP reading.

    No prior, no filter, no dynamics -- by construction. Returns the
    observation, the pressures, and the staleness/plausibility flags so the
    edge can label what it shows. Raises ObservationError when the window
    cannot be trusted (the edge must not guess on broken signal).
    """
    from fusion.bayesian_fusion import MIN_QUALITY
    theta, obs_cov, quality = sensor_observation.observe(ecg, ppg, fs, return_quality=True)
    if quality < MIN_QUALITY:
        raise sensor_observation.ObservationError("Repeat the recording after checking contact.")
    x_bar = np.asarray(simulate(float(theta[0]), float(theta[1]),
                                float(theta[2]), float(theta[3])),
                       dtype=np.float64)
    return {
        "theta_obs": {name: float(theta[i])
                      for i, name in enumerate(THETA_NAMES)},
        "theta_obs_std": {name: float(np.sqrt(obs_cov[i, i]))
                          for i, name in enumerate(THETA_NAMES)},
        "pressure": {"SBP": float(x_bar[0]), "DBP": float(x_bar[1]),
                     "MAP": float(x_bar[2]), "PP": float(x_bar[3])},
        "physiologically_plausible": bool(is_plausible(x_bar)),
        "snapshot_age_hours": edge.age_hours(as_of) if as_of > 0.0 else 0.0,
        "stale": edge.is_stale(as_of),
        "mode": "sensor_only", "quality": quality, "clinically_validated": False,
        "note": ("Provisional local reading from this capture. The cached snapshot "
                 "is for age tracking only. Confirm BP with a validated cuff."),
    }