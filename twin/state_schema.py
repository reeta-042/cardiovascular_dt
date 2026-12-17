"""
twin/state_schema.py -- the data contracts of the event twin.

Everything that crosses a layer boundary in this system is defined here:
the patient `State` (Layer 1/3 record), the `Prior` produced by Layer 1,
and the four supported event types. Nothing else in `twin/` invents its own
ad-hoc dicts.

Design rules enforced IN THIS MODULE (not by convention):
  * theta = [R, C, HR, SV] must stay inside the physiological box defined
    once in zerod_scripts/zerod_model.py;
  * covariances must be symmetric positive semi-definite (the UKF factorizes
    them);
  * at most ONE dynamic state may be active at a time (identifiability
    guardrail, build README section 2) -- and you cannot switch directly from
    one active state to another, you must deactivate first;
  * event timestamps must be finite, non-negative, and ordered per patient
    (checked here as a pure function, enforced by event_store.py);
  * absurd/implausible physiological values are rejected at construction.

Timestamps are UTC epoch seconds (float, authoritative) and are also rendered
as ISO-8601 in `to_dict()` for the JSON event envelope described in
EVENT_TWIN_ARCHITECTURE.md.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, ClassVar, Dict, Optional, Type

import numpy as np

from physiology.numerical_windkessel import THETA_NAMES

from twin.uncertainty import THETA_BOUNDS, is_psd, symmetrize

# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------
SCHEMA_VERSION = 1

# Reported in every analysis report so a number can be traced to the
# checkpoint that produced it.
MODEL_VERSION = "cardiosynx.ckpt"

# The ONLY values `State.active_dynamic_state` may take. "medication" is the
# only one implemented so far; the other two are documented stubs
# (build README Stage 5) that the schema accepts but state_transition refuses
# to activate until the medication path is validated end to end.
DYNAMIC_STATES: tuple = ("medication", "vascular_tone", "disease_progression")

# The subset of DYNAMIC_STATES that is defined but NOT implemented. The
# constructor accepts them (a record round-trip must not lose data) but
# set_dynamic_state() refuses to activate them -- you cannot turn on a model
# that does not exist yet (build README Stage 5).
STUB_DYNAMIC_STATES: tuple = ("vascular_tone", "disease_progression")

# Physiological plausibility for a cuff/blood-pressure pair. Mirrors the
# OCR sanity ranges in ehr_scripts/ocr_extractor.py VALID_RANGES (kept local
# so the core schema does not depend on the OCR module).
CUFF_SBP_RANGE = (60.0, 260.0)
CUFF_DBP_RANGE = (30.0, 180.0)
CUFF_PULSE_PRESSURE_RANGE = (10.0, 150.0)

# A sensor window must be at least this long (seconds) for R-peak detection,
# PTT estimation and the 12-feature extractor to mean anything.
MIN_WINDOW_SECONDS = 1.0

# Event type strings (the JSON `event_type` field).
EVENT_SENSOR_WINDOW = "sensor_window"
EVENT_SENSOR_ESTIMATE = "sensor_estimate"
EVENT_CUFF = "cuff_event"
EVENT_MEDICATION = "medication_event"
EVENT_EHR_UPDATE = "ehr_update"


# --------------------------------------------------------------------------
# small validators / converters (single implementation, reused everywhere)
# --------------------------------------------------------------------------
def validate_timestamp(value: Any, name: str = "timestamp") -> float:
    """Epoch seconds must be a finite, non-negative number."""
    try:
        ts = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(ts) or ts < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return ts


def now() -> float:
    """Current UTC time as epoch seconds (single clock source for the twin)."""
    return time.time()


def iso_from_ts(ts: float) -> str:
    """UTC epoch seconds -> ISO-8601 string ending in 'Z'."""
    return datetime.fromtimestamp(validate_timestamp(ts), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def ts_from_iso(text: str) -> float:
    """ISO-8601 (with or without 'Z') -> UTC epoch seconds."""
    if not isinstance(text, str) or not text:
        raise ValueError(f"ISO timestamp must be a non-empty string, got {text!r}")
    cleaned = text.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"unparseable ISO timestamp: {text!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return validate_timestamp(dt.timestamp())


def assert_ordered(existing_last: Optional[float], candidate: float,
                    allow_equal: bool = True) -> float:
    """Per-patient ordering rule: an event may not be dated in the past.

    Pure function so both the store and the engine can enforce it (build
    README Stage 1: "reject out-of-order timestamps per patient").
    Equal timestamps are allowed (several events can share a second); the
    store breaks ties by insertion sequence.
    """
    ts = validate_timestamp(candidate)
    if existing_last is None:
        return ts
    last = validate_timestamp(existing_last, "existing_last")
    if (ts < last) or (ts == last and not allow_equal):
        raise ValueError(
            f"out-of-order event: candidate {ts} precedes last recorded {last}"
        )
    return ts


def _validate_patient_id(value: Any, name: str = "patient_id") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _validate_theta_mean(value: Any, name: str = "theta_mean") -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc
    if arr.shape != (4,):
        raise ValueError(f"{name} must have shape (4,) = [R, C, HR, SV], got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values: {arr}")
    lo, hi = THETA_BOUNDS[:, 0], THETA_BOUNDS[:, 1]
    tol = 1e-6
    if np.any(arr < lo - tol) or np.any(arr > hi + tol):
        raise ValueError(
            f"{name} outside physiological box: {dict(zip(THETA_NAMES, arr))} "
            f"not in {[ (float(l), float(h)) for l, h in zip(lo, hi) ]}"
        )
    return arr


def _validate_cov(value: Any, name: str = "cov") -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if arr.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if not is_psd(arr, tol=1e-7):
        raise ValueError(f"{name} must be symmetric positive semi-definite")
    return symmetrize(arr)


def _validate_unit_interval(value: Any, name: str) -> float:
    v = float(value)
    if not math.isfinite(v) or not (0.0 <= v <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return v


def _validate_flat_dict(value: Any, name: str, allow_empty: bool = True) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a dict, got {type(value).__name__}")
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(f"{name} keys must be strings, got {key!r}")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"{name}[{key!r}] is not finite: {item!r}")
        if isinstance(item, np.ndarray) and not np.all(np.isfinite(item.astype(np.float64))):
            raise ValueError(f"{name}[{key!r}] contains non-finite values")
    if not allow_empty and not value:
        raise ValueError(f"{name} must not be empty")
    return dict(value)


# ==========================================================================
# Layer 1 output
# ==========================================================================
@dataclass(eq=False)
class Prior:
    """R/C prior distribution produced by twin/prior_model.py (Layer 1).

    `mean`/`cov` cover the FULL theta vector so the filter can consume them
    directly; only R and C are actually informed by the EHR (HR comes from
    the record's heart_rate when present, SV stays near the population
    centre with a very wide variance -- the prior must NOT pretend to know
    stroke volume).

    `base_cov` is the covariance as it was when the record was created, and
    `cov` is that same covariance widened for calibration age (a cuff reading
    gets less trustworthy as weeks go by). Keeping both makes the widening
    idempotent: repeated ageing always derives from `base_cov`, so asking
    twice for the same moment cannot compound. See
    twin/prior_model.age_widened().
    """

    mean: np.ndarray
    cov: np.ndarray
    quality: float
    version: str
    timestamp: float
    source: str = "ehr_prior"
    base_cov: Optional[np.ndarray] = None

    def __post_init__(self):
        self.mean = _validate_theta_mean(self.mean, "prior.mean")
        self.cov = _validate_cov(self.cov, "prior.cov")
        if self.base_cov is None:
            self.base_cov = np.array(self.cov, dtype=np.float64, copy=True)
        else:
            self.base_cov = _validate_cov(self.base_cov, "prior.base_cov")
        self.quality = _validate_unit_interval(self.quality, "prior.quality")
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("prior.version must be a non-empty string")
        self.timestamp = validate_timestamp(self.timestamp, "prior.timestamp")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("prior.source must be a non-empty string")

    @property
    def r_prior_mean(self) -> float:
        return float(self.mean[0])

    @property
    def c_prior_mean(self) -> float:
        return float(self.mean[1])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "cov": self.cov.tolist(),
            "base_cov": self.base_cov.tolist(),
            "quality": self.quality,
            "version": self.version,
            "timestamp": self.timestamp,
            "timestamp_iso": iso_from_ts(self.timestamp),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Prior":
        if "timestamp" in data:
            timestamp = data["timestamp"]
        elif "timestamp_iso" in data:
            timestamp = ts_from_iso(data["timestamp_iso"])
        else:
            raise ValueError("prior dict needs 'timestamp' or 'timestamp_iso'")
        base_cov = data.get("base_cov")
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float64),
            cov=np.asarray(data["cov"], dtype=np.float64),
            base_cov=(np.asarray(base_cov, dtype=np.float64)
                      if base_cov is not None else None),
            quality=data["quality"],
            version=data["version"],
            timestamp=timestamp,
            source=data.get("source", "ehr_prior"),
        )


# ==========================================================================
# patient state (Layer 1 record + Layer 3 filtered estimate)
# ==========================================================================
@dataclass(eq=False)
class State:
    """The twin's belief about one patient at one instant.

    Attributes
    ----------
    theta_mean, theta_cov : filtered estimate of [R, C, HR, SV] and its
        covariance. theta_cov is the filter's UNCERTAINTY, not the prior's.
    last_updated : epoch seconds of the last filter update (drives the
        time-drift term in state_transition.py).
    active_dynamic_state : None | "medication" | "vascular_tone" |
        "disease_progression" -- at most one, enforced here.
    med_effect : the medication effect variable E (only meaningful while
        active_dynamic_state == "medication"; forced to 0 otherwise).
    prior : the most recent Layer-1 output for this patient (stored in the
        patient's state record, build README section 1).
    """

    patient_id: str
    theta_mean: np.ndarray
    theta_cov: np.ndarray
    last_updated: float
    active_dynamic_state: Optional[str] = None
    med_effect: float = 0.0
    session_id: Optional[str] = None
    prior: Optional[Prior] = None
    model_version: str = MODEL_VERSION
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        self.patient_id = _validate_patient_id(self.patient_id)
        self.theta_mean = _validate_theta_mean(self.theta_mean)
        self.theta_cov = _validate_cov(self.theta_cov, "theta_cov")
        self.last_updated = validate_timestamp(self.last_updated, "last_updated")

        if self.active_dynamic_state is not None:
            if self.active_dynamic_state not in DYNAMIC_STATES:
                raise ValueError(
                    f"active_dynamic_state must be one of None/{list(DYNAMIC_STATES)}, "
                    f"got {self.active_dynamic_state!r}"
                )
        if not isinstance(self.med_effect, (int, float)) or not math.isfinite(float(self.med_effect)):
            raise ValueError(f"med_effect must be a finite number, got {self.med_effect!r}")
        self.med_effect = float(self.med_effect)
        if self.med_effect < 0.0:
            raise ValueError(f"med_effect must be non-negative, got {self.med_effect}")
        if self.active_dynamic_state is None and self.med_effect != 0.0:
            raise ValueError(
                "med_effect must be 0 when no dynamic state is active "
                "(deactivate via set_dynamic_state(None))"
            )
        if self.active_dynamic_state not in (None, "medication") and self.med_effect != 0.0:
            raise ValueError(
                f"med_effect is only defined for the medication state, "
                f"but active_dynamic_state={self.active_dynamic_state!r}"
            )

        if self.session_id is not None:
            self.session_id = _validate_patient_id(self.session_id, "session_id")
        if self.prior is not None and not isinstance(self.prior, Prior):
            raise ValueError("prior must be a Prior instance or None")
        if not isinstance(self.model_version, str) or not self.model_version:
            raise ValueError("model_version must be a non-empty string")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version}")

    # -- the identifiability guardrail ----------------------------------
    def set_dynamic_state(self, name: Optional[str]) -> "State":
        """Activate (or deactivate) the single dynamic state, in place.

        Guardrail: exactly one at a time, and no direct hand-off from one
        active state to another -- you must deactivate first. This is the
        schema-level enforcement the build README asks for ("here, at the
        schema level, not just by convention").
        """
        if name == self.active_dynamic_state:
            return self
        if name is not None:
            if name not in DYNAMIC_STATES:
                raise ValueError(f"unknown dynamic state {name!r}; allowed: {list(DYNAMIC_STATES)}")
            if self.active_dynamic_state is not None:
                raise ValueError(
                    f"guardrail: cannot activate {name!r} while "
                    f"{self.active_dynamic_state!r} is active -- deactivate first "
                    f"(only ONE dynamic state may be active at a time)"
                )
            if name in STUB_DYNAMIC_STATES:
                raise ValueError(
                    f"dynamic state {name!r} is a documented stub "
                    f"(defined, not implemented) -- it cannot be activated "
                    f"until the medication path is validated end to end "
                    f"(build README Stage 5)"
                )
        else:
            self.med_effect = 0.0
        self.active_dynamic_state = name
        return self

    # -- Layer 1 record ---------------------------------------------------
    def set_prior(self, prior: Prior) -> "State":
        if not isinstance(prior, Prior):
            raise ValueError("prior must be a Prior instance")
        self.prior = prior
        return self

    def theta_dict(self) -> Dict[str, float]:
        return {name: float(self.theta_mean[i]) for i, name in enumerate(THETA_NAMES)}

    def copy(self) -> "State":
        return State.from_dict(self.to_dict())

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "session_id": self.session_id,
            "theta_mean": self.theta_mean.tolist(),
            "theta_cov": self.theta_cov.tolist(),
            "last_updated": self.last_updated,
            "last_updated_iso": iso_from_ts(self.last_updated),
            "active_dynamic_state": self.active_dynamic_state,
            "med_effect": self.med_effect,
            "prior": self.prior.to_dict() if self.prior is not None else None,
            "model_version": self.model_version,
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "State":
        prior_data = data.get("prior")
        return cls(
            patient_id=data["patient_id"],
            theta_mean=np.asarray(data["theta_mean"], dtype=np.float64),
            theta_cov=np.asarray(data["theta_cov"], dtype=np.float64),
            last_updated=data["last_updated"],
            active_dynamic_state=data.get("active_dynamic_state"),
            med_effect=data.get("med_effect", 0.0),
            session_id=data.get("session_id"),
            prior=Prior.from_dict(prior_data) if prior_data else None,
            model_version=data.get("model_version", MODEL_VERSION),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
        )


def state_from_prior(patient_id: str, prior: Prior, timestamp: float,
                     session_id: Optional[str] = None) -> State:
    """Seed a brand-new patient state from its Layer-1 prior.

    Used on onboarding and whenever a patient has no sensor data yet: the
    filter starts exactly where the EHR told it to, with the prior's (wide)
    covariance.
    """
    return State(
        patient_id=patient_id,
        theta_mean=np.array(prior.mean, dtype=np.float64, copy=True),
        theta_cov=np.array(prior.cov, dtype=np.float64, copy=True),
        last_updated=validate_timestamp(timestamp),
        session_id=session_id,
        prior=prior,
    )


# ==========================================================================
# events
# ==========================================================================
@dataclass(eq=False)
class Event:
    """Common event envelope (EVENT_TWIN_ARCHITECTURE.md, "Event envelope").

    Subclasses add payload fields. Payload fields MUST all have defaults
    (a dataclass limitation: fields with defaults cannot be followed by
    fields without them), so `validate()` rejects missing payloads instead.
    """

    patient_id: str
    timestamp: float
    session_id: Optional[str] = None
    source: str = "unknown"
    schema_version: int = SCHEMA_VERSION
    quality: Dict[str, Any] = field(default_factory=dict)

    event_type: ClassVar[str] = "event"

    def __post_init__(self):
        self.patient_id = _validate_patient_id(self.patient_id)
        self.timestamp = validate_timestamp(self.timestamp)
        if self.session_id is not None:
            self.session_id = _validate_patient_id(self.session_id, "session_id")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a non-empty string")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version}")
        self.quality = _validate_flat_dict(self.quality, "quality")
        self.validate()

    # -- subclass hook ----------------------------------------------------
    def validate(self) -> None:
        """Payload validation; overridden by every concrete event."""

    # -- envelope ----------------------------------------------------------
    @property
    def timestamp_iso(self) -> str:
        return iso_from_ts(self.timestamp)

    def payload_to_dict(self) -> Dict[str, Any]:
        return {}

    def to_dict(self) -> Dict[str, Any]:
        """Full JSON envelope: fixed fields + `payload` + `quality`."""
        return {
            "patient_id": self.patient_id,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "timestamp_iso": self.timestamp_iso,
            "event_type": self.event_type,
            "source": self.source,
            "schema_version": self.schema_version,
            "quality": dict(self.quality),
            "payload": self.payload_to_dict(),
        }

    @classmethod
    def from_envelope(cls, data: Dict[str, Any]) -> "Event":
        return event_from_dict(data)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{self.__class__.__name__}(patient_id={self.patient_id!r}, timestamp={self.timestamp})"


@dataclass(eq=False)
class SensorEstimateEvent(Event):
    """The accepted sensor likelihood before adding any EHR information."""

    event_type: ClassVar[str] = EVENT_SENSOR_ESTIMATE
    theta_mean: Any = None
    theta_cov: Any = None

    def validate(self) -> None:
        self.theta_mean = _validate_theta_mean(self.theta_mean)
        self.theta_cov = _validate_cov(self.theta_cov)
        if not self.session_id or not _validate_unit_interval(
                self.quality.get("feature_quality", 0), "feature_quality"):
            raise ValueError("sensor estimate requires observation ID and positive quality")

    def payload_to_dict(self) -> Dict[str, Any]:
        return {"theta_mean": self.theta_mean.tolist(), "theta_cov": self.theta_cov.tolist()}

    @classmethod
    def from_envelope(cls, data):
        payload = data["payload"]
        return cls(patient_id=data["patient_id"], timestamp=data["timestamp"],
                   source=data["source"], session_id=data["session_id"],
                   schema_version=data["schema_version"], quality=data["quality"],
                   theta_mean=payload["theta_mean"], theta_cov=payload["theta_cov"])


@dataclass(eq=False)
class SensorWindowEvent(Event):
    """A synchronized ECG+PPG segment (Layer 2 input).

    payload: {ecg: [...], ppg: [...], fs: 125.0}  (EVENT_TWIN envelope)
    """

    ecg: Optional[np.ndarray] = None
    ppg: Optional[np.ndarray] = None
    fs: float = 125.0

    event_type: ClassVar[str] = EVENT_SENSOR_WINDOW

    def validate(self) -> None:
        if self.ecg is None or self.ppg is None:
            raise ValueError("sensor_window requires both ecg and ppg arrays")
        try:
            ecg = np.asarray(self.ecg, dtype=np.float64).ravel()
            ppg = np.asarray(self.ppg, dtype=np.float64).ravel()
        except (TypeError, ValueError) as exc:
            raise ValueError("ecg/ppg must be numeric arrays") from exc
        if ecg.size != ppg.size:
            raise ValueError(f"ecg and ppg must be the same length, got {ecg.size} vs {ppg.size}")
        try:
            fs = float(self.fs)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"fs must be a number, got {self.fs!r}") from exc
        if not math.isfinite(fs) or not (0.0 < fs <= 10_000.0):
            raise ValueError(f"fs must be in (0, 10000] Hz, got {self.fs!r}")
        min_samples = max(8, int(round(MIN_WINDOW_SECONDS * fs)))
        if ecg.size < min_samples:
            raise ValueError(
                f"sensor window too short: {ecg.size} samples < {min_samples} "
                f"({MIN_WINDOW_SECONDS}s at {fs} Hz)"
            )
        if not np.all(np.isfinite(ecg)) or not np.all(np.isfinite(ppg)):
            raise ValueError("ecg/ppg contain NaN or Inf")
        self.ecg, self.ppg, self.fs = ecg, ppg, fs

    def payload_to_dict(self) -> Dict[str, Any]:
        return {"ecg": np.asarray(self.ecg).tolist(),
                "ppg": np.asarray(self.ppg).tolist(),
                "fs": float(self.fs)}

    @classmethod
    def from_envelope(cls, data: Dict[str, Any]) -> "SensorWindowEvent":
        payload = data.get("payload", {})
        return cls(
            patient_id=data["patient_id"],
            timestamp=data["timestamp"],
            session_id=data.get("session_id"),
            source=data.get("source", "unknown"),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            quality=data.get("quality", {}),
            ecg=payload.get("ecg"),
            ppg=payload.get("ppg"),
            fs=payload.get("fs", 125.0),
        )


@dataclass(eq=False)
class CuffEvent(Event):
    """A blood-pressure measurement, as EHR data.

    Clinically-checked workflow decision (see EVENT_TWIN_CHANGES.md): a cuff
    reading is NOT assimilated into the filter. It flows through Layer 1 --
    merged into the patient's EHR record and used to (re)compute the R/C
    prior -- exactly like any other EHR update. The filter therefore never
    sees the raw number, which also prevents double-counting the same
    reading once as prior and once as an observation.

    payload: {sbp, dbp}; `context` carries measurement conditions
    (arm, posture, cuff_quality, ...); numeric cuff quality also lives under
    quality["cuff"].
    """

    sbp: float = float("nan")
    dbp: float = float("nan")
    context: Dict[str, Any] = field(default_factory=dict)

    event_type: ClassVar[str] = EVENT_CUFF

    def validate(self) -> None:
        try:
            sbp, dbp = float(self.sbp), float(self.dbp)
        except (TypeError, ValueError) as exc:
            raise ValueError("cuff sbp/dbp must be numbers") from exc
        if not (math.isfinite(sbp) and math.isfinite(dbp)):
            raise ValueError(f"cuff sbp/dbp must be finite, got {self.sbp!r}/{self.dbp!r}")
        if not (CUFF_SBP_RANGE[0] <= sbp <= CUFF_SBP_RANGE[1]):
            raise ValueError(f"cuff sbp {sbp} outside plausible range {CUFF_SBP_RANGE}")
        if not (CUFF_DBP_RANGE[0] <= dbp <= CUFF_DBP_RANGE[1]):
            raise ValueError(f"cuff dbp {dbp} outside plausible range {CUFF_DBP_RANGE}")
        if dbp >= sbp:
            raise ValueError(f"cuff dbp ({dbp}) must be below sbp ({sbp})")
        pp = sbp - dbp
        if not (CUFF_PULSE_PRESSURE_RANGE[0] <= pp <= CUFF_PULSE_PRESSURE_RANGE[1]):
            raise ValueError(f"pulse pressure {pp} outside {CUFF_PULSE_PRESSURE_RANGE}")
        self.sbp, self.dbp = sbp, dbp
        self.context = _validate_flat_dict(self.context, "context")

    @property
    def cuff_quality(self) -> float:
        """Measurement quality in [0, 1]; 1.0 when the caller gave none."""
        return float(self.quality.get("cuff", 1.0))

    def payload_to_dict(self) -> Dict[str, Any]:
        return {"sbp": float(self.sbp), "dbp": float(self.dbp),
                "context": dict(self.context)}

    @classmethod
    def from_envelope(cls, data: Dict[str, Any]) -> "CuffEvent":
        payload = data.get("payload", {})
        return cls(
            patient_id=data["patient_id"],
            timestamp=data["timestamp"],
            session_id=data.get("session_id"),
            source=data.get("source", "unknown"),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            quality=data.get("quality", {}),
            sbp=payload.get("sbp", float("nan")),
            dbp=payload.get("dbp", float("nan")),
            context=payload.get("context", {}),
        )


@dataclass(eq=False)
class MedicationEvent(Event):
    """Drug administration -- the ONLY event that can arm a dynamic state.

    A dose adds to the effect variable E (twin/state_transition.py); it does
    NOT instantly change R or C -- there is no validated pharmacological
    model in this repo (EVENT_TWIN_ARCHITECTURE.md, medication_event).

    payload: {medication_class, dose, unit}
    """

    medication_class: str = ""
    dose: float = float("nan")
    unit: str = "dose"

    event_type: ClassVar[str] = EVENT_MEDICATION

    def validate(self) -> None:
        if not isinstance(self.medication_class, str) or not self.medication_class.strip():
            raise ValueError("medication_event requires a non-empty medication_class")
        try:
            dose = float(self.dose)
        except (TypeError, ValueError) as exc:
            raise ValueError("medication dose must be a number") from exc
        if not math.isfinite(dose) or dose <= 0.0:
            raise ValueError(f"medication dose must be finite and > 0, got {self.dose!r}")
        if not isinstance(self.unit, str) or not self.unit:
            raise ValueError("medication unit must be a non-empty string")
        self.dose = dose

    @property
    def antihypertensive(self) -> bool:
        """Hypertension scope: only antihypertensives drive the twin's
        medication effect; everything else is recorded but inert."""
        return "antihypertensive" in self.medication_class.lower()

    def payload_to_dict(self) -> Dict[str, Any]:
        return {"medication_class": self.medication_class,
                "dose": float(self.dose), "unit": self.unit}

    @classmethod
    def from_envelope(cls, data: Dict[str, Any]) -> "MedicationEvent":
        payload = data.get("payload", {})
        return cls(
            patient_id=data["patient_id"],
            timestamp=data["timestamp"],
            session_id=data.get("session_id"),
            source=data.get("source", "unknown"),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            quality=data.get("quality", {}),
            medication_class=payload.get("medication_class", ""),
            dose=payload.get("dose", float("nan")),
            unit=payload.get("unit", "dose"),
        )


@dataclass(eq=False)
class EHRUpdateEvent(Event):
    """A (re)stated health record: static fields + rule-derived scores.

    Carries BOTH halves the prior model needs:
      static       -- flat dict from ocr_extractor.PatientRecord.to_flat_dict()
                      (age, sbp, dbp, labs, vitals ...)
      rule_derived -- output of rule_based.compute_rule_derived_parameters()
                      (bmi, map, pulse_pressure, bp_category, egfr,
                       ascvd_10yr_risk_pct, ...)
      skipped      -- its companion {param: reason} map (kept for audit)
      context      -- sex/race/smoker/diabetes/bp_treated, the extra arguments
                      rule_based needs that are not on a single lab report.

    Stroke note: `rule_derived` may contain cha2ds2_vasc_* scores; the twin
    and the analysis report drop them (hypertension-only scope), but the
    event payload keeps them for audit because these EHR files are shipped
    unmodified.
    """

    static: Dict[str, Any] = field(default_factory=dict)
    rule_derived: Dict[str, Any] = field(default_factory=dict)
    skipped: Dict[str, Any] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)

    event_type: ClassVar[str] = EVENT_EHR_UPDATE

    def validate(self) -> None:
        self.static = _validate_flat_dict(self.static, "static", allow_empty=False)
        self.rule_derived = _validate_flat_dict(self.rule_derived, "rule_derived")
        self.skipped = _validate_flat_dict(self.skipped, "skipped")
        self.context = _validate_flat_dict(self.context, "context")

    def payload_to_dict(self) -> Dict[str, Any]:
        return {"static": dict(self.static),
                "rule_derived": dict(self.rule_derived),
                "skipped": dict(self.skipped),
                "context": dict(self.context)}

    @classmethod
    def from_envelope(cls, data: Dict[str, Any]) -> "EHRUpdateEvent":
        payload = data.get("payload", {})
        return cls(
            patient_id=data["patient_id"],
            timestamp=data["timestamp"],
            session_id=data.get("session_id"),
            source=data.get("source", "unknown"),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            quality=data.get("quality", {}),
            static=payload.get("static", {}),
            rule_derived=payload.get("rule_derived", {}),
            skipped=payload.get("skipped", {}),
            context=payload.get("context", {}),
        )


# --------------------------------------------------------------------------
# registry + envelope dispatch
# --------------------------------------------------------------------------
EVENT_CLASSES: Dict[str, Type[Event]] = {
    EVENT_SENSOR_ESTIMATE: SensorEstimateEvent,
    EVENT_SENSOR_WINDOW: SensorWindowEvent,
    EVENT_CUFF: CuffEvent,
    EVENT_MEDICATION: MedicationEvent,
    EVENT_EHR_UPDATE: EHRUpdateEvent,
}


def event_from_dict(data: Dict[str, Any]) -> Event:
    """Rebuild a typed event from its JSON envelope (round-trip partner of
    `Event.to_dict()`). Rejects unknown/malformed envelopes."""
    if not isinstance(data, dict):
        raise ValueError(f"event envelope must be a dict, got {type(data).__name__}")
    event_type = data.get("event_type")
    if event_type not in EVENT_CLASSES:
        raise ValueError(
            f"unknown event_type {event_type!r}; supported: {sorted(EVENT_CLASSES)}"
        )
    if "patient_id" not in data:
        raise ValueError("event envelope missing patient_id")
    if "timestamp" not in data and "timestamp_iso" not in data:
        raise ValueError("event envelope missing timestamp")
    if "timestamp" not in data:
        data = dict(data)
        data["timestamp"] = ts_from_iso(data["timestamp_iso"])
    return EVENT_CLASSES[event_type].from_envelope(data)
