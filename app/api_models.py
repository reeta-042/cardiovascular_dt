"""Pydantic request models for the CardioTwin API.

Sensor sample arrays are intentionally absent from every request model. The
normal sensor path is a binary ``.bin`` packet handled by
``sensor/binary_packet.py``; JSON carries metadata only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

THETA_NAMES = ["R", "C", "HR", "SV"]


class EhrRecordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: str
    record_id: Optional[str] = None
    measurement_timestamp: Optional[float] = None
    tesseract_text: Optional[str] = None
    tesseract_conf: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    easyocr_text: Optional[str] = None
    easyocr_conf: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    structured_static: Optional[Dict[str, Any]] = None
    context: Dict[str, Any] = Field(default_factory=dict)
    source: str = "ehr_endpoint"


class PriorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: Optional[str] = None
    record_id: Optional[str] = None
    record: Optional[Dict[str, Any]] = None
    as_of: Optional[float] = None


class SensorUploadMetadata(BaseModel):
    """Metadata sent alongside a binary packet (never sample arrays)."""

    model_config = ConfigDict(extra="forbid")

    patient_id: Optional[str] = None
    device_id: Optional[str] = None
    hospital_id: Optional[str] = None
    idempotency_key: Optional[str] = Field(default=None, max_length=128)
    sequence: Optional[int] = Field(default=None, ge=0)
    consent_version: Optional[str] = Field(default=None, max_length=64)


class SensorPayload(BaseModel):
    """Compatibility-only precomputed observation (no raw samples)."""

    model_config = ConfigDict(extra="forbid")

    theta_mean: List[float] = Field(min_length=4, max_length=4)
    theta_cov: List[List[float]] = Field(min_length=4, max_length=4)
    quality: float = Field(ge=0.0, le=1.0)
    source: str = "sensor"


class PriorPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean: List[float] = Field(min_length=4, max_length=4)
    covariance: List[List[float]] = Field(min_length=4, max_length=4)
    quality: float = Field(ge=0.0, le=1.0)
    version: str = "ehr-prior-v1"
    timestamp: float = 0.0
    source: str = "ehr"


class FusionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_id: Optional[str] = None
    record: Optional[Dict[str, Any]] = None
    prior: Optional[PriorPayload] = None
    sensor: Optional[SensorPayload] = None
    sensor_upload_id: Optional[str] = None
    observation_id: Optional[str] = None
    timestamp: Optional[float] = None
    model: Literal["cardiosynx", "bayesian"] = "cardiosynx"


class PredictRequest(FusionRequest):
    include_report: bool = True


class HealthResponse(BaseModel):
    status: str
    mode: str = "full"
    api: Dict[str, Any]
    components: Dict[str, Dict[str, Any]]
    artifacts: Dict[str, Dict[str, Any]]
    validation_status: Dict[str, str]


class PriorResponse(BaseModel):
    theta_names: List[str]
    record_id: Optional[str] = None
    mean: List[float]
    covariance: List[List[float]]
    quality: float
    source: str
    version: str
    timestamp: float
    inputs_used: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    validation_status: str


class SensorObservationResponse(BaseModel):
    patient_id: Optional[str] = None
    upload_id: Optional[str] = None
    packet_id: Optional[str] = None
    device_id: Optional[str] = None
    capture_start_us: Optional[int] = None
    sample_rate_hz: Optional[int] = None
    packet_sha256: Optional[str] = None
    packet_format_version: Optional[int] = None
    processing_status: Optional[str] = None
    channels: Optional[List[str]] = None
    duration_seconds: Optional[float] = None
    theta_names: List[str] = ["R", "C", "HR", "SV"]
    theta_mean: List[float]
    theta_cov: List[List[float]]
    quality: float = Field(ge=0.0, le=1.0)
    features: Dict[str, float]
    fs: float
    source: str = "sensor"
    timestamp: Optional[float] = None
    fusion_mode: Optional[str] = None
    pressures: Optional[Dict[str, float]] = None
    hr_bpm: Optional[float] = None
    plausible: Optional[bool] = None


class SensorUploadResponse(BaseModel):
    upload_id: str
    patient_id: str
    device_id: Optional[str] = None
    status: str
    duplicate: bool = False
    packet_id: str
    packet_sha256: str
    packet_format_version: int
    packet_size: int
    sample_rate_hz: Optional[int] = None
    ecg_count: Optional[int] = None
    ppg_count: Optional[int] = None
    capture_start_us: Optional[int] = None
    quality: Optional[float] = None
    fusion_mode: Optional[str] = None
    pressures: Optional[Dict[str, float]] = None
    hr_bpm: Optional[float] = None
    plausible: Optional[bool] = None
    raw_retention: Dict[str, Any] = Field(default_factory=dict)


class SensorUploadResultResponse(BaseModel):
    upload_id: str
    status: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[Dict[str, Any]] = None


class FusionResponse(BaseModel):
    api_version: str
    patient_id: str
    fusion: Dict[str, Any]
    pressures: Dict[str, float]
    plausible: bool
    report: Optional[Dict[str, Any]] = None
    twin_state: Optional[Dict[str, Any]] = None
    prognosis: Optional[Dict[str, Any]] = None
    validation_status: Dict[str, Any]


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=500)


class AgentResponse(BaseModel):
    patient_id: str
    type: Literal["show_current", "unsupported", "explanation", "what_if",
                  "clarify", "list_options"]
    text: str
    report: Optional[Dict[str, Any]] = None
    scenario_id: Optional[str] = None
    chart_id: Optional[str] = None
    validation_status: Optional[Dict[str, Any]] = None
