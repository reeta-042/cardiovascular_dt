"""Pydantic request models for the CardioTwin API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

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


class SensorObservationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: Optional[str] = None
    ecg: List[float]
    ppg: List[float]
    fs: float = Field(default=125.0, gt=0.0)


class SensorPayload(BaseModel):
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
    ecg: Optional[List[float]] = None
    ppg: Optional[List[float]] = None
    fs: float = Field(default=125.0, gt=0.0)
    timestamp: Optional[float] = None


class PredictRequest(FusionRequest):
    include_report: bool = True
