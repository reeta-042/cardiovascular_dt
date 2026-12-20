"""Contracts for hospitals, patients, consent, and tenant APIs."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field

RETENTION_POLICIES = ("derived_only", "raw_30d", "raw_90d", "raw_1y")
CONSENT_STATUSES = ("unknown", "granted", "withdrawn", "expired")


class HospitalCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)


class HospitalUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    status: Optional[Literal["active", "suspended"]] = None


class HospitalSettings(BaseModel):
    model_config = ConfigDict(extra="allow")

    raw_retention_enabled: Optional[bool] = None
    default_retention_policy: Optional[str] = None
    consent_required: Optional[bool] = None


class HospitalResponse(BaseModel):
    hospital_id: str
    name: str
    status: str
    role: Optional[str] = None
    created_at: Optional[float] = None
    settings: Dict[str, Any] = Field(default_factory=dict)


class MemberInvite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    role: Literal["hospital_admin", "clinician", "researcher",
                  "receptionist", "patient"]
    full_name: Optional[str] = Field(default=None, max_length=200)


class MemberUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Optional[Literal["hospital_admin", "clinician", "researcher",
                           "receptionist", "patient"]] = None
    status: Optional[Literal["active", "suspended", "removed"]] = None


class MemberResponse(BaseModel):
    membership_id: str
    user_id: str
    email: EmailStr
    full_name: Optional[str] = None
    role: str
    status: str
    created_at: Optional[float] = None


class PatientCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: Optional[str] = Field(default=None, max_length=255)
    external_id: Optional[str] = Field(default=None, max_length=255)
    full_name: Optional[str] = Field(default=None, max_length=200)
    assigned_doctor_id: Optional[str] = Field(default=None, max_length=36)
    date_of_birth: Optional[str] = Field(default=None, max_length=32)
    sex: Optional[Literal["female", "male", "other", "unknown"]] = None
    phone_number: Optional[str] = Field(default=None, max_length=32)
    preferred_channel: Literal["sms", "push", "both"] = "sms"
    push_token: Optional[str] = Field(default=None, max_length=255)
    consent_status: Literal["unknown", "granted", "withdrawn",
                            "expired"] = "unknown"
    retention_policy: Literal["derived_only", "raw_30d", "raw_90d",
                              "raw_1y"] = "derived_only"


class PatientUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    external_id: Optional[str] = Field(default=None, max_length=255)
    full_name: Optional[str] = Field(default=None, max_length=200)
    assigned_doctor_id: Optional[str] = Field(default=None, max_length=36)
    date_of_birth: Optional[str] = Field(default=None, max_length=32)
    sex: Optional[Literal["female", "male", "other", "unknown"]] = None
    phone_number: Optional[str] = Field(default=None, max_length=32)
    preferred_channel: Optional[Literal["sms", "push", "both"]] = None
    push_token: Optional[str] = Field(default=None, max_length=255)
    consent_status: Optional[Literal["unknown", "granted", "withdrawn",
                                     "expired"]] = None
    retention_policy: Optional[Literal["derived_only", "raw_30d", "raw_90d",
                                       "raw_1y"]] = None


class ConsentUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    consent_status: Literal["unknown", "granted", "withdrawn", "expired"]
    retention_policy: Literal["derived_only", "raw_30d", "raw_90d",
                              "raw_1y"] = "derived_only"
    consent_version: Optional[str] = Field(default=None, max_length=64)
    expires_at: Optional[float] = None


class PatientResponse(BaseModel):
    patient_id: str
    hospital_id: Optional[str] = None
    device_pairing_required: bool = True
    assigned_doctor_id: Optional[str] = None
    external_id: Optional[str] = None
    full_name: Optional[str] = None
    date_of_birth: Optional[str] = None
    sex: Optional[str] = None
    phone_number: Optional[str] = None
    preferred_channel: str = "sms"
    has_push_token: bool = False
    consent_status: str
    retention_policy: str
    created_at: Optional[float] = None
    updated_at: Optional[float] = None
    deleted_at: Optional[float] = None


class PatientListResponse(BaseModel):
    patients: List[PatientResponse]
    count: int


class ConsentResponse(BaseModel):
    patient_id: str
    consent_status: str
    retention_policy: str
    consent_version: Optional[str] = None
    expires_at: Optional[float] = None
    updated_at: Optional[float] = None


class AuditResponse(BaseModel):
    entries: List[Dict[str, Any]]
    count: int


class AccessGrantCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: Optional[str] = Field(default=None, max_length=36)
    email: Optional[EmailStr] = None
    scope: Literal["read", "write", "full"] = "read"
    expires_at: Optional[float] = None


class AccessGrantResponse(BaseModel):
    grant_id: str
    patient_id: str
    grantee_user_id: str
    grantee_email: Optional[EmailStr] = None
    scope: str
    status: str
    expires_at: Optional[float] = None
    created_at: Optional[float] = None


class HospitalLinkCodeCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doctor_id: Optional[str] = Field(default=None, max_length=36)
    max_uses: Optional[int] = Field(default=1, ge=0)
    ttl_days: Optional[int] = Field(default=7, ge=1, le=90)


class HospitalLinkCodeResponse(BaseModel):
    code_id: str
    code: str
    hospital_id: str
    created_by_user_id: Optional[str] = None
    doctor_id: Optional[str] = None
    max_uses: Optional[int] = None
    use_count: int
    expires_at: float
    revoked_at: Optional[float] = None
    qr_payload: str
    created_at: float


class ClaimHospitalCodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1, max_length=64)


class ClaimHospitalCodeResponse(BaseModel):
    status: str
    patient_id: str
    hospital_id: str
    assigned_doctor_id: Optional[str] = None
    message: str


class AssignDoctorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doctor_id: Optional[str] = Field(default=None, max_length=36)


class RecordedBP(BaseModel):
    measurement_timestamp: float
    sbp: float
    dbp: float
    heart_rate: Optional[float] = None


class SourcedBP(RecordedBP):
    bp_source: Optional[str] = None


class PatientTriageItem(BaseModel):
    patient_id: str
    hospital_id: str
    full_name: Optional[str] = None
    external_id: Optional[str] = None
    assigned_doctor_id: Optional[str] = None
    assigned_doctor_name: Optional[str] = None
    risk_category: str
    latest_clinic_cuff: Optional[RecordedBP] = None
    latest_recorded_bp: Optional[SourcedBP] = None
    reading_source: Optional[Literal["clinic_cuff", "research_estimate"]] = None
    review: Optional[str] = None
    next_action: Optional[str] = None
    has_emergency_alert: bool
    alert_reasons: List[str] = Field(default_factory=list)
    latest_sbp: Optional[float] = None
    latest_dbp: Optional[float] = None
    latest_hr: Optional[float] = None
    latest_map: Optional[float] = None
    last_observation_time: Optional[float] = None
    days_since_last_reading: Optional[float] = None
    created_at: Optional[float] = None


class PatientTriageResponse(BaseModel):
    hospital_id: str
    total_patients: int
    crisis_count: int
    stage_2_count: int
    stage_1_count: int
    elevated_count: int
    normal_count: int
    unknown_count: int
    emergency_alert_count: int
    patients: List[PatientTriageItem]
    count: int

