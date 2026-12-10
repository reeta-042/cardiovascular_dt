"""Durable storage tables for the CardioTwin API.

Clinical state and identity data share one relational database (PostgreSQL in
production, SQLite for tests). No raw sample arrays or binary packet bytes are
stored in JSON columns; raw packets live only in encrypted object storage.
"""

from __future__ import annotations

import time

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)

from app.db import Base


class PatientRow(Base):
    __tablename__ = "patients"

    patient_id = Column(String(255), primary_key=True)
    records = Column(JSON, nullable=False, default=dict)
    priors = Column(JSON, nullable=False, default=dict)
    observations = Column(JSON, nullable=False, default=list)
    last_fusion = Column(JSON)
    last_report = Column(JSON)
    twin_state = Column(JSON)
    twin_static = Column(JSON, nullable=False, default=dict)
    twin_rule_derived = Column(JSON, nullable=False, default=dict)
    twin_context = Column(JSON, nullable=False, default=dict)
    updated_at = Column(Float, nullable=False, default=time.time)
    # Tenant, consent, retention, and soft-deletion fields (migration 0002).
    hospital_id = Column(String(36), nullable=True, index=True)
    assigned_doctor_id = Column(String(36), ForeignKey("users.id"), nullable=True, index=True)
    external_id = Column(String(255), nullable=True)
    consent_status = Column(String(32), nullable=False, default="unknown")
    retention_policy = Column(String(64), nullable=False, default="derived_only")
    created_at = Column(Float, nullable=True, default=time.time)
    deleted_at = Column(Float, nullable=True)
    full_name = Column(String(200), nullable=True)
    date_of_birth = Column(String(32), nullable=True)
    sex = Column(String(16), nullable=True)
    # Contact & notification preferences (migration 0007).
    phone_number = Column(String(32), nullable=True)
    preferred_channel = Column(String(16), nullable=False, default="sms")
    push_token = Column(String(255), nullable=True)


class ClinicalRecordRow(Base):
    __tablename__ = "clinical_records"

    record_id = Column(String(255), primary_key=True)
    patient_id = Column(String(255), nullable=False, index=True)
    payload = Column(JSON, nullable=False)
    created_at = Column(Float, nullable=False, default=time.time)


class TwinEventRow(Base):
    __tablename__ = "twin_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(String(255), nullable=False, index=True)
    event_type = Column(String(64), nullable=False)
    payload = Column(JSON, nullable=False)
    created_at = Column(Float, nullable=False, default=time.time)


class AuditEntryRow(Base):
    __tablename__ = "audit_entries"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(String(255), nullable=False, index=True)
    kind = Column(String(64), nullable=False)
    payload = Column(JSON, nullable=False)
    timestamp = Column(Float, nullable=False)
    previous_hash = Column(String(64))
    entry_hash = Column(String(64))
    actor_user_id = Column(String(36), nullable=True, index=True)
    hospital_id = Column(String(36), nullable=True, index=True)
    action = Column(String(64), nullable=True)
    resource = Column(String(255), nullable=True)


class UserRow(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True)
    email = Column(String(320), nullable=False)
    email_normalized = Column(String(320), nullable=False, unique=True,
                              index=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(200), nullable=True)
    account_type = Column(String(32), nullable=False, default="staff")
    status = Column(String(32), nullable=False, default="active")
    email_verified = Column(Boolean, nullable=False, default=False)
    mfa_enabled = Column(Boolean, nullable=False, default=False)
    session_version = Column(Integer, nullable=False, default=0)
    created_at = Column(Float, nullable=False, default=time.time)
    updated_at = Column(Float, nullable=False, default=time.time)
    last_login_at = Column(Float, nullable=True)
    deleted_at = Column(Float, nullable=True)


class RefreshSessionRow(Base):
    __tablename__ = "refresh_sessions"

    id = Column(String(36), primary_key=True)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False,
                     index=True)
    family_id = Column(String(36), nullable=False, index=True)
    token_hash = Column(String(64), nullable=False, unique=True, index=True)
    session_version = Column(Integer, nullable=False, default=0)
    issued_at = Column(Float, nullable=False, default=time.time)
    expires_at = Column(Float, nullable=False, index=True)
    revoked_at = Column(Float, nullable=True)
    replaced_by = Column(String(36), nullable=True)
    device_metadata = Column(JSON, nullable=False, default=dict)
    ip_address = Column(String(64), nullable=True)
    user_agent = Column(String(512), nullable=True)
    last_used_at = Column(Float, nullable=True)


class PasswordResetTokenRow(Base):
    __tablename__ = "password_reset_tokens"

    id = Column(String(36), primary_key=True)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False,
                     index=True)
    token_hash = Column(String(64), nullable=False, unique=True, index=True)
    created_at = Column(Float, nullable=False, default=time.time)
    expires_at = Column(Float, nullable=False)
    used_at = Column(Float, nullable=True)


class HospitalRow(Base):
    __tablename__ = "hospitals"

    id = Column(String(36), primary_key=True)
    name = Column(String(200), nullable=False)
    status = Column(String(32), nullable=False, default="active")
    settings = Column(JSON, nullable=False, default=dict)
    created_at = Column(Float, nullable=False, default=time.time)
    updated_at = Column(Float, nullable=False, default=time.time)
    deleted_at = Column(Float, nullable=True)


class MembershipRow(Base):
    __tablename__ = "memberships"
    __table_args__ = (
        UniqueConstraint("hospital_id", "user_id", name="uq_membership_user"),
        Index("ix_memberships_hospital_user", "hospital_id", "user_id"),
    )

    id = Column(String(36), primary_key=True)
    hospital_id = Column(String(36), ForeignKey("hospitals.id"),
                         nullable=False, index=True)
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False,
                     index=True)
    role = Column(String(32), nullable=False)
    status = Column(String(32), nullable=False, default="active")
    created_at = Column(Float, nullable=False, default=time.time)
    updated_at = Column(Float, nullable=False, default=time.time)


class PatientAccessGrantRow(Base):
    __tablename__ = "patient_access_grants"
    __table_args__ = (
        UniqueConstraint("patient_id", "grantee_user_id",
                         name="uq_patient_grant_user"),
    )

    id = Column(String(36), primary_key=True)
    patient_id = Column(String(255), nullable=False, index=True)
    grantee_user_id = Column(String(36), ForeignKey("users.id"),
                             nullable=False, index=True)
    granted_by_user_id = Column(String(36), ForeignKey("users.id"),
                                nullable=True)
    scope = Column(String(64), nullable=False, default="read")
    status = Column(String(32), nullable=False, default="active")
    expires_at = Column(Float, nullable=True)
    created_at = Column(Float, nullable=False, default=time.time)
    updated_at = Column(Float, nullable=False, default=time.time)


class DeviceRow(Base):
    __tablename__ = "devices"

    device_id = Column(String(36), primary_key=True)
    hospital_id = Column(String(36), nullable=False, index=True)
    patient_id = Column(String(255), nullable=True, index=True)
    label = Column(String(200), nullable=True)
    credential_hash = Column(String(128), nullable=False)
    firmware = Column(String(100), nullable=True)
    model = Column(String(100), nullable=True)
    status = Column(String(32), nullable=False, default="active")
    paired_at = Column(Float, nullable=True)
    revoked_at = Column(Float, nullable=True)
    last_seen_at = Column(Float, nullable=True)
    device_metadata = Column(JSON, nullable=False, default=dict)
    created_at = Column(Float, nullable=False, default=time.time)
    updated_at = Column(Float, nullable=False, default=time.time)


class SensorUploadRow(Base):
    __tablename__ = "sensor_uploads"

    upload_id = Column(String(36), primary_key=True)
    patient_id = Column(String(255), nullable=False, index=True)
    device_id = Column(String(36), nullable=True, index=True)
    hospital_id = Column(String(36), nullable=True, index=True)
    status = Column(String(32), nullable=False, index=True)
    sequence = Column(BigInteger, nullable=True)
    captured_at_us = Column(BigInteger, nullable=True)
    received_at = Column(Float, nullable=False, default=time.time)
    processed_at = Column(Float, nullable=True)
    packet_sha256 = Column(String(64), nullable=False, index=True)
    packet_size = Column(Integer, nullable=False)
    format_version = Column(Integer, nullable=False, default=1)
    sample_rate_hz = Column(Integer, nullable=True)
    ecg_count = Column(Integer, nullable=True)
    ppg_count = Column(Integer, nullable=True)
    quality = Column(Float, nullable=True)
    validation_result = Column(JSON, nullable=False, default=dict)
    error_code = Column(String(64), nullable=True)
    error_message = Column(String(500), nullable=True)
    raw_object_key = Column(String(500), nullable=True)
    raw_sha256 = Column(String(64), nullable=True)
    raw_size = Column(Integer, nullable=True)
    retention_policy = Column(String(64), nullable=True)
    retention_expires_at = Column(Float, nullable=True)
    encryption_mode = Column(String(32), nullable=True)
    consent_version = Column(String(64), nullable=True)
    observation = Column(JSON, nullable=True)
    idempotency_key = Column(String(128), nullable=True, unique=True)
    created_at = Column(Float, nullable=False, default=time.time)
    updated_at = Column(Float, nullable=False, default=time.time)


class EdgeSyncRow(Base):
    __tablename__ = "edge_syncs"

    sync_id = Column(String(36), primary_key=True)
    patient_id = Column(String(255), nullable=False, index=True)
    device_id = Column(String(36), nullable=True, index=True)
    hospital_id = Column(String(36), nullable=True, index=True)
    snapshot_version = Column(Integer, nullable=True)
    status = Column(String(32), nullable=False, default="received")
    payload_hash = Column(String(64), nullable=True)
    received_at = Column(Float, nullable=False, default=time.time)
    processed_at = Column(Float, nullable=True)
    result = Column(JSON, nullable=False, default=dict)
    created_at = Column(Float, nullable=False, default=time.time)


class AssistantScenarioRow(Base):
    __tablename__ = "assistant_scenarios"

    scenario_id = Column(String(36), primary_key=True)
    patient_id = Column(String(255), nullable=False, index=True)
    hospital_id = Column(String(36), nullable=True, index=True)
    actor_user_id = Column(String(36), nullable=True, index=True)
    requested_action = Column(JSON, nullable=False, default=dict)
    validated_action = Column(JSON, nullable=False, default=dict)
    result = Column(JSON, nullable=False, default=dict)
    chart_refs = Column(JSON, nullable=False, default=list)
    status = Column(String(32), nullable=False, default="active")
    created_at = Column(Float, nullable=False, default=time.time)
    updated_at = Column(Float, nullable=False, default=time.time)
    expires_at = Column(Float, nullable=True)
    deleted_at = Column(Float, nullable=True)
    promoted_to_patient = Column(Boolean, nullable=False, default=False)
    promoted_to_cardiologist = Column(Boolean, nullable=False, default=False)
    clinician_notes = Column(String(1000), nullable=True)
    accepted_recommendations = Column(JSON, nullable=False, default=list)
    promoted_at = Column(Float, nullable=True)
    promoted_by_user_id = Column(String(36), nullable=True)


class AppointmentRow(Base):
    __tablename__ = "appointments"

    appointment_id = Column(String(36), primary_key=True)
    patient_id = Column(String(255), nullable=False, index=True)
    hospital_id = Column(String(36), nullable=True, index=True)
    created_by_user_id = Column(String(36), nullable=True)
    scheduled_at = Column(Float, nullable=False, index=True)
    reason = Column(String(300), nullable=True)
    status = Column(String(24), nullable=False, default="scheduled", index=True)
    remind_before_hours = Column(Float, nullable=False, default=24.0)
    notes = Column(String(500), nullable=True)
    created_at = Column(Float, nullable=False, default=time.time)
    updated_at = Column(Float, nullable=False, default=time.time)


class NotificationRow(Base):
    __tablename__ = "notifications"

    notification_id = Column(String(36), primary_key=True)
    patient_id = Column(String(255), nullable=False, index=True)
    hospital_id = Column(String(36), nullable=True, index=True)
    appointment_id = Column(String(36), nullable=True, index=True)
    channel = Column(String(16), nullable=False)  # "sms" | "push"
    provider = Column(String(32), nullable=False)  # "sandbox" | "termii" | "africastalking" | "twilio" | "expo" | "fcm"
    recipient = Column(String(255), nullable=True)
    kind = Column(String(32), nullable=False, default="status_update")
    message = Column(String(640), nullable=False)
    status = Column(String(24), nullable=False, default="queued", index=True)
    scheduled_for = Column(Float, nullable=False, index=True, default=time.time)
    sent_at = Column(Float, nullable=True)
    external_id = Column(String(128), nullable=True)
    error = Column(String(300), nullable=True)
    created_at = Column(Float, nullable=False, default=time.time)


class HospitalLinkCodeRow(Base):
    __tablename__ = "hospital_link_codes"

    id = Column(String(36), primary_key=True)
    code = Column(String(32), nullable=False, unique=True, index=True)
    hospital_id = Column(String(36), ForeignKey("hospitals.id"), nullable=False, index=True)
    created_by_user_id = Column(String(36), ForeignKey("users.id"), nullable=True, index=True)
    doctor_id = Column(String(36), ForeignKey("users.id"), nullable=True, index=True)
    max_uses = Column(Integer, nullable=True)
    use_count = Column(Integer, nullable=False, default=0)
    expires_at = Column(Float, nullable=False, index=True)
    revoked_at = Column(Float, nullable=True)
    created_at = Column(Float, nullable=False, default=time.time)

