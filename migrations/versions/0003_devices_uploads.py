"""Devices, binary sensor uploads, and edge synchronization.

Revision ID: 0003_devices_uploads
Revises: 0002_identity_tenancy
Create Date: 2026-11-18
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0003_devices_uploads"
down_revision = "0002_identity_tenancy"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "devices",
        sa.Column("device_id", sa.String(length=36), nullable=False),
        sa.Column("hospital_id", sa.String(length=36), nullable=False),
        sa.Column("patient_id", sa.String(length=255), nullable=True),
        sa.Column("label", sa.String(length=200), nullable=True),
        sa.Column("credential_hash", sa.String(length=128), nullable=False),
        sa.Column("firmware", sa.String(length=100), nullable=True),
        sa.Column("model", sa.String(length=100), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False,
                  server_default="active"),
        sa.Column("paired_at", sa.Float(), nullable=True),
        sa.Column("revoked_at", sa.Float(), nullable=True),
        sa.Column("last_seen_at", sa.Float(), nullable=True),
        sa.Column("device_metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("device_id"),
    )
    op.create_index("ix_devices_hospital_id", "devices", ["hospital_id"])
    op.create_index("ix_devices_patient_id", "devices", ["patient_id"])

    op.create_table(
        "sensor_uploads",
        sa.Column("upload_id", sa.String(length=36), nullable=False),
        sa.Column("patient_id", sa.String(length=255), nullable=False),
        sa.Column("device_id", sa.String(length=36), nullable=True),
        sa.Column("hospital_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("sequence", sa.BigInteger(), nullable=True),
        sa.Column("captured_at_us", sa.BigInteger(), nullable=True),
        sa.Column("received_at", sa.Float(), nullable=False),
        sa.Column("processed_at", sa.Float(), nullable=True),
        sa.Column("packet_sha256", sa.String(length=64), nullable=False),
        sa.Column("packet_size", sa.Integer(), nullable=False),
        sa.Column("format_version", sa.Integer(), nullable=False,
                  server_default="1"),
        sa.Column("sample_rate_hz", sa.Integer(), nullable=True),
        sa.Column("ecg_count", sa.Integer(), nullable=True),
        sa.Column("ppg_count", sa.Integer(), nullable=True),
        sa.Column("quality", sa.Float(), nullable=True),
        sa.Column("validation_result", sa.JSON(), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.String(length=500), nullable=True),
        sa.Column("raw_object_key", sa.String(length=500), nullable=True),
        sa.Column("raw_sha256", sa.String(length=64), nullable=True),
        sa.Column("raw_size", sa.Integer(), nullable=True),
        sa.Column("retention_policy", sa.String(length=64), nullable=True),
        sa.Column("retention_expires_at", sa.Float(), nullable=True),
        sa.Column("encryption_mode", sa.String(length=32), nullable=True),
        sa.Column("consent_version", sa.String(length=64), nullable=True),
        sa.Column("observation", sa.JSON(), nullable=True),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("upload_id"),
        sa.UniqueConstraint("idempotency_key", name="uq_sensor_upload_idem"),
    )
    op.create_index("ix_sensor_uploads_patient_id", "sensor_uploads",
                    ["patient_id"])
    op.create_index("ix_sensor_uploads_device_id", "sensor_uploads",
                    ["device_id"])
    op.create_index("ix_sensor_uploads_hospital_id", "sensor_uploads",
                    ["hospital_id"])
    op.create_index("ix_sensor_uploads_status", "sensor_uploads", ["status"])
    op.create_index("ix_sensor_uploads_packet_sha256", "sensor_uploads",
                    ["packet_sha256"])

    op.create_table(
        "edge_syncs",
        sa.Column("sync_id", sa.String(length=36), nullable=False),
        sa.Column("patient_id", sa.String(length=255), nullable=False),
        sa.Column("device_id", sa.String(length=36), nullable=True),
        sa.Column("hospital_id", sa.String(length=36), nullable=True),
        sa.Column("snapshot_version", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False,
                  server_default="received"),
        sa.Column("payload_hash", sa.String(length=64), nullable=True),
        sa.Column("received_at", sa.Float(), nullable=False),
        sa.Column("processed_at", sa.Float(), nullable=True),
        sa.Column("result", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("sync_id"),
    )
    op.create_index("ix_edge_syncs_patient_id", "edge_syncs", ["patient_id"])
    op.create_index("ix_edge_syncs_device_id", "edge_syncs", ["device_id"])
    op.create_index("ix_edge_syncs_hospital_id", "edge_syncs", ["hospital_id"])


def downgrade() -> None:
    op.drop_index("ix_edge_syncs_hospital_id", table_name="edge_syncs")
    op.drop_index("ix_edge_syncs_device_id", table_name="edge_syncs")
    op.drop_index("ix_edge_syncs_patient_id", table_name="edge_syncs")
    op.drop_table("edge_syncs")

    op.drop_index("ix_sensor_uploads_packet_sha256", table_name="sensor_uploads")
    op.drop_index("ix_sensor_uploads_status", table_name="sensor_uploads")
    op.drop_index("ix_sensor_uploads_hospital_id", table_name="sensor_uploads")
    op.drop_index("ix_sensor_uploads_device_id", table_name="sensor_uploads")
    op.drop_index("ix_sensor_uploads_patient_id", table_name="sensor_uploads")
    op.drop_table("sensor_uploads")

    op.drop_index("ix_devices_patient_id", table_name="devices")
    op.drop_index("ix_devices_hospital_id", table_name="devices")
    op.drop_table("devices")
