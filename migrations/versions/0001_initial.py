"""Initial durable patient, record, event, and audit tables.

Revision ID: 0001_initial
Revises:
Create Date: 2026-11-17
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "patients",
        sa.Column("patient_id", sa.String(length=255), nullable=False),
        sa.Column("records", sa.JSON(), nullable=False),
        sa.Column("priors", sa.JSON(), nullable=False),
        sa.Column("observations", sa.JSON(), nullable=False),
        sa.Column("last_fusion", sa.JSON(), nullable=True),
        sa.Column("last_report", sa.JSON(), nullable=True),
        sa.Column("twin_state", sa.JSON(), nullable=True),
        sa.Column("twin_static", sa.JSON(), nullable=False),
        sa.Column("twin_rule_derived", sa.JSON(), nullable=False),
        sa.Column("twin_context", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("patient_id"),
    )
    op.create_table(
        "clinical_records",
        sa.Column("record_id", sa.String(length=255), nullable=False),
        sa.Column("patient_id", sa.String(length=255), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("record_id"),
    )
    op.create_index(
        "ix_clinical_records_patient_id", "clinical_records", ["patient_id"])
    op.create_table(
        "twin_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("patient_id", sa.String(length=255), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_twin_events_patient_id", "twin_events", ["patient_id"])
    op.create_table(
        "audit_entries",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("patient_id", sa.String(length=255), nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("timestamp", sa.Float(), nullable=False),
        sa.Column("previous_hash", sa.String(length=64), nullable=True),
        sa.Column("entry_hash", sa.String(length=64), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_audit_entries_patient_id", "audit_entries", ["patient_id"])


def downgrade() -> None:
    op.drop_index("ix_audit_entries_patient_id", table_name="audit_entries")
    op.drop_table("audit_entries")
    op.drop_index("ix_twin_events_patient_id", table_name="twin_events")
    op.drop_table("twin_events")
    op.drop_index("ix_clinical_records_patient_id",
                  table_name="clinical_records")
    op.drop_table("clinical_records")
    op.drop_table("patients")
