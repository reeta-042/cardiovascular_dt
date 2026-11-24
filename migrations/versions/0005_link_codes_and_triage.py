"""Hospital link codes and doctor assignment for patient triage.

Revision ID: 0005_link_codes_and_triage
Revises: 0004_assistant_scenarios
Create Date: 2026-11-24
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0005_link_codes_and_triage"
down_revision = "0004_assistant_scenarios"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 1. Add assigned_doctor_id to patients table
    op.add_column("patients", sa.Column("assigned_doctor_id", sa.String(length=36), nullable=True))
    op.create_index("ix_patients_assigned_doctor_id", "patients", ["assigned_doctor_id"])

    # 2. Create hospital_link_codes table
    op.create_table(
        "hospital_link_codes",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("code", sa.String(length=32), nullable=False),
        sa.Column("hospital_id", sa.String(length=36), nullable=False),
        sa.Column("created_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("doctor_id", sa.String(length=36), nullable=True),
        sa.Column("max_uses", sa.Integer(), nullable=True),
        sa.Column("use_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("expires_at", sa.Float(), nullable=False),
        sa.Column("revoked_at", sa.Float(), nullable=True),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_hospital_link_codes_code", "hospital_link_codes", ["code"], unique=True)
    op.create_index("ix_hospital_link_codes_hospital_id", "hospital_link_codes", ["hospital_id"])
    op.create_index("ix_hospital_link_codes_doctor_id", "hospital_link_codes", ["doctor_id"])
    op.create_index("ix_hospital_link_codes_expires_at", "hospital_link_codes", ["expires_at"])


def downgrade() -> None:
    op.drop_index("ix_hospital_link_codes_expires_at", table_name="hospital_link_codes")
    op.drop_index("ix_hospital_link_codes_doctor_id", table_name="hospital_link_codes")
    op.drop_index("ix_hospital_link_codes_hospital_id", table_name="hospital_link_codes")
    op.drop_index("ix_hospital_link_codes_code", table_name="hospital_link_codes")
    op.drop_table("hospital_link_codes")

    op.drop_index("ix_patients_assigned_doctor_id", table_name="patients")
    op.drop_column("patients", "assigned_doctor_id")
