"""Dossier accepted recommendations, patient contacts, appointments, notifications.

Revision ID: 0007_dossier_and_notifications
Revises: 0006_scenario_promotion
Create Date: 2026-12-10
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0007_dossier_and_notifications"
down_revision = "0006_scenario_promotion"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("patients", sa.Column("phone_number", sa.String(length=32), nullable=True))
    op.add_column(
        "patients",
        sa.Column("preferred_channel", sa.String(length=16), nullable=False, server_default="sms"),
    )
    op.add_column("patients", sa.Column("push_token", sa.String(length=255), nullable=True))
    op.add_column(
        "assistant_scenarios",
        sa.Column(
            "accepted_recommendations",
            sa.JSON(),
            nullable=False,
            server_default=sa.text("'[]'"),
        ),
    )

    op.create_table(
        "appointments",
        sa.Column("appointment_id", sa.String(length=36), primary_key=True),
        sa.Column("patient_id", sa.String(length=255), nullable=False),
        sa.Column("hospital_id", sa.String(length=36), nullable=True),
        sa.Column("created_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("scheduled_at", sa.Float(), nullable=False),
        sa.Column("reason", sa.String(length=300), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False, server_default="scheduled"),
        sa.Column("remind_before_hours", sa.Float(), nullable=False, server_default="24"),
        sa.Column("notes", sa.String(length=500), nullable=True),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.Float(), nullable=False),
    )
    op.create_index("ix_appointments_patient_id", "appointments", ["patient_id"])
    op.create_index("ix_appointments_hospital_id", "appointments", ["hospital_id"])
    op.create_index("ix_appointments_scheduled_at", "appointments", ["scheduled_at"])
    op.create_index("ix_appointments_status", "appointments", ["status"])

    op.create_table(
        "notifications",
        sa.Column("notification_id", sa.String(length=36), primary_key=True),
        sa.Column("patient_id", sa.String(length=255), nullable=False),
        sa.Column("hospital_id", sa.String(length=36), nullable=True),
        sa.Column("appointment_id", sa.String(length=36), nullable=True),
        sa.Column("channel", sa.String(length=16), nullable=False),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("recipient", sa.String(length=255), nullable=True),
        sa.Column("kind", sa.String(length=32), nullable=False, server_default="status_update"),
        sa.Column("message", sa.String(length=640), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False, server_default="queued"),
        sa.Column("scheduled_for", sa.Float(), nullable=False),
        sa.Column("sent_at", sa.Float(), nullable=True),
        sa.Column("external_id", sa.String(length=128), nullable=True),
        sa.Column("error", sa.String(length=300), nullable=True),
        sa.Column("created_at", sa.Float(), nullable=False),
    )
    op.create_index("ix_notifications_patient_id", "notifications", ["patient_id"])
    op.create_index("ix_notifications_hospital_id", "notifications", ["hospital_id"])
    op.create_index("ix_notifications_appointment_id", "notifications", ["appointment_id"])
    op.create_index("ix_notifications_status", "notifications", ["status"])
    op.create_index("ix_notifications_scheduled_for", "notifications", ["scheduled_for"])


def downgrade() -> None:
    op.drop_table("notifications")
    op.drop_table("appointments")
    op.drop_column("assistant_scenarios", "accepted_recommendations")
    op.drop_column("patients", "push_token")
    op.drop_column("patients", "preferred_channel")
    op.drop_column("patients", "phone_number")
