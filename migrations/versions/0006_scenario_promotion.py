"""What-if scenario promotion workflow for patient and cardiologist review.

Revision ID: 0006_scenario_promotion
Revises: 0005_link_codes_and_triage
Create Date: 2026-11-24
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0006_scenario_promotion"
down_revision = "0005_link_codes_and_triage"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("assistant_scenarios", sa.Column("promoted_to_patient", sa.Boolean(), nullable=False, server_default="0"))
    op.add_column("assistant_scenarios", sa.Column("promoted_to_cardiologist", sa.Boolean(), nullable=False, server_default="0"))
    op.add_column("assistant_scenarios", sa.Column("clinician_notes", sa.String(length=1000), nullable=True))
    op.add_column("assistant_scenarios", sa.Column("promoted_at", sa.Float(), nullable=True))
    op.add_column("assistant_scenarios", sa.Column("promoted_by_user_id", sa.String(length=36), nullable=True))


def downgrade() -> None:
    op.drop_column("assistant_scenarios", "promoted_by_user_id")
    op.drop_column("assistant_scenarios", "promoted_at")
    op.drop_column("assistant_scenarios", "clinician_notes")
    op.drop_column("assistant_scenarios", "promoted_to_cardiologist")
    op.drop_column("assistant_scenarios", "promoted_to_patient")
