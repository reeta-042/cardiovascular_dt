"""Assistant what-if scenarios (separate from clinical event state).

Revision ID: 0004_assistant_scenarios
Revises: 0003_devices_uploads
Create Date: 2026-11-18
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0004_assistant_scenarios"
down_revision = "0003_devices_uploads"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "assistant_scenarios",
        sa.Column("scenario_id", sa.String(length=36), nullable=False),
        sa.Column("patient_id", sa.String(length=255), nullable=False),
        sa.Column("hospital_id", sa.String(length=36), nullable=True),
        sa.Column("actor_user_id", sa.String(length=36), nullable=True),
        sa.Column("requested_action", sa.JSON(), nullable=False),
        sa.Column("validated_action", sa.JSON(), nullable=False),
        sa.Column("result", sa.JSON(), nullable=False),
        sa.Column("chart_refs", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False,
                  server_default="active"),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.Float(), nullable=False),
        sa.Column("expires_at", sa.Float(), nullable=True),
        sa.Column("deleted_at", sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint("scenario_id"),
    )
    op.create_index("ix_assistant_scenarios_patient_id",
                    "assistant_scenarios", ["patient_id"])
    op.create_index("ix_assistant_scenarios_hospital_id",
                    "assistant_scenarios", ["hospital_id"])
    op.create_index("ix_assistant_scenarios_actor_user_id",
                    "assistant_scenarios", ["actor_user_id"])


def downgrade() -> None:
    op.drop_index("ix_assistant_scenarios_actor_user_id",
                  table_name="assistant_scenarios")
    op.drop_index("ix_assistant_scenarios_hospital_id",
                  table_name="assistant_scenarios")
    op.drop_index("ix_assistant_scenarios_patient_id",
                  table_name="assistant_scenarios")
    op.drop_table("assistant_scenarios")
