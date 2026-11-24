"""Identity, sessions, hospitals, memberships, grants, and tenant columns.

Revision ID: 0002_identity_tenancy
Revises: 0001_initial
Create Date: 2026-11-18
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0002_identity_tenancy"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("email_normalized", sa.String(length=320), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("full_name", sa.String(length=200), nullable=True),
        sa.Column("account_type", sa.String(length=32), nullable=False,
                  server_default="staff"),
        sa.Column("status", sa.String(length=32), nullable=False,
                  server_default="active"),
        sa.Column("email_verified", sa.Boolean(), nullable=False,
                  server_default=sa.text("false")),
        sa.Column("mfa_enabled", sa.Boolean(), nullable=False,
                  server_default=sa.text("false")),
        sa.Column("session_version", sa.Integer(), nullable=False,
                  server_default="0"),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.Float(), nullable=False),
        sa.Column("last_login_at", sa.Float(), nullable=True),
        sa.Column("deleted_at", sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_users_email_normalized", "users",
                    ["email_normalized"], unique=True)

    op.create_table(
        "hospitals",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False,
                  server_default="active"),
        sa.Column("settings", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.Float(), nullable=False),
        sa.Column("deleted_at", sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "refresh_sessions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("family_id", sa.String(length=36), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("session_version", sa.Integer(), nullable=False,
                  server_default="0"),
        sa.Column("issued_at", sa.Float(), nullable=False),
        sa.Column("expires_at", sa.Float(), nullable=False),
        sa.Column("revoked_at", sa.Float(), nullable=True),
        sa.Column("replaced_by", sa.String(length=36), nullable=True),
        sa.Column("device_metadata", sa.JSON(), nullable=False),
        sa.Column("ip_address", sa.String(length=64), nullable=True),
        sa.Column("user_agent", sa.String(length=512), nullable=True),
        sa.Column("last_used_at", sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_refresh_sessions_user_id", "refresh_sessions",
                    ["user_id"])
    op.create_index("ix_refresh_sessions_family_id", "refresh_sessions",
                    ["family_id"])
    op.create_index("ix_refresh_sessions_expires_at", "refresh_sessions",
                    ["expires_at"])
    op.create_index("ix_refresh_sessions_token_hash", "refresh_sessions",
                    ["token_hash"], unique=True)

    op.create_table(
        "password_reset_tokens",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.Column("expires_at", sa.Float(), nullable=False),
        sa.Column("used_at", sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_password_reset_tokens_user_id",
                    "password_reset_tokens", ["user_id"])
    op.create_index("ix_password_reset_tokens_token_hash",
                    "password_reset_tokens", ["token_hash"], unique=True)

    op.create_table(
        "memberships",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("hospital_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False,
                  server_default="active"),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["hospital_id"], ["hospitals.id"]),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("hospital_id", "user_id",
                            name="uq_membership_user"),
    )
    op.create_index("ix_memberships_hospital_id", "memberships",
                    ["hospital_id"])
    op.create_index("ix_memberships_user_id", "memberships", ["user_id"])
    op.create_index("ix_memberships_hospital_user", "memberships",
                    ["hospital_id", "user_id"])

    op.create_table(
        "patient_access_grants",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("patient_id", sa.String(length=255), nullable=False),
        sa.Column("grantee_user_id", sa.String(length=36), nullable=False),
        sa.Column("granted_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("scope", sa.String(length=64), nullable=False,
                  server_default="read"),
        sa.Column("status", sa.String(length=32), nullable=False,
                  server_default="active"),
        sa.Column("expires_at", sa.Float(), nullable=True),
        sa.Column("created_at", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.Float(), nullable=False),
        sa.ForeignKeyConstraint(["grantee_user_id"], ["users.id"]),
        sa.ForeignKeyConstraint(["granted_by_user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("patient_id", "grantee_user_id",
                            name="uq_patient_grant_user"),
    )
    op.create_index("ix_patient_access_grants_patient_id",
                    "patient_access_grants", ["patient_id"])
    op.create_index("ix_patient_access_grants_grantee_user_id",
                    "patient_access_grants", ["grantee_user_id"])

    with op.batch_alter_table("patients") as batch:
        batch.add_column(sa.Column("hospital_id", sa.String(length=36),
                                   nullable=True))
        batch.add_column(sa.Column("external_id", sa.String(length=255),
                                   nullable=True))
        batch.add_column(sa.Column("consent_status", sa.String(length=32),
                                   nullable=False, server_default="unknown"))
        batch.add_column(sa.Column("retention_policy", sa.String(length=64),
                                   nullable=False,
                                   server_default="derived_only"))
        batch.add_column(sa.Column("created_at", sa.Float(), nullable=True))
        batch.add_column(sa.Column("deleted_at", sa.Float(), nullable=True))
        batch.add_column(sa.Column("full_name", sa.String(length=200),
                                   nullable=True))
        batch.add_column(sa.Column("date_of_birth", sa.String(length=32),
                                   nullable=True))
        batch.add_column(sa.Column("sex", sa.String(length=16),
                                   nullable=True))
    op.create_index("ix_patients_hospital_id", "patients", ["hospital_id"])

    with op.batch_alter_table("audit_entries") as batch:
        batch.add_column(sa.Column("actor_user_id", sa.String(length=36),
                                   nullable=True))
        batch.add_column(sa.Column("hospital_id", sa.String(length=36),
                                   nullable=True))
        batch.add_column(sa.Column("action", sa.String(length=64),
                                   nullable=True))
        batch.add_column(sa.Column("resource", sa.String(length=255),
                                   nullable=True))
    op.create_index("ix_audit_entries_actor_user_id", "audit_entries",
                    ["actor_user_id"])
    op.create_index("ix_audit_entries_hospital_id", "audit_entries",
                    ["hospital_id"])


def downgrade() -> None:
    op.drop_index("ix_audit_entries_hospital_id", table_name="audit_entries")
    op.drop_index("ix_audit_entries_actor_user_id", table_name="audit_entries")
    with op.batch_alter_table("audit_entries") as batch:
        batch.drop_column("resource")
        batch.drop_column("action")
        batch.drop_column("hospital_id")
        batch.drop_column("actor_user_id")

    op.drop_index("ix_patients_hospital_id", table_name="patients")
    with op.batch_alter_table("patients") as batch:
        batch.drop_column("sex")
        batch.drop_column("date_of_birth")
        batch.drop_column("full_name")
        batch.drop_column("deleted_at")
        batch.drop_column("created_at")
        batch.drop_column("retention_policy")
        batch.drop_column("consent_status")
        batch.drop_column("external_id")
        batch.drop_column("hospital_id")

    op.drop_index("ix_patient_access_grants_grantee_user_id",
                  table_name="patient_access_grants")
    op.drop_index("ix_patient_access_grants_patient_id",
                  table_name="patient_access_grants")
    op.drop_table("patient_access_grants")

    op.drop_index("ix_memberships_hospital_user", table_name="memberships")
    op.drop_index("ix_memberships_user_id", table_name="memberships")
    op.drop_index("ix_memberships_hospital_id", table_name="memberships")
    op.drop_table("memberships")

    op.drop_index("ix_password_reset_tokens_token_hash",
                  table_name="password_reset_tokens")
    op.drop_index("ix_password_reset_tokens_user_id",
                  table_name="password_reset_tokens")
    op.drop_table("password_reset_tokens")

    op.drop_index("ix_refresh_sessions_token_hash",
                  table_name="refresh_sessions")
    op.drop_index("ix_refresh_sessions_expires_at",
                  table_name="refresh_sessions")
    op.drop_index("ix_refresh_sessions_family_id",
                  table_name="refresh_sessions")
    op.drop_index("ix_refresh_sessions_user_id", table_name="refresh_sessions")
    op.drop_table("refresh_sessions")

    op.drop_table("hospitals")
    op.drop_index("ix_users_email_normalized", table_name="users")
    op.drop_table("users")
