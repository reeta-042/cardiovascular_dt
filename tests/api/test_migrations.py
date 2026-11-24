"""Alembic upgrade/downgrade tests against SQLite."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from deployment.config import settings

ROOT = Path(__file__).resolve().parent.parent.parent


class MigrationTests(unittest.TestCase):
    def _config(self, url: str) -> Config:
        config = Config(str(ROOT / "alembic.ini"))
        config.set_main_option("script_location", str(ROOT / "migrations"))
        config.set_main_option("sqlalchemy.url", url)
        return config

    def test_upgrade_creates_identity_tenant_device_tables(self):
        original = settings.database_url
        object.__setattr__(settings, "database_url", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                db_path = Path(tmp) / "migrations.db"
                url = f"sqlite:///{db_path}"
                config = self._config(url)
                command.upgrade(config, "head")
                engine = create_engine(url)
                try:
                    inspector = inspect(engine)
                    tables = set(inspector.get_table_names())
                    patient_columns = {
                        column["name"]
                        for column in inspector.get_columns("patients")
                    }
                finally:
                    engine.dispose()
                for table in (
                    "patients", "clinical_records", "twin_events",
                    "audit_entries", "users", "refresh_sessions",
                    "password_reset_tokens", "hospitals", "memberships",
                    "patient_access_grants", "devices", "sensor_uploads",
                    "edge_syncs", "assistant_scenarios",
                ):
                    self.assertIn(table, tables)
                for column in ("hospital_id", "consent_status",
                               "retention_policy", "deleted_at"):
                    self.assertIn(column, patient_columns)
        finally:
            object.__setattr__(settings, "database_url", original)

    def test_downgrade_to_base_removes_new_tables(self):
        original = settings.database_url
        object.__setattr__(settings, "database_url", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                db_path = Path(tmp) / "migrations_down.db"
                url = f"sqlite:///{db_path}"
                config = self._config(url)
                command.upgrade(config, "head")
                command.downgrade(config, "base")
                engine = create_engine(url)
                try:
                    tables = set(inspect(engine).get_table_names())
                finally:
                    engine.dispose()
                self.assertNotIn("users", tables)
                self.assertNotIn("sensor_uploads", tables)
                self.assertNotIn("assistant_scenarios", tables)
                self.assertNotIn("patients", tables)
        finally:
            object.__setattr__(settings, "database_url", original)


if __name__ == "__main__":
    unittest.main()
