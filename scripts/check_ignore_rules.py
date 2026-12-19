#!/usr/bin/env python3
"""Verify that ignore rules protect secrets/data and do not hide source.

Used by the repository gate. Exits non-zero when
an expectation fails so CI can block the change.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Active source, tests, migrations, READMEs and deployment files must stay
# commit-able. These paths are checked as if they were newly added.
SOURCE_PATHS = (
    "README.md",
    "benchmark/README.md",
    "assets/fig5_v2_benchmark_results.png",
    "synthetic_wave_features.npz",
    "scripts/clinic_demo.py",
    "sensor/offline.py",
    "requirements-gateway.txt",
    "agents/dialogue.py",
    "twin/care.py",
    "app/services/care.py",
    "benchmark/cardiosynx_audit.py",
    "app/main.py",
    "app/routers/auth.py",
    "app/security/tokens.py",
    "agents/agent_one.py",
    "sensor/binary_packet.py",
    "tests/api/test_api.py",
    "tests/sensor/test_binary_packet.py",
    "migrations/versions/0002_identity_tenancy.py",
    "deployment/config.py",
    "scripts/check_ignore_rules.py",
    "Dockerfile",
    "Dockerfile.render",
    "docker-compose.yml",
    "render.yaml",
    "requirements.lock",
    "requirements-render.txt",
    "cardiosynx_sensor_weights.npz",
    "cardiosynx_weights.npz",
    ".env.example",
)

# Secrets, real packets, raw waveforms, local databases, and generated
# artifacts must never be added.
IGNORED_PATHS = (
    "submission/figures/clinic-workflow.png",
    "CardioSynx_Entry_Information_Form_Final.docx",
    "~$rdioSynx_Entry_Information_Form_Final.docx",
    "notes/draft.doc",
    "notes/draft.DOCX",
    "nested/draft.PDF",
    "CARDIOSYNX_APP_HANDOFF.md",
    "assets/CardioSynx_synthetic_consult.pdf",
    "assets/fig6_hardware_end_to_end_workflow.png",
    "benchmark/cardiosynx_audit_results.txt",
    "clinic/visit.ctb1",
    "gateway.sqlite-wal",
    ".env",
    ".env.production",
    "docs/api.md",
    "files_not_in_use/prior_aware_cohort_metrics.json",
    "secrets/api.pem",
    "kubeconfig.prod",
    "id_rsa",
    "data/patients.db",
    "audit/entry.json",
    "logs/api.log",
    "models/cardiosynx_sensor.ckpt",
    "archived_models/v1_baseline/cardiosynx.ckpt",
    "training_notebooks/01_ehr_prior_calibration_audit.ipynb",
    "artifacts/export.tar",
    "raw_uploads/packet.bin",
    "waveforms/ecg.npy",
    "ocr_output/report.txt",
    ".EasyOCR/model.pth",
    "easyocr/craft_mlt_25k.pth",
    "eng.traineddata",
    "captures/real_patient.bin",
)

# Synthetic test packets are the only exception to the binary ignore rule.
ALLOWED_PATHS = (
    "tests/fixtures/synthetic_packets/sample.bin",
)


def is_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", "--", path],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git check-ignore failed for {path!r}")
    return result.returncode == 0


def main() -> int:
    failures = []
    for path in SOURCE_PATHS:
        if is_ignored(path):
            failures.append(f"source path is ignored: {path}")
    for path in IGNORED_PATHS:
        if not is_ignored(path):
            failures.append(f"sensitive/generated path is not ignored: {path}")
    for path in ALLOWED_PATHS:
        if is_ignored(path):
            failures.append(f"synthetic fixture path is ignored: {path}")

    if failures:
        print("ignore-rule check FAILED", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print("ignore-rule check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
