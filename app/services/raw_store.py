"""Encrypted raw packet retention.

Raw packets are never written to the relational database. When a patient
consents to raw retention and a retention policy is active, the packet is
encrypted client-side (AES-256-GCM when a key is configured) and written to
the private object store. Without an object store the derived-only result is
still processed and the skip reason is recorded.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
from typing import Any, Dict, Optional

from deployment.config import settings

RAW_POLICIES = {
    "raw_30d": 30,
    "raw_90d": 90,
    "raw_1y": 365,
}


def _key() -> Optional[bytes]:
    material = settings.raw_packet_encryption_key
    if not material:
        return None
    try:
        decoded = base64.urlsafe_b64decode(material.encode())
        if len(decoded) in (16, 24, 32):
            return decoded
    except Exception:
        pass
    return hashlib.sha256(material.encode("utf-8")).digest()


def _encrypt(data: bytes) -> tuple[bytes, str]:
    key = _key()
    if key is None:
        return data, "none"
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    nonce = secrets.token_bytes(12)
    ciphertext = AESGCM(key).encrypt(nonce, data, b"cardiotwin-raw-v1")
    return nonce + ciphertext, "aes-256-gcm"


def maybe_store_raw(packet_bytes: bytes, *, upload_id: str,
                    patient_id: str, hospital_id: Optional[str],
                    consent_status: str, retention_policy: str,
                    raw_requested: bool) -> Dict[str, Any]:
    if not raw_requested:
        return {"stored": False, "reason": "not_requested"}
    if consent_status != "granted":
        return {"stored": False, "reason": "consent_not_granted"}
    days = RAW_POLICIES.get(retention_policy)
    if days is None:
        return {"stored": False, "reason": "derived_only_policy"}
    if not settings.object_store_bucket:
        return {"stored": False, "reason": "object_store_not_configured"}

    now = time.time()
    prefix = hospital_id or "unassigned"
    key = f"raw/{prefix}/{patient_id}/{time.strftime('%Y/%m', time.gmtime(now))}/{upload_id}.ctbin"
    body, mode = _encrypt(packet_bytes)
    try:
        import boto3
        client = boto3.client(
            "s3",
            endpoint_url=settings.object_store_endpoint,
            aws_access_key_id=settings.object_store_access_key,
            aws_secret_access_key=settings.object_store_secret_key,
            region_name=settings.object_store_region,
            use_ssl=settings.object_store_use_ssl,
        )
        extra = {}
        if settings.object_store_sse:
            extra["ServerSideEncryption"] = settings.object_store_sse
        client.put_object(
            Bucket=settings.object_store_bucket,
            Key=key,
            Body=body,
            ContentType="application/octet-stream",
            Metadata={
                "patient-id": patient_id,
                "upload-id": upload_id,
                "encryption": mode,
                "retention-days": str(days),
            },
            **extra,
        )
    except Exception as exc:
        return {
            "stored": False,
            "reason": "object_store_error",
            "error": type(exc).__name__,
        }
    return {
        "stored": True,
        "object_key": key,
        "raw_sha256": hashlib.sha256(packet_bytes).hexdigest(),
        "raw_size": len(packet_bytes),
        "encryption_mode": mode,
        "retention_policy": retention_policy,
        "retention_expires_at": now + days * 86400,
    }
