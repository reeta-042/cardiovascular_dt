"""Runtime configuration (environment only -- no secrets in source)."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _model_path(filename: str) -> Path:
    """Resolve an artifact under CARDIOTWIN_MODEL_DIR, else the repository root."""
    model_dir = os.environ.get("CARDIOTWIN_MODEL_DIR")
    return (Path(model_dir) if model_dir else ROOT) / filename


def _prognosis_path() -> Path:
    """Resolve the optional trajectory model independently of serving artifacts."""
    explicit = os.environ.get("CARDIOTWIN_PROGNOSIS_MODEL")
    if explicit:
        return Path(explicit)
    model_dir = os.environ.get("CARDIOTWIN_MODEL_DIR")
    if model_dir:
        return Path(model_dir) / "hypertension_trajectory_model.joblib"
    return ROOT / "data" / "hypertension_trajectory_model.joblib"


def _csv(name: str) -> tuple:
    raw = os.environ.get(name, "")
    return tuple(value.strip() for value in raw.split(",") if value.strip())


def _bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _jwt_secret() -> str:
    """Use an injected secret; generate an ephemeral one for local dev only."""
    return os.environ.get("CARDIOTWIN_JWT_SECRET") or secrets.token_urlsafe(48)


@dataclass(frozen=True)
class Settings:
    api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("CARDIOTWIN_API_KEY") or None)
    max_upload_mb: int = field(
        default_factory=lambda: _int("CARDIOTWIN_MAX_UPLOAD_MB", 20))
    sensor_timeout_s: float = field(
        default_factory=lambda: _float("CARDIOTWIN_SENSOR_TIMEOUT_S", 30.0))
    unpaired_test_hospitals: tuple = field(
        default_factory=lambda: _csv("CARDIOTWIN_UNPAIRED_TEST_HOSPITALS"))
    max_store_patients: int = field(
        default_factory=lambda: _int("CARDIOTWIN_MAX_STORE_PATIENTS", 500))
    audit_dir: Optional[Path] = field(
        default_factory=lambda: (
            Path(os.environ["CARDIOTWIN_AUDIT_DIR"])
            if os.environ.get("CARDIOTWIN_AUDIT_DIR") else None))
    cors_origins: tuple = field(
        default_factory=lambda: _csv("CARDIOTWIN_CORS_ORIGINS"))
    database_url: Optional[str] = field(
        default_factory=lambda: os.environ.get("DATABASE_URL") or None)
    object_store_endpoint: Optional[str] = field(
        default_factory=lambda: (
            os.environ.get("OBJECT_STORE_ENDPOINT")
            or os.environ.get("OBS_ENDPOINT") or None))
    object_store_bucket: Optional[str] = field(
        default_factory=lambda: (
            os.environ.get("OBJECT_STORE_BUCKET")
            or os.environ.get("OBS_BUCKET") or None))
    object_store_access_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("OBJECT_STORE_ACCESS_KEY") or None)
    object_store_secret_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("OBJECT_STORE_SECRET_KEY") or None)
    object_store_region: str = field(
        default_factory=lambda: os.environ.get("OBJECT_STORE_REGION", "us-east-1"))
    object_store_use_ssl: bool = field(
        default_factory=lambda: _bool("OBJECT_STORE_USE_SSL", False))
    object_store_sse: str = field(
        default_factory=lambda: os.environ.get("OBJECT_STORE_SSE", ""))
    raw_packet_retention_days: int = field(
        default_factory=lambda: _int("CARDIOTWIN_RAW_PACKET_RETENTION_DAYS", 30))
    raw_packet_encryption_key: Optional[str] = field(
        default_factory=lambda: os.environ.get(
            "CARDIOTWIN_RAW_PACKET_ENCRYPTION_KEY") or None)
    ollama_enabled: bool = field(
        default_factory=lambda: _bool("OLLAMA_ENABLED", False))
    ollama_required: bool = field(
        default_factory=lambda: _bool("OLLAMA_REQUIRED", False))
    ollama_url: str = field(
        default_factory=lambda: os.environ.get(
            "OLLAMA_URL", "http://localhost:11434"))
    ollama_model: str = field(
        default_factory=lambda: os.environ.get(
            "OLLAMA_MODEL", "qwen2.5:3b"))
    ollama_timeout_s: float = field(
        default_factory=lambda: _float("OLLAMA_TIMEOUT_S", 10.0))
    ollama_allow_remote: bool = field(
        default_factory=lambda: _bool("OLLAMA_ALLOW_REMOTE", False))
    llm_provider: str = field(
        default_factory=lambda: os.environ.get("LLM_PROVIDER", "auto").strip().lower())
    llm_api_enabled: bool = field(
        default_factory=lambda: _bool("LLM_API_ENABLED", True))
    gemini_api_key: Optional[str] = field(
        default_factory=lambda: (
            os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or None))
    gemini_model: str = field(
        default_factory=lambda: os.environ.get(
            "GEMINI_MODEL", "gemini-4-hydrogen"))
    gemini_thinking_level: Optional[str] = field(
        default_factory=lambda: os.environ.get("GEMINI_THINKING_LEVEL") or None)
    subq_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("SUBQ_API_KEY") or None)
    subq_api_url: str = field(
        default_factory=lambda: os.environ.get(
            "SUBQ_API_URL", "https://api.subq.ai/v1"))
    subq_model: str = field(
        default_factory=lambda: os.environ.get(
            "SUBQ_MODEL", "subq-savant-1.4"))
    subq_reasoning_effort: str = field(
        default_factory=lambda: os.environ.get(
            "SUBQ_REASONING_EFFORT", "low"))
    llm_api_key: Optional[str] = field(
        default_factory=lambda: (
            os.environ.get("LLM_API_KEY")
            or os.environ.get("GROQ_API_KEY")
            or os.environ.get("QWEN_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or None))
    llm_api_url: str = field(
        default_factory=lambda: os.environ.get(
            "LLM_API_URL",
            "https://api.groq.com/openai/v1"))
    llm_api_model: str = field(
        default_factory=lambda: os.environ.get(
            "LLM_API_MODEL", "qwen/qwen3.8-27b"))
    llm_api_timeout_s: float = field(
        default_factory=lambda: _float("LLM_API_TIMEOUT_S", 15.0))
    # Optional dual-channel patient follow-up notifications (SMS + Push).
    sms_provider: str = field(
        default_factory=lambda: os.environ.get("SMS_PROVIDER", "sandbox").strip().lower())
    sms_api_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("SMS_API_KEY") or None)
    sms_sender_id: str = field(
        default_factory=lambda: os.environ.get("SMS_SENDER_ID", "CardioSynx"))
    sms_username: Optional[str] = field(
        default_factory=lambda: os.environ.get("SMS_USERNAME") or None)
    twilio_account_sid: Optional[str] = field(
        default_factory=lambda: os.environ.get("TWILIO_ACCOUNT_SID") or None)
    twilio_auth_token: Optional[str] = field(
        default_factory=lambda: os.environ.get("TWILIO_AUTH_TOKEN") or None)
    twilio_from_number: Optional[str] = field(
        default_factory=lambda: os.environ.get("TWILIO_FROM_NUMBER") or None)
    fcm_server_key: Optional[str] = field(
        default_factory=lambda: os.environ.get("FCM_SERVER_KEY") or None)
    cron_secret: Optional[str] = field(
        default_factory=lambda: os.environ.get("CARDIOTWIN_CRON_SECRET") or None)
    jwt_secret: str = field(default_factory=_jwt_secret)
    jwt_secret_configured: bool = field(
        default_factory=lambda: bool(os.environ.get("CARDIOTWIN_JWT_SECRET")))
    jwt_previous_secrets: tuple = field(
        default_factory=lambda: _csv("CARDIOTWIN_JWT_PREVIOUS_SECRETS"))
    jwt_issuer: str = field(
        default_factory=lambda: os.environ.get(
            "CARDIOTWIN_JWT_ISSUER", "cardiotwin"))
    jwt_audience: str = field(
        default_factory=lambda: os.environ.get(
            "CARDIOTWIN_JWT_AUDIENCE", "cardiotwin-api"))
    access_token_ttl_s: int = field(
        default_factory=lambda: _int("CARDIOTWIN_ACCESS_TOKEN_TTL_S", 900))
    refresh_token_ttl_s: int = field(
        default_factory=lambda: _int(
            "CARDIOTWIN_REFRESH_TOKEN_TTL_S", 30 * 24 * 3600))
    password_reset_ttl_s: int = field(
        default_factory=lambda: _int("CARDIOTWIN_PASSWORD_RESET_TTL_S", 3600))
    password_min_length: int = field(
        default_factory=lambda: _int("CARDIOTWIN_PASSWORD_MIN_LENGTH", 10))
    auth_required: bool = field(
        default_factory=lambda: _bool("CARDIOTWIN_AUTH_REQUIRED", False))
    login_rate_limit_per_minute: int = field(
        default_factory=lambda: _int("CARDIOTWIN_LOGIN_RATE_LIMIT", 10))
    expose_reset_token: bool = field(
        default_factory=lambda: _bool("CARDIOTWIN_EXPOSE_RESET_TOKEN", False))
    artifact_manifest: Path = field(
        default_factory=lambda: ROOT / "deployment" / "artifact_manifest.json")
    model_dir: Path = field(
        default_factory=lambda: (
            Path(os.environ["CARDIOTWIN_MODEL_DIR"])
            if os.environ.get("CARDIOTWIN_MODEL_DIR") else ROOT))
    easyocr_model_dir: Optional[Path] = field(
        default_factory=lambda: (
            Path(os.environ["CARDIOTWIN_EASYOCR_MODEL_DIR"])
            if os.environ.get("CARDIOTWIN_EASYOCR_MODEL_DIR") else None))
    root_dir: Path = ROOT
    sensor_checkpoint: Path = field(
        default_factory=lambda: _model_path("cardiosynx_sensor.ckpt"))
    sensor_weights_npz: Path = field(
        default_factory=lambda: _model_path("cardiosynx_sensor_weights.npz"))
    phi_checkpoint: Path = field(
        default_factory=lambda: _model_path("phi_M_surrogate.ckpt"))
    phi_norm_stats: Path = field(
        default_factory=lambda: _model_path("phi_M_norm_stats.npz"))
    feature_stats: Path = field(
        default_factory=lambda: _model_path("deploy_feature_stats.npz"))
    cardiosynx_checkpoint: Path = field(
        default_factory=lambda: _model_path("cardiosynx.ckpt"))
    cardiosynx_weights_npz: Path = field(
        default_factory=lambda: _model_path("cardiosynx_weights.npz"))
    slim_mode: bool = field(
        default_factory=lambda: _bool("CARDIOTWIN_SLIM_MODE", False))
    prognosis_model: Path = field(default_factory=_prognosis_path)

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key)

    def device_pairing_required(self, hospital_id: Optional[str]) -> bool:
        """Only explicitly listed test clinics can use unpaired app captures."""
        return not hospital_id or hospital_id not in self.unpaired_test_hospitals

    def describe(self) -> dict:
        return {
            "auth": {
                "api_key": "configured" if self.auth_enabled else "disabled",
                "jwt": ("configured" if self.jwt_secret_configured
                        else "ephemeral_dev_only"),
                "required": self.auth_required,
                "access_ttl_s": self.access_token_ttl_s,
                "refresh_ttl_s": self.refresh_token_ttl_s,
            },
            "max_upload_mb": self.max_upload_mb,
            "sensor_timeout_s": self.sensor_timeout_s,
            "max_store_patients": self.max_store_patients,
            "audit": (
                str(self.audit_dir) if self.audit_dir
                else ("database" if self.database_url else "disabled")),
            "cors": list(self.cors_origins) or "disabled",
            "database": "configured" if self.database_url else "in_memory",
            "object_storage": (
                "configured" if self.object_store_bucket else "disabled"),
            "raw_packet_retention_days": self.raw_packet_retention_days,
            "raw_packet_encryption": (
                "client_side_aes_gcm" if self.raw_packet_encryption_key
                else ("object_store_sse" if self.object_store_bucket
                      else "disabled")),
            "ollama": {
                "enabled": self.ollama_enabled,
                "required": self.ollama_required,
                "model": self.ollama_model,
            },
            "llm_api": {
                "provider": (
                    "gemini" if (self.llm_provider == "gemini" or self.gemini_api_key)
                    else ("subq" if (self.llm_provider == "subq" or self.subq_api_key)
                          else ("openai_compatible" if self.llm_api_key else "none"))
                ),
                "enabled": bool(self.llm_api_enabled and (self.gemini_api_key or self.subq_api_key or self.llm_api_key)),
                "configured": bool(self.gemini_api_key or self.subq_api_key or self.llm_api_key),
                "model": (
                    self.gemini_model
                    if (self.llm_provider == "gemini" or self.gemini_api_key)
                    else (self.subq_model if (self.llm_provider == "subq" or self.subq_api_key)
                          else self.llm_api_model)
                ),
                "fallback_model": (
                    self.subq_model if self.subq_api_key else (self.llm_api_model if self.llm_api_key else None)
                ),
            },
            "notifications": {
                "sms_provider": self.sms_provider,
                "sms_configured": bool(self.sms_api_key or (self.twilio_account_sid and self.twilio_auth_token)),
                "push_providers": ["expo"] + (["fcm"] if self.fcm_server_key else []),
            },
            "model_dir": str(self.model_dir),
            "easyocr_model_dir": (
                str(self.easyocr_model_dir) if self.easyocr_model_dir
                else "default_cache"),
        }


settings = Settings()
