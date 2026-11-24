"""Access-token signing/verification and opaque refresh-token helpers.

Access tokens are short-lived HS256 JWTs. Refresh tokens are opaque random
strings stored only as SHA-256 hashes so a database leak cannot be replayed.
Key rotation is supported through `CARDIOTWIN_JWT_PREVIOUS_SECRETS`.
"""

from __future__ import annotations

import hashlib
import secrets
import time
import uuid
from typing import Any, Dict, Iterable, Optional, Tuple

import jwt
from jwt import InvalidTokenError

from app.errors import StageError
from deployment.config import settings

TOKEN_TYPE_ACCESS = "access"
CLOCK_SKEW_LEEWAY_S = 30


def _signing_secrets() -> Tuple[str, ...]:
    values = [settings.jwt_secret]
    values.extend(settings.jwt_previous_secrets)
    return tuple(v for v in values if v)


def create_access_token(
    *,
    user_id: str,
    session_id: str,
    hospital_id: Optional[str],
    roles: Iterable[str],
    session_version: int,
    now: Optional[float] = None,
) -> Tuple[str, int]:
    issued = int(time.time() if now is None else now)
    expires = issued + int(settings.access_token_ttl_s)
    payload: Dict[str, Any] = {
        "sub": user_id,
        "typ": TOKEN_TYPE_ACCESS,
        "sid": session_id,
        "hid": hospital_id,
        "roles": sorted(set(roles)),
        "ver": int(session_version),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "iat": issued,
        "nbf": issued,
        "exp": expires,
        "jti": str(uuid.uuid4()),
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm="HS256")
    return token, expires - issued


def decode_access_token(token: str) -> Dict[str, Any]:
    last_error: Optional[Exception] = None
    for secret in _signing_secrets():
        try:
            claims = jwt.decode(
                token,
                secret,
                algorithms=["HS256"],
                audience=settings.jwt_audience,
                issuer=settings.jwt_issuer,
                leeway=CLOCK_SKEW_LEEWAY_S,
                options={
                    "require": ["sub", "typ", "iss", "aud", "iat", "exp"],
                    "verify_aud": True,
                    "verify_iss": True,
                },
            )
            if claims.get("typ") != TOKEN_TYPE_ACCESS:
                raise StageError("auth", "invalid_token",
                                 "token is not an access token", 401)
            return claims
        except StageError:
            raise
        except InvalidTokenError as exc:
            last_error = exc
    raise StageError(
        "auth", "invalid_token",
        "access token is invalid or expired", 401,
        {"reason": type(last_error).__name__ if last_error else "unknown"})


def new_refresh_token() -> str:
    return secrets.token_urlsafe(48)


def hash_refresh_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def access_ttl_seconds() -> int:
    return int(settings.access_token_ttl_s)


def refresh_ttl_seconds() -> int:
    return int(settings.refresh_token_ttl_s)
