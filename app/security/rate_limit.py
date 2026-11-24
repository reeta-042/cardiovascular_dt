"""Small in-process sliding-window limiter for auth endpoints.

A multi-worker deployment must use a shared limiter at the gateway or in Redis;
this module is deliberately dependency-free and documented accordingly.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict

from app.errors import StageError


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_seconds: float = 60.0):
        self.limit = max(1, int(limit))
        self.window_seconds = float(window_seconds)
        self._events: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, *, now: float | None = None) -> bool:
        moment = time.monotonic() if now is None else float(now)
        cutoff = moment - self.window_seconds
        with self._lock:
            events = self._events[key]
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                return False
            events.append(moment)
            return True

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._events.clear()
            else:
                self._events.pop(key, None)


_limiter: SlidingWindowLimiter | None = None
_limiter_lock = threading.Lock()


def _get_limiter() -> SlidingWindowLimiter:
    global _limiter
    from deployment.config import settings
    with _limiter_lock:
        if (_limiter is None
                or _limiter.limit != settings.login_rate_limit_per_minute):
            _limiter = SlidingWindowLimiter(
                settings.login_rate_limit_per_minute, 60.0)
        return _limiter


def enforce_auth_rate_limit(key: str) -> None:
    if not _get_limiter().allow(key):
        raise StageError("auth", "rate_limited",
                         "too many authentication attempts; retry later", 429)


def reset_rate_limits() -> None:
    _get_limiter().reset()
