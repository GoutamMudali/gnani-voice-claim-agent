"""In-memory sliding-window rate limiter for HTTP and WebSocket routes."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

from fastapi import Request


@dataclass(frozen=True)
class RateLimitRule:
    max_requests: int
    window_seconds: int


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int


def get_client_ip(request: Request) -> str:
    """Extract client IP, respecting Cloudflare/reverse proxy headers."""
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.strip()
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class SlidingWindowRateLimiter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, key: str, rule: RateLimitRule, *, now: Optional[float] = None) -> RateLimitResult:
        ts = now if now is not None else time.monotonic()
        cutoff = ts - rule.window_seconds
        with self._lock:
            q = self._buckets.get(key)
            if q is None:
                q = deque()
                self._buckets[key] = q
            while q and q[0] <= cutoff:
                q.popleft()

            if len(q) >= rule.max_requests:
                retry_after = max(1, math.ceil(q[0] + rule.window_seconds - ts))
                return RateLimitResult(
                    allowed=False,
                    limit=rule.max_requests,
                    remaining=0,
                    retry_after=retry_after,
                )

            q.append(ts)
            remaining = max(0, rule.max_requests - len(q))
            return RateLimitResult(
                allowed=True,
                limit=rule.max_requests,
                remaining=remaining,
                retry_after=0,
            )

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()
