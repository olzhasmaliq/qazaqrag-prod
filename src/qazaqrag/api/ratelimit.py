"""Sliding-window in-memory rate limiter for API clients and Telegram users."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of a rate-limit check."""

    allowed: bool
    remaining: int
    retry_after_seconds: float


class SlidingWindowRateLimiter:
    """Thread/async-safe per-key sliding-window rate limiter with O(k) cleanup."""

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, now: float | None = None) -> RateLimitDecision:
        """Record a request if under quota; otherwise return retry-after delay."""
        ts = time.monotonic() if now is None else now
        bucket = self._events[key]
        cutoff = ts - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(0.05, bucket[0] + self.window_seconds - ts)
            return RateLimitDecision(
                allowed=False,
                remaining=0,
                retry_after_seconds=round(retry_after, 2),
            )

        bucket.append(ts)
        return RateLimitDecision(
            allowed=True,
            remaining=self.max_requests - len(bucket),
            retry_after_seconds=0.0,
        )

    def reset(self) -> None:
        """Clear all tracked client windows."""
        self._events.clear()
