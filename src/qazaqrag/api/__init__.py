"""FastAPI edge service, rate limiting, Prometheus metrics, and dark-crimson Console UI."""

from qazaqrag.api.main import app, create_app
from qazaqrag.api.ratelimit import SlidingWindowRateLimiter

__all__ = ["SlidingWindowRateLimiter", "app", "create_app"]
