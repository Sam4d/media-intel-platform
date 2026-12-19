import os
import time
from collections import defaultdict, deque
from typing import Annotated

from fastapi import Header, HTTPException, Request


class InBriefRateLimiter:
    """Simple sliding-window rate limiter keyed by client IP or API key."""

    def __init__(self, max_requests: int = 12, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        bucket = self._buckets[key]
        cutoff = ts - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(ts)
        return True


_inbrief_limiter = InBriefRateLimiter(
    max_requests=int(os.getenv("INBRIEF_RATE_LIMIT_PER_MIN", "12")),
    window_seconds=60.0,
)


async def enforce_inbrief_guard(
    request: Request,
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    expected_key = os.getenv("MEDIA_INTEL_API_KEY", "").strip()
    if expected_key and x_api_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    client_ip = request.client.host if request.client else "unknown"
    bucket_key = x_api_key or client_ip
    if not _inbrief_limiter.check(bucket_key):
        raise HTTPException(
            status_code=429,
            detail="InBrief rate limit exceeded; retry shortly",
        )
