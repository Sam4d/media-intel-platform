import httpx
from fastapi import Depends, FastAPI

from media_intel.api.security import InBriefRateLimiter, enforce_inbrief_guard


def test_rate_limiter_enforces_sliding_window() -> None:
    limiter = InBriefRateLimiter(max_requests=2, window_seconds=60.0)
    assert limiter.check("client-a", now=100.0) is True
    assert limiter.check("client-a", now=110.0) is True
    assert limiter.check("client-a", now=120.0) is False
    assert limiter.check("client-a", now=161.0) is True


async def test_enforce_inbrief_guard_checks_api_key(monkeypatch) -> None:
    monkeypatch.setenv("MEDIA_INTEL_API_KEY", "secret-test-key")
    app = FastAPI()

    @app.post("/guarded", dependencies=[Depends(enforce_inbrief_guard)])
    async def guarded() -> dict[str, str]:
        return {"ok": "yes"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        denied = await client.post("/guarded")
        assert denied.status_code == 401

        allowed = await client.post("/guarded", headers={"X-API-Key": "secret-test-key"})
        assert allowed.status_code == 200
