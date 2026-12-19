from collections.abc import AsyncGenerator

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.api.app import app
from media_intel.config import settings
from media_intel.storage.db import get_session


async def test_prometheus_metrics_and_retry_failed_dry_run() -> None:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_session() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/metrics")
            assert resp.status_code == 200
            assert "text/plain" in resp.headers["content-type"]
            assert "media_intel_articles_total" in resp.text
            assert "media_intel_sentinel_open_alerts" in resp.text

            retry_resp = await client.post(
                "/ops/enrichment/retry-failed",
                json={"limit": 10, "dry_run": True},
            )
            assert retry_resp.status_code == 200
            assert retry_resp.json()["dry_run"] is True
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
