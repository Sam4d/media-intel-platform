from collections.abc import AsyncGenerator

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.api.app import app
from media_intel.config import settings
from media_intel.storage.db import get_session


async def test_health_stats_and_search_endpoints() -> None:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_session() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json()["status"] == "ok"

            stats_resp = await client.get("/stats")
            assert stats_resp.status_code == 200
            data = stats_resp.json()
            assert data["articles"]["total"] >= 1
            assert "dlq" in data["streams"]

            search_resp = await client.get("/articles/search", params={"q": "Ukraine", "limit": 5})
            assert search_resp.status_code == 200
            body = search_resp.json()
            assert body["query"] == "Ukraine"
            assert isinstance(body["items"], list)
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
