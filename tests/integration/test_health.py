import redis.asyncio as aioredis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.config import settings


async def test_postgres_health_and_schema() -> None:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    try:
        async with engine.connect() as conn:
            ping = await conn.scalar(text("SELECT 1"))
            assert ping == 1

            table = await conn.scalar(text("SELECT to_regclass('public.articles')"))
            assert table == "articles"

            ext = await conn.scalar(
                text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
            )
            assert ext == "vector"
    finally:
        await engine.dispose()


async def test_redis_health() -> None:
    client = aioredis.from_url(settings.redis_url)
    try:
        assert await client.ping() is True
    finally:
        await client.aclose()
