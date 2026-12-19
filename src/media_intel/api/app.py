from collections.abc import AsyncGenerator
from typing import Annotated, Any

import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Query
from fastapi.responses import JSONResponse
from redis.exceptions import ResponseError
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from media_intel.api.intelligence import router as intelligence_router
from media_intel.api.metrics import router as metrics_router
from media_intel.api.ui import router as ui_router
from media_intel.config import settings
from media_intel.ingestion.worker import CONSUMER_GROUP
from media_intel.storage.db import get_session
from media_intel.storage.models import Article
from media_intel.streams import (
    STREAM_CLEAN_ARTICLES,
    STREAM_DLQ,
    STREAM_RAW_ARTICLES,
)

app = FastAPI(title="Media Intel Platform API", version="0.6.0")
app.include_router(ui_router)
app.include_router(intelligence_router)
app.include_router(metrics_router)


async def get_redis() -> AsyncGenerator[aioredis.Redis, None]:
    client = aioredis.from_url(settings.redis_url)
    try:
        yield client
    finally:
        await client.aclose()


DbSession = Annotated[AsyncSession, Depends(get_session)]
RedisClient = Annotated[aioredis.Redis, Depends(get_redis)]


@app.get("/health")
async def health(session: DbSession, redis_client: RedisClient) -> JSONResponse:
    pg_ok = False
    redis_ok = False
    try:
        pg_ok = (await session.scalar(text("SELECT 1"))) == 1
    except Exception:
        pg_ok = False

    try:
        redis_ok = bool(await redis_client.ping())
    except Exception:
        redis_ok = False

    ok = pg_ok and redis_ok
    payload = {
        "status": "ok" if ok else "degraded",
        "postgres": "up" if pg_ok else "down",
        "redis": "up" if redis_ok else "down",
    }
    return JSONResponse(content=payload, status_code=200 if ok else 503)


@app.get("/stats")
async def stats(session: DbSession, redis_client: RedisClient) -> dict[str, Any]:
    rows = (
        await session.execute(
            select(Article.language, Article.status, func.count(Article.id))
            .group_by(Article.language, Article.status)
            .order_by(Article.language)
        )
    ).all()

    by_language: dict[str, int] = {}
    by_status: dict[str, int] = {}
    total = 0
    for lang, status, count in rows:
        by_language[lang] = by_language.get(lang, 0) + count
        by_status[status] = by_status.get(status, 0) + count
        total += count

    pel_pending = 0
    try:
        pending_info = await redis_client.xpending(STREAM_RAW_ARTICLES, CONSUMER_GROUP)
        pel_pending = int(pending_info.get("pending", 0))
    except ResponseError:
        pel_pending = 0

    return {
        "articles": {
            "total": total,
            "by_language": by_language,
            "by_status": by_status,
        },
        "streams": {
            "raw_articles": await redis_client.xlen(STREAM_RAW_ARTICLES),
            "clean_articles": await redis_client.xlen(STREAM_CLEAN_ARTICLES),
            "dlq": await redis_client.xlen(STREAM_DLQ),
            "pel_pending": pel_pending,
        },
    }


@app.get("/articles/search")
async def search_articles(
    q: Annotated[str, Query(min_length=2, max_length=200)],
    session: DbSession,
    language: Annotated[str | None, Query(min_length=2, max_length=16)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
) -> dict[str, Any]:
    ts_query = func.plainto_tsquery("simple", q)
    rank = func.ts_rank(Article.search_vector, ts_query).label("rank")

    stmt = (
        select(Article, rank)
        .where(Article.search_vector.op("@@")(ts_query))
        .order_by(rank.desc(), Article.published_at.desc())
        .limit(limit)
    )
    if language:
        stmt = stmt.where(Article.language == language)

    results = (await session.execute(stmt)).all()
    items = [
        {
            "id": art.id,
            "title": art.title,
            "url": art.url,
            "source_id": art.source_id,
            "language": art.language,
            "status": art.status,
            "published_at": art.published_at.isoformat(),
            "rank": round(float(score), 4),
        }
        for art, score in results
    ]
    return {"query": q, "count": len(items), "items": items}
