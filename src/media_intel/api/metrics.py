from collections.abc import AsyncGenerator
from typing import Annotated

import redis.asyncio as aioredis
from fastapi import APIRouter, Depends
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from redis.exceptions import ResponseError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from media_intel.config import settings
from media_intel.ingestion.worker import CONSUMER_GROUP
from media_intel.ops.replay import replay_dlq, reset_failed_enrichments
from media_intel.storage.db import get_session
from media_intel.storage.models import Article, EntityMention, SentinelAlert
from media_intel.streams import STREAM_CLEAN_ARTICLES, STREAM_DLQ, STREAM_RAW_ARTICLES

router = APIRouter(tags=["ops"])

DbSession = Annotated[AsyncSession, Depends(get_session)]


async def _get_redis() -> AsyncGenerator[aioredis.Redis, None]:
    client = aioredis.from_url(settings.redis_url)
    try:
        yield client
    finally:
        await client.aclose()


RedisDep = Annotated[aioredis.Redis, Depends(_get_redis)]


class DlqReplayRequest(BaseModel):
    source_stream: str = STREAM_DLQ
    target_stream: str = STREAM_CLEAN_ARTICLES
    limit: int = Field(default=50, ge=1, le=500)
    dry_run: bool = False
    delete_replayed: bool = False


class RetryFailedRequest(BaseModel):
    limit: int = Field(default=100, ge=1, le=1000)
    dry_run: bool = False


@router.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics(
    session: DbSession,
    redis_client: RedisDep,
) -> PlainTextResponse:
    status_rows = (
        await session.execute(
            select(Article.status, func.count(Article.id)).group_by(Article.status)
        )
    ).all()
    mention_total = int((await session.scalar(select(func.count(EntityMention.id)))) or 0)
    open_alerts = int(
        (
            await session.scalar(
                select(func.count(SentinelAlert.id)).where(SentinelAlert.status == "open")
            )
        )
        or 0
    )

    raw_len = int(await redis_client.xlen(STREAM_RAW_ARTICLES))
    clean_len = int(await redis_client.xlen(STREAM_CLEAN_ARTICLES))
    dlq_len = int(await redis_client.xlen(STREAM_DLQ))

    pel_pending = 0
    try:
        pending_info = await redis_client.xpending(STREAM_RAW_ARTICLES, CONSUMER_GROUP)
        pel_pending = int(pending_info.get("pending", 0))
    except ResponseError:
        pel_pending = 0

    lines = [
        "# HELP media_intel_articles_total Articles in PostgreSQL grouped by status.",
        "# TYPE media_intel_articles_total gauge",
    ]
    for status_name, count in status_rows:
        lines.append(
            f'media_intel_articles_total{{status="{status_name}"}} {int(count)}'
        )

    lines.extend(
        [
            "# HELP media_intel_entity_mentions_total Total persisted entity mentions.",
            "# TYPE media_intel_entity_mentions_total gauge",
            f"media_intel_entity_mentions_total {mention_total}",
            "# HELP media_intel_sentinel_open_alerts Currently open Sentinel crisis alerts.",
            "# TYPE media_intel_sentinel_open_alerts gauge",
            f"media_intel_sentinel_open_alerts {open_alerts}",
            "# HELP media_intel_redis_stream_length Redis Stream entry count.",
            "# TYPE media_intel_redis_stream_length gauge",
            f'media_intel_redis_stream_length{{stream="{STREAM_RAW_ARTICLES}"}} {raw_len}',
            f'media_intel_redis_stream_length{{stream="{STREAM_CLEAN_ARTICLES}"}} {clean_len}',
            f'media_intel_redis_stream_length{{stream="{STREAM_DLQ}"}} {dlq_len}',
            "# HELP media_intel_redis_pel_pending Unacknowledged entries in ingestion PEL.",
            "# TYPE media_intel_redis_pel_pending gauge",
            f"media_intel_redis_pel_pending {pel_pending}",
        ]
    )
    return PlainTextResponse(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.post("/ops/dlq/replay")
async def api_replay_dlq(
    payload: DlqReplayRequest,
    redis_client: RedisDep,
) -> dict[str, object]:
    res = await replay_dlq(
        redis_client=redis_client,
        source_stream=payload.source_stream,
        target_stream=payload.target_stream,
        limit=payload.limit,
        dry_run=payload.dry_run,
        delete_replayed=payload.delete_replayed,
    )
    return {
        "source_stream": res.source_stream,
        "target_stream": res.target_stream,
        "inspected": res.inspected,
        "replayed": res.replayed,
        "dry_run": res.dry_run,
        "entry_ids": res.entry_ids,
    }


@router.post("/ops/enrichment/retry-failed")
async def api_retry_failed(
    payload: RetryFailedRequest,
    session: DbSession,
) -> dict[str, object]:
    return await reset_failed_enrichments(
        session=session,
        limit=payload.limit,
        dry_run=payload.dry_run,
    )
