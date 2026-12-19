from datetime import UTC, datetime

import redis.asyncio as aioredis
from faststream.redis import RedisBroker

from media_intel.config import settings
from media_intel.ingestion.collector import publish_results
from media_intel.ingestion.rss_poller import PollResult
from media_intel.schemas import RawArticleEvent


async def test_publish_raw_article_event_to_redis_stream() -> None:
    test_stream = "stream:test_raw_articles"
    redis_client = aioredis.from_url(settings.redis_url)
    await redis_client.delete(test_stream)

    event = RawArticleEvent(
        source_id="bbc_world",
        raw_payload_path="data/raw_vault/2026/12/19/bbc_world/test.xml",
        source_type="rss",
        fetched_at=datetime(2026, 12, 19, 12, 0, tzinfo=UTC),
    )
    results = [
        PollResult(source_id="bbc_world", status="fetched", event=event, http_status=200),
        PollResult(source_id="lemonde_une", status="not_modified", http_status=304),
    ]

    try:
        async with RedisBroker(settings.redis_url) as broker:
            summary = await publish_results(results, broker, elapsed_sec=0.5, stream=test_stream)

        assert summary.fetched == 1
        assert summary.not_modified == 1
        assert summary.published == 1
        assert await redis_client.xlen(test_stream) == 1
    finally:
        await redis_client.delete(test_stream)
        await redis_client.aclose()
