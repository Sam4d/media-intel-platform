from pathlib import Path

import redis.asyncio as aioredis
from faststream.redis import RedisBroker
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.config import settings
from media_intel.ingestion.cleaner import ArticleCleaner
from media_intel.ingestion.dedup import RedisSimHashWindow, compute_url_hash
from media_intel.ingestion.feed_registry import load_feed_registry
from media_intel.ingestion.vault import RawVault
from media_intel.ingestion.worker import IngestionWorker
from media_intel.schemas import RawArticleEvent
from media_intel.storage.models import Article
from media_intel.storage.repositories import ArticleRepository


async def test_worker_end_to_end_dlq_and_xautoclaim(tmp_path: Path) -> None:
    raw_stream = "stream:test_worker_raw"
    clean_stream = "stream:test_worker_clean"
    dlq_stream = "stream:test_worker_dlq"
    simhash_key = "dedup:test_worker_simhash"
    group = "test_ingestion_group"

    redis_client = aioredis.from_url(settings.redis_url)
    for key in (raw_stream, clean_stream, dlq_stream, simhash_key):
        await redis_client.delete(key)

    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    repo = ArticleRepository(session_factory)
    vault = RawVault(tmp_path)
    cleaner = ArticleCleaner(vault=vault, registry=load_feed_registry("configs/feeds.yaml"))
    simhash_window = RedisSimHashWindow(redis_client, key=simhash_key)

    good_url = "https://example.test/worker-recovery-story"
    good_hash = compute_url_hash(good_url)
    good_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Test</title>
      <item>
        <title>Crash Recovery Story</title>
        <link>{good_url}</link>
        <pubDate>Sat, 19 Dec 2026 12:00:00 GMT</pubDate>
        <description>Valid RSS item used to verify XAUTOCLAIM recovery.</description>
      </item>
    </channel></rss>"""

    good_path, good_ts = vault.save("bbc_world", good_xml, ext="xml")
    bad_path, bad_ts = vault.save("bbc_world", "<<<POISON MALFORMED XML>>>", ext="xml")

    good_event = RawArticleEvent(
        source_id="bbc_world", raw_payload_path=good_path, source_type="rss", fetched_at=good_ts
    )
    bad_event = RawArticleEvent(
        source_id="bbc_world", raw_payload_path=bad_path, source_type="rss", fetched_at=bad_ts
    )

    try:
        async with RedisBroker(settings.redis_url) as broker:
            await broker.publish(good_event, stream=raw_stream)
            await broker.publish(bad_event, stream=raw_stream)

            # Simulate a crashed worker that read good_event into PEL without XACK
            await redis_client.xgroup_create(raw_stream, group, id="0", mkstream=True)
            stuck = await redis_client.xreadgroup(
                group, "crashed-worker", {raw_stream: ">"}, count=1
            )
            assert len(stuck[0][1]) == 1

            # New worker starts up, reclaims stuck PEL message via XAUTOCLAIM, and drains the rest
            worker = IngestionWorker(
                redis_client=redis_client,
                broker=broker,
                cleaner=cleaner,
                repository=repo,
                simhash_window=simhash_window,
                raw_stream=raw_stream,
                clean_stream=clean_stream,
                dlq_stream=dlq_stream,
                group=group,
                consumer="healthy-worker",
                max_parse_retries=3,
                reclaim_idle_ms=0,
            )
            stats = await worker.run(drain=True)

        assert stats.reclaimed_pel == 1
        assert stats.articles_inserted == 1
        assert stats.dlq_quarantined == 1
        assert await redis_client.xlen(clean_stream) == 1
        assert await redis_client.xlen(dlq_stream) == 1

        dlq_entries = await redis_client.xrange(dlq_stream)
        dlq_fields = {k.decode(): v.decode() for k, v in dlq_entries[0][1].items()}
        assert dlq_fields["attempts"] == "3"
        assert dlq_fields["raw_payload_path"] == bad_path
        assert "PayloadParseError" in dlq_fields["error_type"]

        stored = await repo.get_by_url_hash(good_hash)
        assert stored is not None and stored.status == "pending_enrichment"
    finally:
        for key in (raw_stream, clean_stream, dlq_stream, simhash_key):
            await redis_client.delete(key)
        await redis_client.aclose()
        async with session_factory() as session:
            await session.execute(delete(Article).where(Article.url_hash == good_hash))
            await session.commit()
        await engine.dispose()
