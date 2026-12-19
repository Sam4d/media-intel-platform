import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
import redis.asyncio as aioredis
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.config import settings
from media_intel.enrichment.onnx_loader import get_onnx_models
from media_intel.enrichment.worker import EnrichmentWorker
from media_intel.storage.models import Article, Entity, EntityMention

MODELS_MANIFEST = Path("models/manifest.json")


@pytest.mark.skipif(not MODELS_MANIFEST.exists(), reason="Local ONNX models not exported")
async def test_enrichment_worker_end_to_end_rival_headline_and_provenance() -> None:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    redis_client = aioredis.from_url(settings.redis_url)

    test_stream = "stream:test_clean_enrichment"
    test_dlq = "stream:test_dlq_enrichment"
    test_url = "https://example.test/p2-s4-rival-gate-airbus-boeing"
    url_hash = hashlib.sha256(test_url.encode()).hexdigest()

    try:
        await redis_client.delete(test_stream, test_dlq)
        async with session_factory() as session:
            await session.execute(delete(Article).where(Article.url_hash == url_hash))
            art = Article(
                url=test_url,
                url_hash=url_hash,
                source_id="test_wire",
                source_domain="example.test",
                title="Airbus surges on record A350 deliveries as Boeing stumbles over FAA delays",
                body=(
                    "Airbus reported booming quarterly profits and record commercial jet "
                    "deliveries in Europe, while Boeing faced mounting production setbacks "
                    "and regulatory safety delays in Seattle."
                ),
                language="en",
                published_at=datetime.now(UTC),
                fetched_at=datetime.now(UTC),
                status="pending_enrichment",
            )
            session.add(art)
            await session.commit()

        await redis_client.xadd(
            test_stream,
            {"__data__": json.dumps({"url_hash": url_hash, "schema_version": "1.0"})},
        )

        bundle = get_onnx_models()
        worker = EnrichmentWorker(
            redis_client=redis_client,
            session_factory=session_factory,
            bundle=bundle,
            clean_stream=test_stream,
            dlq_stream=test_dlq,
            group="test_ai_group",
            consumer="test_ai_consumer",
        )

        t0 = time.perf_counter()
        stats = await worker.run(drain=True)
        elapsed_sec = time.perf_counter() - t0

        assert stats.articles_enriched == 1
        assert stats.failed_dlq == 0
        assert elapsed_sec < 9.0, f"Full pipeline exceeded 9s SLA: {elapsed_sec:.2f}s"

        async with session_factory() as session:
            db_art = await session.scalar(select(Article).where(Article.url_hash == url_hash))
            assert db_art is not None
            assert db_art.status == "enriched"
            assert db_art.embedding is not None
            assert len(db_art.embedding) == 384
            assert db_art.iptc_topics is not None and len(db_art.iptc_topics) == 3
            assert db_art.provenance is not None
            assert db_art.provenance["model_manifest_id"] == bundle.manifest_id
            assert "config_hash" in db_art.provenance
            assert db_art.enriched_at is not None

            rows = (
                await session.execute(
                    select(
                        Entity.canonical_name,
                        EntityMention.sentiment_label,
                        EntityMention.sentiment_score,
                        EntityMention.relevance_8pt,
                        EntityMention.pull_through_match,
                    )
                    .join(Entity, Entity.id == EntityMention.entity_id)
                    .where(EntityMention.article_id == db_art.id)
                )
            ).all()

            by_brand: dict[str, list[tuple[str | None, float | None]]] = {}
            for name, lbl, score, rel_8pt, _pt_match in rows:
                assert rel_8pt is not None and 1 <= rel_8pt <= 8
                by_brand.setdefault(name, []).append((lbl, score))
            assert any(r[4] is not None for r in rows), "Expected PR pull-through match"
            assert "Airbus" in by_brand and "Boeing" in by_brand, f"Got mentions: {by_brand}"
            assert any(lbl == "positive" for lbl, _ in by_brand["Airbus"]), by_brand["Airbus"]
            assert any(lbl == "negative" for lbl, _ in by_brand["Boeing"]), by_brand["Boeing"]
            airbus_avg = sum(s or 0.0 for _, s in by_brand["Airbus"]) / len(by_brand["Airbus"])
            boeing_avg = sum(s or 0.0 for _, s in by_brand["Boeing"]) / len(by_brand["Boeing"])
            assert airbus_avg > 0.15 and boeing_avg < -0.15

    finally:
        async with session_factory() as cleanup_session:
            await cleanup_session.execute(delete(Article).where(Article.url_hash == url_hash))
            await cleanup_session.commit()
        await redis_client.delete(test_stream, test_dlq)
        await redis_client.aclose()
        await engine.dispose()
