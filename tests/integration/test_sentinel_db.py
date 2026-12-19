import hashlib
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.config import settings
from media_intel.intelligence.sentinel import SentinelDetector
from media_intel.storage.models import Article, Entity, EntityMention, SentinelAlert


async def test_sentinel_persists_alert_and_respects_cooldown() -> None:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    test_qid = "Q999999999"
    url_hashes: list[str] = []
    now = datetime.now(UTC)

    try:
        async with sf() as session:
            await session.execute(delete(Entity).where(Entity.wikidata_qid == test_qid))
            ent = Entity(
                canonical_name="Synthetic Crisis Corp",
                wikidata_qid=test_qid,
                aliases=["Synthetic Crisis Corp"],
                entity_type="organization",
                description="Test entity for Sentinel integration test",
            )
            session.add(ent)
            await session.flush()

            domains = ["reuters.test", "bbc.test", "apnews.test", "ft.test"]
            for idx, domain in enumerate(domains):
                url = f"https://{domain}/sentinel-crisis-test-{idx}"
                u_hash = hashlib.sha256(url.encode()).hexdigest()
                url_hashes.append(u_hash)
                art = Article(
                    url=url,
                    url_hash=u_hash,
                    source_id="test_sentinel",
                    source_domain=domain,
                    title=f"Synthetic Crisis Corp faces recall #{idx}",
                    body="Regulators launched an urgent recall investigation today.",
                    language="en",
                    published_at=now - timedelta(minutes=10 + idx),
                    fetched_at=now,
                    status="enriched",
                )
                session.add(art)
                await session.flush()
                session.add(
                    EntityMention(
                        article_id=art.id,
                        entity_id=ent.id,
                        surface_text="Synthetic Crisis Corp",
                        char_span=[0, 21],
                        sentiment_label="negative",
                        sentiment_score=-0.85,
                        relevance_8pt=7,
                    )
                )
            await session.commit()
            ent_id = ent.id

        detector = SentinelDetector(window_hours=1, baseline_days=7, z_threshold=2.5)
        async with sf() as session:
            alerts_first = await detector.scan(session, now=now)
            ours = [a for a in alerts_first if a.entity_id == ent_id]
            assert len(ours) == 1
            assert ours[0].alert_type == "combined_crisis"
            assert ours[0].unique_domains == 4
            assert ours[0].status == "open"

            # Immediate second scan must NOT create a duplicate due to cooldown
            alerts_second = await detector.scan(session, now=now)
            assert not any(a.entity_id == ent_id for a in alerts_second)

            total_open = list(
                (
                    await session.scalars(
                        select(SentinelAlert).where(SentinelAlert.entity_id == ent_id)
                    )
                ).all()
            )
            assert len(total_open) == 1
    finally:
        async with sf() as cleanup:
            if url_hashes:
                await cleanup.execute(delete(Article).where(Article.url_hash.in_(url_hashes)))
            await cleanup.execute(delete(Entity).where(Entity.wikidata_qid == test_qid))
            await cleanup.commit()
        await engine.dispose()
