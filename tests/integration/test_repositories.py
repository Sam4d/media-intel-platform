from datetime import UTC, datetime

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.config import settings
from media_intel.ingestion.dedup import compute_url_hash
from media_intel.schemas import CleanArticleEvent
from media_intel.storage.models import Article
from media_intel.storage.repositories import ArticleRepository


async def test_idempotent_postgres_upsert_and_utf8() -> None:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    repo = ArticleRepository(session_factory)

    url = "https://example.fr/test-idempotent-upsert"
    url_hash = compute_url_hash(url)
    event = CleanArticleEvent(
        url=url,
        url_hash=url_hash,
        simhash=987654321,
        source_id="lemonde_une",
        source_domain="example.fr",
        title="Énergie : accord à Paris",
        body="Les ministres français ont validé le plan énergétique.",
        language="fr",
        published_at=datetime(2026, 12, 19, 12, 0, tzinfo=UTC),
        fetched_at=datetime(2026, 12, 19, 12, 5, tzinfo=UTC),
        raw_payload_path="data/raw_vault/2026/12/19/lemonde_une/sample.xml",
    )

    try:
        first_insert = await repo.upsert_article(event)
        second_insert = await repo.upsert_article(event)

        assert first_insert is True
        assert second_insert is False

        stored = await repo.get_by_url_hash(url_hash)
        assert stored is not None
        assert stored.status == "pending_enrichment"
        assert stored.title == "Énergie : accord à Paris"
        assert stored.search_vector is not None
    finally:
        async with session_factory() as session:
            await session.execute(delete(Article).where(Article.url_hash == url_hash))
            await session.commit()
        await engine.dispose()
