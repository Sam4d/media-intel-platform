from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.config import settings


async def test_enrichment_tables_and_hnsw_index_exist() -> None:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    try:
        async with session_factory() as session:
            tables = set(
                (
                    await session.scalars(
                        text(
                            "SELECT tablename FROM pg_tables "
                            "WHERE schemaname = 'public'"
                        )
                    )
                ).all()
            )
            assert {"articles", "entities", "entity_mentions", "sentinel_alerts"} <= tables

            hnsw_def = await session.scalar(
                text(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE tablename = 'articles' AND indexname = 'ix_articles_embedding_hnsw'"
                )
            )
            assert hnsw_def is not None
            assert "USING hnsw" in hnsw_def
            assert "vector_cosine_ops" in hnsw_def
    finally:
        await engine.dispose()
