from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from media_intel.schemas import CleanArticleEvent
from media_intel.storage.models import Article


class ArticleRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self.session_factory = session_factory

    async def upsert_article(self, event: CleanArticleEvent) -> bool:
        """Insert a cleaned article idempotently. Returns True if newly inserted."""
        stmt = (
            insert(Article)
            .values(
                url=event.url,
                url_hash=event.url_hash,
                simhash=event.simhash,
                source_id=event.source_id,
                source_domain=event.source_domain,
                title=event.title,
                body=event.body,
                language=event.language,
                published_at=event.published_at,
                fetched_at=event.fetched_at,
                raw_payload_path=event.raw_payload_path,
                status="pending_enrichment",
            )
            .on_conflict_do_nothing(index_elements=[Article.url_hash])
            .returning(Article.id)
        )
        async with self.session_factory() as session:
            result = await session.execute(stmt)
            inserted_id = result.scalar_one_or_none()
            await session.commit()
            return inserted_id is not None

    async def get_by_url_hash(self, url_hash: str) -> Article | None:
        async with self.session_factory() as session:
            result = await session.execute(select(Article).where(Article.url_hash == url_hash))
            return result.scalar_one_or_none()
