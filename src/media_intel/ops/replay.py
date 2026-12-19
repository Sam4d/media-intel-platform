import argparse
import asyncio
from dataclasses import dataclass
from typing import Any

import redis.asyncio as aioredis
import structlog
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.config import settings
from media_intel.storage.models import Article
from media_intel.streams import STREAM_CLEAN_ARTICLES, STREAM_DLQ

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class ReplayResult:
    source_stream: str
    target_stream: str
    inspected: int
    replayed: int
    dry_run: bool
    entry_ids: list[str]


async def inspect_dlq(
    redis_client: aioredis.Redis,
    stream: str = STREAM_DLQ,
    count: int = 25,
) -> list[dict[str, Any]]:
    entries = await redis_client.xrange(stream, min="-", max="+", count=count)
    items: list[dict[str, Any]] = []
    for entry_id, fields in entries:
        decoded_id = entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)
        decoded_fields = {
            (k.decode() if isinstance(k, bytes) else str(k)): (
                v.decode() if isinstance(v, bytes) else str(v)
            )
            for k, v in fields.items()
        }
        items.append({"id": decoded_id, "fields": decoded_fields})
    return items


async def replay_dlq(
    redis_client: aioredis.Redis,
    source_stream: str = STREAM_DLQ,
    target_stream: str = STREAM_CLEAN_ARTICLES,
    limit: int = 50,
    dry_run: bool = False,
    delete_replayed: bool = False,
) -> ReplayResult:
    entries = await redis_client.xrange(source_stream, min="-", max="+", count=limit)
    replayed_ids: list[str] = []

    for entry_id, fields in entries:
        decoded_id = entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)
        payload = {
            (k.decode() if isinstance(k, bytes) else str(k)): (
                v.decode() if isinstance(v, bytes) else str(v)
            )
            for k, v in fields.items()
        }
        if not payload:
            continue
        if not dry_run:
            await redis_client.xadd(target_stream, payload)
            if delete_replayed:
                await redis_client.xdel(source_stream, entry_id)
        replayed_ids.append(decoded_id)

    logger.info(
        "dlq_replay_complete",
        source=source_stream,
        target=target_stream,
        inspected=len(entries),
        replayed=len(replayed_ids),
        dry_run=dry_run,
    )
    return ReplayResult(
        source_stream=source_stream,
        target_stream=target_stream,
        inspected=len(entries),
        replayed=len(replayed_ids),
        dry_run=dry_run,
        entry_ids=replayed_ids,
    )


async def reset_failed_enrichments(
    session: AsyncSession,
    limit: int = 100,
    dry_run: bool = False,
) -> dict[str, Any]:
    stmt = (
        select(Article.id)
        .where(Article.status == "enrichment_failed")
        .order_by(Article.id.asc())
        .limit(limit)
    )
    ids = [int(row) for row in (await session.scalars(stmt)).all()]
    if not ids or dry_run:
        return {"matched": len(ids), "reset": 0, "dry_run": dry_run, "article_ids": ids}

    await session.execute(
        update(Article)
        .where(Article.id.in_(ids))
        .values(status="pending_enrichment")
    )
    await session.commit()
    return {"matched": len(ids), "reset": len(ids), "dry_run": False, "article_ids": ids}


async def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="DLQ & Enrichment Replay Tooling")
    sub = parser.add_subparsers(dest="command", required=True)

    dlq_p = sub.add_parser("replay-dlq", help="Replay DLQ messages into target Redis stream")
    dlq_p.add_argument("--source", default=STREAM_DLQ)
    dlq_p.add_argument("--target", default=STREAM_CLEAN_ARTICLES)
    dlq_p.add_argument("--limit", type=int, default=50)
    dlq_p.add_argument("--delete", action="store_true")
    dlq_p.add_argument("--dry-run", action="store_true")

    retry_p = sub.add_parser("retry-failed", help="Reset enrichment_failed rows to pending")
    retry_p.add_argument("--limit", type=int, default=100)
    retry_p.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if args.command == "replay-dlq":
        client = aioredis.from_url(settings.redis_url)
        try:
            res = await replay_dlq(
                client,
                source_stream=args.source,
                target_stream=args.target,
                limit=args.limit,
                dry_run=args.dry_run,
                delete_replayed=args.delete,
            )
            print(res)
        finally:
            await client.aclose()
    elif args.command == "retry-failed":
        engine = create_async_engine(settings.database_url, poolclass=NullPool)
        sf = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        try:
            async with sf() as session:
                res = await reset_failed_enrichments(
                    session, limit=args.limit, dry_run=args.dry_run
                )
            print(res)
        finally:
            await engine.dispose()


if __name__ == "__main__":
    asyncio.run(_cli_main())
