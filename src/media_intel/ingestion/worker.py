import argparse
import asyncio
import json
import os
import socket
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import redis.asyncio as aioredis
import structlog
from faststream.redis import RedisBroker
from pydantic import ValidationError
from redis.exceptions import ResponseError
from sqlalchemy.exc import SQLAlchemyError

from media_intel.config import settings
from media_intel.ingestion.cleaner import ArticleCleaner, PayloadParseError
from media_intel.ingestion.dedup import RedisSimHashWindow
from media_intel.ingestion.feed_registry import load_feed_registry
from media_intel.ingestion.vault import RawVault
from media_intel.schemas import RawArticleEvent
from media_intel.storage.db import async_session_factory
from media_intel.storage.repositories import ArticleRepository
from media_intel.streams import (
    STREAM_CLEAN_ARTICLES,
    STREAM_DLQ,
    STREAM_RAW_ARTICLES,
)

logger = structlog.get_logger(__name__)

CONSUMER_GROUP = "ingestion_workers"
DATA_ERRORS = (
    PayloadParseError,
    ValidationError,
    FileNotFoundError,
    ValueError,
    json.JSONDecodeError,
)


@dataclass(slots=True)
class WorkerStats:
    messages_processed: int = 0
    articles_inserted: int = 0
    exact_duplicates: int = 0
    simhash_duplicates: int = 0
    dlq_quarantined: int = 0
    reclaimed_pel: int = 0


def decode_raw_event(fields: dict[Any, Any]) -> RawArticleEvent:
    """Decode a RawArticleEvent from either FastStream binary envelope or plain JSON."""
    raw_val = fields.get(b"__data__") or fields.get("__data__")
    if raw_val is None:
        raw_val = fields.get(b"data") or fields.get("data")
    if raw_val is None:
        normalized = {
            (k.decode() if isinstance(k, bytes) else str(k)): (
                v.decode() if isinstance(v, bytes) else v
            )
            for k, v in fields.items()
        }
        return RawArticleEvent.model_validate(normalized)

    raw_bytes = raw_val if isinstance(raw_val, bytes) else str(raw_val).encode("utf-8")
    if raw_bytes.startswith(b"\x89BIN"):
        try:
            from faststream.redis.parser import BinaryMessageFormatV1

            payload, _ = BinaryMessageFormatV1.parse(raw_bytes)
            raw_bytes = payload if isinstance(payload, bytes) else str(payload).encode("utf-8")
        except Exception:
            idx = raw_bytes.find(b"{")
            if idx == -1:
                raise ValueError("Unable to locate JSON payload in FastStream message") from None
            raw_bytes = raw_bytes[idx:]

    return RawArticleEvent.model_validate_json(raw_bytes.decode("utf-8"))


class IngestionWorker:
    def __init__(
        self,
        redis_client: aioredis.Redis,
        broker: RedisBroker,
        cleaner: ArticleCleaner,
        repository: ArticleRepository,
        simhash_window: RedisSimHashWindow,
        raw_stream: str = STREAM_RAW_ARTICLES,
        clean_stream: str = STREAM_CLEAN_ARTICLES,
        dlq_stream: str = STREAM_DLQ,
        group: str = CONSUMER_GROUP,
        consumer: str | None = None,
        max_parse_retries: int = 3,
        reclaim_idle_ms: int = 30_000,
    ) -> None:
        self.redis = redis_client
        self.broker = broker
        self.cleaner = cleaner
        self.repo = repository
        self.simhash_window = simhash_window
        self.raw_stream = raw_stream
        self.clean_stream = clean_stream
        self.dlq_stream = dlq_stream
        self.group = group
        self.consumer = consumer or f"worker-{socket.gethostname()}-{os.getpid()}"
        self.max_parse_retries = max_parse_retries
        self.reclaim_idle_ms = reclaim_idle_ms
        self.stats = WorkerStats()

    async def ensure_group(self) -> None:
        try:
            await self.redis.xgroup_create(self.raw_stream, self.group, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def _send_to_dlq(
        self,
        message_id: str,
        raw_event: RawArticleEvent | None,
        exc: Exception,
        attempts: int,
    ) -> None:
        dlq_record = {
            "source_stream": self.raw_stream,
            "message_id": message_id,
            "source_id": raw_event.source_id if raw_event else "unknown",
            "raw_payload_path": raw_event.raw_payload_path if raw_event else "unknown",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "attempts": str(attempts),
            "quarantined_at": datetime.now(UTC).isoformat(),
        }
        await self.redis.xadd(self.dlq_stream, dlq_record)
        self.stats.dlq_quarantined += 1
        logger.warning(
            "message_quarantined_to_dlq",
            message_id=message_id,
            source_id=dlq_record["source_id"],
            raw_payload_path=dlq_record["raw_payload_path"],
            error=str(exc),
            attempts=attempts,
        )

    async def process_message(self, msg_id: str | bytes, fields: dict[Any, Any]) -> None:
        message_id = msg_id.decode() if isinstance(msg_id, bytes) else str(msg_id)
        raw_event: RawArticleEvent | None = None
        last_data_exc: Exception | None = None
        cleaned_articles = None

        for attempt in range(1, self.max_parse_retries + 1):
            try:
                raw_event = decode_raw_event(fields)
                cleaned_articles = self.cleaner.clean_event(raw_event)
                last_data_exc = None
                break
            except DATA_ERRORS as exc:
                last_data_exc = exc
                logger.warning(
                    "parse_attempt_failed",
                    message_id=message_id,
                    attempt=attempt,
                    max_retries=self.max_parse_retries,
                    error=str(exc),
                )

        if last_data_exc is not None or cleaned_articles is None:
            assert last_data_exc is not None
            await self._send_to_dlq(
                message_id=message_id,
                raw_event=raw_event,
                exc=last_data_exc,
                attempts=self.max_parse_retries,
            )
            await self.redis.xack(self.raw_stream, self.group, message_id)
            return

        # Persist with infinite backoff on DB outages (no XACK until DB recovers)
        backoff = 1.0
        while True:
            try:
                for article in cleaned_articles:
                    if await self.simhash_window.check_and_add(article.simhash):
                        self.stats.simhash_duplicates += 1
                        continue
                    inserted = await self.repo.upsert_article(article)
                    if inserted:
                        await self.broker.publish(article, stream=self.clean_stream)
                        self.stats.articles_inserted += 1
                    else:
                        self.stats.exact_duplicates += 1
                break
            except (SQLAlchemyError, OSError, ConnectionError, TimeoutError) as exc:
                logger.warning(
                    "db_unavailable_backing_off",
                    message_id=message_id,
                    backoff_sec=backoff,
                    error=f"{type(exc).__name__}: {exc}",
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)

        await self.redis.xack(self.raw_stream, self.group, message_id)
        self.stats.messages_processed += 1

    async def reclaim_pending(self) -> int:
        """Reclaim stuck PEL entries on startup using XAUTOCLAIM."""
        reclaimed_total = 0
        cursor: str | bytes = "0-0"
        while True:
            result = await self.redis.xautoclaim(
                self.raw_stream,
                self.group,
                self.consumer,
                min_idle_time=self.reclaim_idle_ms,
                start_id=cursor,
                count=50,
            )
            next_cursor, entries = result[0], result[1]
            if not entries:
                break
            for msg_id, fields in entries:
                await self.process_message(msg_id, fields)
                reclaimed_total += 1
                self.stats.reclaimed_pel += 1
            cursor_str = (
                next_cursor.decode() if isinstance(next_cursor, bytes) else str(next_cursor)
            )
            if cursor_str == "0-0":
                break
            cursor = cursor_str
        return reclaimed_total

    async def run(self, drain: bool = False, block_ms: int = 2000) -> WorkerStats:
        await self.ensure_group()
        reclaimed = await self.reclaim_pending()
        if reclaimed:
            logger.info("pel_reclaimed_on_startup", count=reclaimed)

        last_reclaim = time.monotonic()
        while True:
            batches = await self.redis.xreadgroup(
                groupname=self.group,
                consumername=self.consumer,
                streams={self.raw_stream: ">"},
                count=10,
                block=100 if drain else block_ms,
            )
            if not batches:
                if drain:
                    break
                if time.monotonic() - last_reclaim >= 10.0:
                    swept = await self.reclaim_pending()
                    if swept:
                        logger.info("pel_reclaimed_periodic", count=swept)
                    last_reclaim = time.monotonic()
                continue
            for _, messages in batches:
                for msg_id, fields in messages:
                    await self.process_message(msg_id, fields)

        return self.stats


async def run_worker(drain: bool = False) -> None:
    registry = load_feed_registry("configs/feeds.yaml")
    vault = RawVault(settings.raw_vault_dir)
    cleaner = ArticleCleaner(vault=vault, registry=registry)
    repo = ArticleRepository(async_session_factory)
    redis_client = aioredis.from_url(settings.redis_url)
    simhash_window = RedisSimHashWindow(redis_client)

    start = time.perf_counter()
    try:
        async with RedisBroker(settings.redis_url) as broker:
            worker = IngestionWorker(
                redis_client=redis_client,
                broker=broker,
                cleaner=cleaner,
                repository=repo,
                simhash_window=simhash_window,
            )
            stats = await worker.run(drain=drain)
            elapsed = time.perf_counter() - start
            total_art = stats.articles_inserted + stats.exact_duplicates + stats.simhash_duplicates
            ms_per_art = round((elapsed * 1000) / total_art, 2) if total_art else 0.0
            logger.info(
                "worker_finished",
                messages_processed=stats.messages_processed,
                articles_inserted=stats.articles_inserted,
                exact_duplicates=stats.exact_duplicates,
                simhash_duplicates=stats.simhash_duplicates,
                dlq_quarantined=stats.dlq_quarantined,
                reclaimed_pel=stats.reclaimed_pel,
                elapsed_sec=round(elapsed, 2),
                ms_per_article=ms_per_art,
            )
    finally:
        await redis_client.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Media Ingestion Worker")
    parser.add_argument(
        "--drain",
        action="store_true",
        help="Drain all pending and queued messages then exit",
    )
    args = parser.parse_args()
    asyncio.run(run_worker(drain=args.drain))


if __name__ == "__main__":
    main()
