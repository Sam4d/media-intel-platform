import argparse
import asyncio
import hashlib
import json
import os
import time
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import redis.asyncio as aioredis
import structlog
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.config import settings
from media_intel.enrichment.absa import DebertaAbsaScorer
from media_intel.enrichment.iptc import DEFAULT_TAXONOMY_PATH, IptcClassifier
from media_intel.enrichment.linker import DEFAULT_BRANDS_PATH, WikidataEntityLinker
from media_intel.enrichment.ner import GlinerExtractor
from media_intel.enrichment.onnx_loader import OnnxModelBundle, get_onnx_models
from media_intel.intelligence.pullthrough import PullThroughMatcher
from media_intel.intelligence.relevance import DEFAULT_WEIGHTS_PATH, RelevanceScorer
from media_intel.storage.models import Article, EntityMention
from media_intel.streams import STREAM_CLEAN_ARTICLES, STREAM_DLQ

logger = structlog.get_logger(__name__)

APP_VERSION = "0.4.0-nlp"
ENRICHMENT_SCHEMA_VERSION = "1.0"
ENRICHMENT_GROUP = "ai_enrichment_workers"


@dataclass
class EnrichmentStats:
    articles_enriched: int = 0
    mentions_saved: int = 0
    failed_dlq: int = 0
    skipped_missing: int = 0
    reclaimed_pel: int = 0


def compute_config_hash(
    brands_path: Path = DEFAULT_BRANDS_PATH,
    taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
) -> str:
    h = hashlib.sha256()
    for p in (brands_path, taxonomy_path, weights_path):
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def decode_clean_event(fields: dict[bytes, bytes]) -> dict[str, Any]:
    raw_blob = fields.get(b"__data__") or fields.get(b"data")
    if raw_blob is not None:
        text = raw_blob.decode("utf-8", errors="ignore")
        start = text.find("{")
        if start == -1:
            raise ValueError("No JSON object found in FastStream envelope")
        return json.loads(text[start:])
    return {k.decode("utf-8"): v.decode("utf-8") for k, v in fields.items()}


class EnrichmentWorker:
    """AI Sense Worker: BGE-small + IPTC -> GLiNER NER -> Wikidata Linker -> Windowed ABSA."""

    def __init__(
        self,
        redis_client: aioredis.Redis,
        session_factory: async_sessionmaker[AsyncSession],
        bundle: OnnxModelBundle,
        clean_stream: str = STREAM_CLEAN_ARTICLES,
        dlq_stream: str = STREAM_DLQ,
        group: str = ENRICHMENT_GROUP,
        consumer: str | None = None,
        reclaim_idle_ms: int = 30_000,
    ) -> None:
        self.redis = redis_client
        self.session_factory = session_factory
        self.bundle = bundle
        self.clean_stream = clean_stream
        self.dlq_stream = dlq_stream
        self.group = group
        self.consumer = consumer or f"ai-worker-{os.getpid()}"
        self.reclaim_idle_ms = reclaim_idle_ms

        self.iptc = IptcClassifier.from_bundle(bundle)
        self.ner = GlinerExtractor.from_bundle(bundle)
        self.linker = WikidataEntityLinker.from_bundle(bundle)
        self.absa = DebertaAbsaScorer.from_bundle(bundle)
        self.relevance = RelevanceScorer.from_yaml()
        self.pullthrough = PullThroughMatcher(self.iptc.embedder, self.linker.specs)
        self.config_hash = compute_config_hash()

    async def setup(self) -> None:
        async with self.session_factory() as session:
            await self.linker.sync_to_db(session)
        try:
            await self.redis.xgroup_create(
                name=self.clean_stream,
                groupname=self.group,
                id="0",
                mkstream=True,
            )
        except aioredis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def _build_provenance(self, elapsed_ms: float) -> dict[str, Any]:
        return {
            "app_version": APP_VERSION,
            "model_manifest_id": self.bundle.manifest_id,
            "config_hash": self.config_hash,
            "schema_version": ENRICHMENT_SCHEMA_VERSION,
            "enriched_ms": round(elapsed_ms, 1),
        }

    def enrich_text(self, title: str, body: str) -> dict[str, Any]:
        """Run the complete CPU ONNX INT8 NLP cascade on a single article."""
        t0 = time.perf_counter()
        embedding, iptc_topics = self.iptc.classify_article(title, body, top_k=3)

        full_text = f"{title.strip()}\n\n{body.strip()}".strip()
        raw_mentions = self.ner.extract(full_text)
        linked = self.linker.link_mentions(full_text, raw_mentions)

        scored_mentions: list[dict[str, Any]] = []
        for mention in linked:
            absa = self.absa.score_mention(
                full_text,
                mention.surface_text,
                mention.char_span,
            )
            scored_mentions.append(
                {
                    "entity_id": mention.entity_id,
                    "wikidata_qid": mention.wikidata_qid,
                    "canonical_name": mention.canonical_name,
                    "surface_text": mention.surface_text,
                    "char_span": [mention.char_span[0], mention.char_span[1]],
                    "sentiment_label": absa.sentiment_label,
                    "sentiment_score": absa.sentiment_score,
                    "context_similarity": mention.context_similarity,
                }
            )

        if scored_mentions:
            rel_by_qid = self.relevance.score_article_entities(title, body, scored_mentions)
            qids = {m["wikidata_qid"] for m in scored_mentions}
            pt_by_qid = self.pullthrough.match_article(title, body, qids)
            for m in scored_mentions:
                qid = m["wikidata_qid"]
                m["relevance_8pt"] = rel_by_qid.get(qid, 1)
                m["pull_through_match"] = pt_by_qid.get(qid)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "embedding": embedding,
            "iptc_topics": iptc_topics,
            "mentions": scored_mentions,
            "provenance": self._build_provenance(elapsed_ms),
            "elapsed_ms": elapsed_ms,
        }

    async def enrich_article_row(self, article: Article) -> int:
        result = await asyncio.to_thread(self.enrich_text, article.title, article.body)

        async with self.session_factory() as session:
            db_article = await session.get(Article, article.id)
            if db_article is None:
                return 0

            db_article.embedding = result["embedding"]
            db_article.iptc_topics = result["iptc_topics"]
            db_article.provenance = result["provenance"]
            db_article.enriched_at = datetime.now(UTC)
            db_article.status = "enriched"

            # Replace prior mentions so --re-enrich replays are strictly idempotent
            await session.execute(
                delete(EntityMention).where(EntityMention.article_id == db_article.id)
            )
            saved = 0
            for m in result["mentions"]:
                if m["entity_id"] is None:
                    continue
                session.add(
                    EntityMention(
                        article_id=db_article.id,
                        entity_id=m["entity_id"],
                        surface_text=m["surface_text"],
                        char_span=m["char_span"],
                        sentiment_label=m["sentiment_label"],
                        sentiment_score=m["sentiment_score"],
                        relevance_8pt=m.get("relevance_8pt"),
                        pull_through_match=m.get("pull_through_match"),
                    )
                )
                saved += 1

            await session.commit()

        logger.info(
            "article_enriched",
            article_id=article.id,
            mentions=saved,
            top_topic=result["iptc_topics"][0]["label"] if result["iptc_topics"] else None,
            elapsed_ms=round(result["elapsed_ms"], 1),
        )
        return saved

    async def _mark_failed_and_dlq(
        self,
        article_id: int | None,
        msg_id: str,
        payload: dict[str, Any],
        exc: Exception,
    ) -> None:
        if article_id is not None:
            async with self.session_factory() as session:
                db_art = await session.get(Article, article_id)
                if db_art is not None:
                    db_art.status = "enrichment_failed"
                    await session.commit()

        await self.redis.xadd(
            self.dlq_stream,
            {
                "stage": "enrichment",
                "message_id": msg_id,
                "article_id": str(article_id or ""),
                "url_hash": str(payload.get("url_hash", "")),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        logger.warning(
            "enrichment_failed_to_dlq",
            message_id=msg_id,
            article_id=article_id,
            error=str(exc),
        )

    async def process_message(
        self,
        msg_id: str,
        fields: dict[bytes, bytes],
        stats: EnrichmentStats,
    ) -> None:
        payload: dict[str, Any] = {}
        article_id: int | None = None
        try:
            payload = decode_clean_event(fields)
            url_hash = payload.get("url_hash")
            if not url_hash:
                raise ValueError("Missing url_hash in CleanArticleEvent")

            async with self.session_factory() as session:
                article = await session.scalar(
                    select(Article).where(Article.url_hash == url_hash)
                )

            if article is None:
                stats.skipped_missing += 1
                await self.redis.xack(self.clean_stream, self.group, msg_id)
                return

            article_id = article.id
            mentions_count = await self.enrich_article_row(article)
            stats.articles_enriched += 1
            stats.mentions_saved += mentions_count
            await self.redis.xack(self.clean_stream, self.group, msg_id)
        except Exception as exc:
            stats.failed_dlq += 1
            await self._mark_failed_and_dlq(article_id, msg_id, payload, exc)
            await self.redis.xack(self.clean_stream, self.group, msg_id)

    async def reclaim_pending(self, stats: EnrichmentStats) -> int:
        reclaimed = 0
        next_id = "0-0"
        while True:
            next_id, messages, _ = await self.redis.xautoclaim(
                name=self.clean_stream,
                groupname=self.group,
                consumername=self.consumer,
                min_idle_time=self.reclaim_idle_ms,
                start_id=next_id,
                count=10,
            )
            if not messages:
                break
            for raw_id, fields in messages:
                msg_id = raw_id.decode() if isinstance(raw_id, bytes) else str(raw_id)
                await self.process_message(msg_id, fields, stats)
                reclaimed += 1
                stats.reclaimed_pel += 1
            if next_id in (b"0-0", "0-0"):
                break
        return reclaimed

    async def backfill_pending(self, limit: int = 20) -> EnrichmentStats:
        stats = EnrichmentStats()
        await self.setup()
        async with self.session_factory() as session:
            articles = list(
                (
                    await session.scalars(
                        select(Article)
                        .where(Article.status == "pending_enrichment")
                        .order_by(Article.id.desc())
                        .limit(limit)
                    )
                ).all()
            )
        for art in articles:
            try:
                saved = await self.enrich_article_row(art)
                stats.articles_enriched += 1
                stats.mentions_saved += saved
            except Exception as exc:
                stats.failed_dlq += 1
                await self._mark_failed_and_dlq(art.id, "backfill", {"url_hash": art.url_hash}, exc)
        return stats

    async def run(self, drain: bool = False, block_ms: int = 2000) -> EnrichmentStats:
        stats = EnrichmentStats()
        await self.setup()
        reclaimed = await self.reclaim_pending(stats)
        if reclaimed:
            logger.info("enrichment_pel_reclaimed", count=reclaimed)

        last_reclaim = time.monotonic()
        while True:
            batches = await self.redis.xreadgroup(
                groupname=self.group,
                consumername=self.consumer,
                streams={self.clean_stream: ">"},
                count=5,
                block=100 if drain else block_ms,
            )
            if not batches:
                if drain:
                    break
                if time.monotonic() - last_reclaim >= 10.0:
                    await self.reclaim_pending(stats)
                    last_reclaim = time.monotonic()
                continue

            for _, entries in batches:
                for raw_id, fields in entries:
                    msg_id = raw_id.decode() if isinstance(raw_id, bytes) else str(raw_id)
                    await self.process_message(msg_id, fields, stats)

        return stats


async def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="AI Sense ONNX INT8 Enrichment Worker")
    parser.add_argument("--drain", action="store_true", help="Drain stream:clean_articles & exit")
    parser.add_argument("--backfill", type=int, default=0, help="Enrich N pending DB articles")
    args = parser.parse_args()

    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    redis_client = aioredis.from_url(settings.redis_url)

    try:
        bundle = get_onnx_models()
        worker = EnrichmentWorker(
            redis_client=redis_client,
            session_factory=session_factory,
            bundle=bundle,
        )
        if args.backfill > 0:
            stats = await worker.backfill_pending(limit=args.backfill)
        else:
            stats = await worker.run(drain=args.drain)
        logger.info("enrichment_worker_finished", **stats.__dict__)
    finally:
        await redis_client.aclose()
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(_cli_main())
