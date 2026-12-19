import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from media_intel.config import settings
from media_intel.enrichment.iptc import BgeEmbedder
from media_intel.intelligence.grounding import (
    GroundedClaim,
    GroundingVerifier,
    SourceArticle,
)
from media_intel.storage.models import Article, Entity, EntityMention

logger = structlog.get_logger(__name__)

BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


@dataclass(frozen=True)
class InBriefReport:
    query: str
    model: str
    claims: list[GroundedClaim]
    sources: list[SourceArticle]
    grounding_score: float
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "model": self.model,
            "grounding_score": round(self.grounding_score, 4),
            "latency_ms": round(self.latency_ms, 1),
            "claims": [c.to_dict() for c in self.claims],
            "sources": [s.to_dict() for s in self.sources],
        }


class OllamaClient:
    """Async client for local Ollama with keep_alive auto-unloading."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        keep_alive: str | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.keep_alive = keep_alive or settings.ollama_keep_alive
        self.timeout_sec = timeout_sec

    async def generate(self, prompt: str, system: str | None = None) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.1,
                "num_ctx": 4096,
                "num_predict": 320,
            },
        }
        if system:
            payload["system"] = system

        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data.get("response", "")).strip()


def build_inbrief_prompt(query: str, sources: list[SourceArticle], max_bullets: int = 4) -> str:
    source_blocks: list[str] = []
    for src in sources:
        excerpt = src.body.strip()[:600].replace("\n", " ")
        source_blocks.append(
            f"[{src.index}] {src.title} ({src.source_domain}, {src.published_at})\n{excerpt}"
        )
    joined_sources = "\n\n".join(source_blocks)
    return (
        f"Topic / Question: {query}\n\n"
        f"Sources:\n{joined_sources}\n\n"
        f"Write {max_bullets} concise executive brief bullet points answering the topic.\n"
        "Strict rules:\n"
        "1. Use ONLY facts explicitly stated in the Sources above.\n"
        "2. End EVERY bullet with inline citation brackets like [1] or [1][2].\n"
        "3. Never invent numbers, dates, or claims not present in the cited source.\n"
        "4. Output ONLY the bullet list starting each line with '- '."
    )


def parse_bullets(raw_text: str) -> list[str]:
    bullets: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if BULLET_PREFIX_RE.match(stripped):
            bullets.append(BULLET_PREFIX_RE.sub("", stripped).strip())
    if not bullets and raw_text.strip():
        bullets = [s.strip() for s in raw_text.strip().splitlines() if s.strip()]
    return bullets


class InBriefGenerator:
    """pgvector HNSW RAG + Ollama Qwen2.5-3B + GroundingVerifier pipeline."""

    def __init__(
        self,
        embedder: BgeEmbedder,
        ollama: OllamaClient | None = None,
        verifier: GroundingVerifier | None = None,
    ) -> None:
        self.embedder = embedder
        self.ollama = ollama or OllamaClient()
        self.verifier = verifier or GroundingVerifier(embedder)

    async def retrieve_sources(
        self,
        session: AsyncSession,
        query: str,
        limit: int = 6,
        wikidata_qid: str | None = None,
        hours: int | None = None,
    ) -> list[SourceArticle]:
        q_vec = self.embedder.embed_text(query).tolist()
        stmt = (
            select(Article)
            .where(Article.status == "enriched", Article.embedding.is_not(None))
            .order_by(Article.embedding.cosine_distance(q_vec))
            .limit(limit)
        )
        if hours is not None and hours > 0:
            cutoff = datetime.now(UTC) - timedelta(hours=hours)
            stmt = stmt.where(Article.published_at >= cutoff)
        if wikidata_qid:
            stmt = (
                stmt.join(EntityMention, EntityMention.article_id == Article.id)
                .join(Entity, Entity.id == EntityMention.entity_id)
                .where(Entity.wikidata_qid == wikidata_qid)
            )

        rows = list((await session.scalars(stmt)).all())
        return [
            SourceArticle(
                index=idx,
                article_id=art.id,
                title=art.title,
                body=art.body,
                source_domain=art.source_domain,
                url=art.url,
                published_at=art.published_at.isoformat(),
            )
            for idx, art in enumerate(rows, start=1)
        ]

    async def generate_from_sources(
        self,
        query: str,
        sources: list[SourceArticle],
        max_bullets: int = 4,
    ) -> InBriefReport:
        t0 = time.perf_counter()
        if not sources:
            return InBriefReport(
                query=query,
                model=self.ollama.model,
                claims=[],
                sources=[],
                grounding_score=0.0,
                latency_ms=0.0,
            )

        system = (
            "You are a media intelligence analyst writing strictly grounded executive briefs. "
            "Every claim must cite the provided numbered sources and never extrapolate."
        )
        prompt = build_inbrief_prompt(query, sources, max_bullets=max_bullets)
        raw_output = await self.ollama.generate(prompt=prompt, system=system)
        raw_bullets = parse_bullets(raw_output)
        verified = self.verifier.verify_claims(raw_bullets, sources)

        if verified:
            supported_count = sum(1 for c in verified if c.status == "supported")
            grounding_score = supported_count / len(verified)
        else:
            grounding_score = 0.0

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "inbrief_generated",
            model=self.ollama.model,
            sources=len(sources),
            claims=len(verified),
            grounding_score=round(grounding_score, 3),
            latency_ms=round(elapsed_ms, 1),
        )
        return InBriefReport(
            query=query,
            model=self.ollama.model,
            claims=verified,
            sources=sources,
            grounding_score=grounding_score,
            latency_ms=elapsed_ms,
        )

    async def generate(
        self,
        session: AsyncSession,
        query: str,
        limit: int = 6,
        wikidata_qid: str | None = None,
        hours: int | None = None,
        max_bullets: int = 4,
    ) -> InBriefReport:
        sources = await self.retrieve_sources(
            session=session,
            query=query,
            limit=limit,
            wikidata_qid=wikidata_qid,
            hours=hours,
        )
        return await self.generate_from_sources(query, sources, max_bullets=max_bullets)
