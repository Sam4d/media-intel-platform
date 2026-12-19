from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Annotated, Any, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from media_intel.api.security import enforce_inbrief_guard
from media_intel.enrichment.iptc import BgeEmbedder
from media_intel.enrichment.onnx_loader import get_onnx_models
from media_intel.intelligence.inbrief import InBriefGenerator
from media_intel.intelligence.sentinel import SentinelDetector
from media_intel.storage.db import get_session
from media_intel.storage.models import Article, Entity, EntityMention, SentinelAlert

router = APIRouter(tags=["intelligence"])

DbSession = Annotated[AsyncSession, Depends(get_session)]
RRF_K = 60


@lru_cache(maxsize=1)
def get_bge_embedder() -> BgeEmbedder:
    return BgeEmbedder(get_onnx_models().bge_small)


@lru_cache(maxsize=1)
def get_inbrief_generator() -> InBriefGenerator:
    return InBriefGenerator(embedder=get_bge_embedder())


EmbedderDep = Annotated[BgeEmbedder, Depends(get_bge_embedder)]
InBriefDep = Annotated[InBriefGenerator, Depends(get_inbrief_generator)]


class InBriefRequest(BaseModel):
    query: str = Field(min_length=3, max_length=300)
    limit: int = Field(default=6, ge=1, le=12)
    wikidata_qid: str | None = Field(default=None, max_length=32)
    hours: int | None = Field(default=None, ge=1, le=720)
    max_bullets: int = Field(default=4, ge=1, le=8)


class SentinelScanRequest(BaseModel):
    window_hours: int = Field(default=1, ge=1, le=24)
    baseline_days: int = Field(default=7, ge=1, le=30)
    z_threshold: float = Field(default=2.5, ge=1.0, le=10.0)
    min_unique_domains: int = Field(default=3, ge=1, le=20)


class AlertStatusUpdate(BaseModel):
    status: Literal["open", "acknowledged", "resolved"]


@router.get("/articles/hybrid-search")
async def hybrid_search_articles(
    q: Annotated[str, Query(min_length=2, max_length=200)],
    session: DbSession,
    embedder: EmbedderDep,
    language: Annotated[str | None, Query(min_length=2, max_length=16)] = None,
    wikidata_qid: Annotated[str | None, Query(min_length=2, max_length=32)] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> dict[str, Any]:
    """Reciprocal Rank Fusion (RRF) combining Postgres full-text and pgvector HNSW."""
    pool_size = min(100, limit * 4)

    # 1. Lexical leg (Postgres GIN tsvector + ts_rank)
    ts_query = func.plainto_tsquery("simple", q)
    lex_rank_col = func.ts_rank(Article.search_vector, ts_query).label("lex_score")
    lex_stmt = (
        select(Article, lex_rank_col)
        .where(Article.search_vector.op("@@")(ts_query))
        .order_by(lex_rank_col.desc(), Article.published_at.desc())
        .limit(pool_size)
    )
    if language:
        lex_stmt = lex_stmt.where(Article.language == language)
    if wikidata_qid:
        lex_stmt = (
            lex_stmt.join(EntityMention, EntityMention.article_id == Article.id)
            .join(Entity, Entity.id == EntityMention.entity_id)
            .where(Entity.wikidata_qid == wikidata_qid)
            .distinct()
        )
    lex_rows = (await session.execute(lex_stmt)).all()

    # 2. Semantic leg (pgvector HNSW cosine distance)
    q_vec = embedder.embed_text(q).tolist()
    cos_dist = Article.embedding.cosine_distance(q_vec).label("cos_dist")
    sem_stmt = (
        select(Article, cos_dist)
        .where(Article.status == "enriched", Article.embedding.is_not(None))
        .order_by(cos_dist.asc())
        .limit(pool_size)
    )
    if language:
        sem_stmt = sem_stmt.where(Article.language == language)
    if wikidata_qid:
        sem_stmt = (
            sem_stmt.join(EntityMention, EntityMention.article_id == Article.id)
            .join(Entity, Entity.id == EntityMention.entity_id)
            .where(Entity.wikidata_qid == wikidata_qid)
            .distinct()
        )
    sem_rows = (await session.execute(sem_stmt)).all()

    # 3. Reciprocal Rank Fusion
    fused: dict[int, dict[str, Any]] = {}
    for rank_idx, (art, lex_score) in enumerate(lex_rows, start=1):
        entry = fused.setdefault(
            art.id,
            {
                "article": art,
                "rrf_score": 0.0,
                "lexical_rank": None,
                "lexical_score": None,
                "semantic_rank": None,
                "cosine_similarity": None,
            },
        )
        entry["rrf_score"] += 1.0 / (RRF_K + rank_idx)
        entry["lexical_rank"] = rank_idx
        entry["lexical_score"] = round(float(lex_score), 4)

    for rank_idx, (art, dist) in enumerate(sem_rows, start=1):
        entry = fused.setdefault(
            art.id,
            {
                "article": art,
                "rrf_score": 0.0,
                "lexical_rank": None,
                "lexical_score": None,
                "semantic_rank": None,
                "cosine_similarity": None,
            },
        )
        entry["rrf_score"] += 1.0 / (RRF_K + rank_idx)
        entry["semantic_rank"] = rank_idx
        entry["cosine_similarity"] = round(1.0 - float(dist), 4)

    ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[:limit]
    items = [
        {
            "id": row["article"].id,
            "title": row["article"].title,
            "url": row["article"].url,
            "source_id": row["article"].source_id,
            "source_domain": row["article"].source_domain,
            "language": row["article"].language,
            "status": row["article"].status,
            "published_at": row["article"].published_at.isoformat(),
            "iptc_topics": row["article"].iptc_topics or [],
            "rrf_score": round(float(row["rrf_score"]), 6),
            "lexical_rank": row["lexical_rank"],
            "semantic_rank": row["semantic_rank"],
            "cosine_similarity": row["cosine_similarity"],
        }
        for row in ranked
    ]
    return {"query": q, "fusion": "rrf", "count": len(items), "items": items}


@router.get("/entities")
async def list_entities(session: DbSession) -> dict[str, Any]:
    rows = (
        await session.execute(
            select(
                Entity.id,
                Entity.canonical_name,
                Entity.wikidata_qid,
                Entity.entity_type,
                func.count(EntityMention.id).label("mention_count"),
                func.avg(EntityMention.sentiment_score).label("avg_sentiment"),
                func.avg(EntityMention.relevance_8pt).label("avg_relevance"),
            )
            .outerjoin(EntityMention, EntityMention.entity_id == Entity.id)
            .group_by(Entity.id)
            .order_by(desc("mention_count"), Entity.canonical_name.asc())
        )
    ).all()

    items = [
        {
            "id": int(r.id),
            "canonical_name": r.canonical_name,
            "wikidata_qid": r.wikidata_qid,
            "entity_type": r.entity_type,
            "mention_count": int(r.mention_count),
            "avg_sentiment": round(float(r.avg_sentiment), 4)
            if r.avg_sentiment is not None
            else None,
            "avg_relevance_8pt": round(float(r.avg_relevance), 2)
            if r.avg_relevance is not None
            else None,
        }
        for r in rows
    ]
    return {"count": len(items), "items": items}


@router.get("/entities/{wikidata_qid}/analytics")
async def entity_analytics(
    wikidata_qid: str,
    session: DbSession,
    hours: Annotated[int, Query(ge=1, le=720)] = 168,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> dict[str, Any]:
    entity = await session.scalar(
        select(Entity).where(Entity.wikidata_qid == wikidata_qid)
    )
    if entity is None:
        raise HTTPException(status_code=404, detail=f"Entity {wikidata_qid} not found")

    cutoff = datetime.now(UTC) - timedelta(hours=hours)
    rows = (
        await session.execute(
            select(EntityMention, Article)
            .join(Article, Article.id == EntityMention.article_id)
            .where(
                EntityMention.entity_id == entity.id,
                Article.published_at >= cutoff,
            )
            .order_by(Article.published_at.desc())
        )
    ).all()

    sentiment_counts = {"positive": 0, "neutral": 0, "negative": 0}
    scores: list[float] = []
    relevances: list[int] = []
    pullthrough_articles: set[int] = set()
    all_articles: dict[int, dict[str, Any]] = {}
    matched_message_counts: dict[str, int] = {}

    for mention, art in rows:
        lbl = (mention.sentiment_label or "neutral").lower()
        if lbl in sentiment_counts:
            sentiment_counts[lbl] += 1
        if mention.sentiment_score is not None:
            scores.append(float(mention.sentiment_score))
        if mention.relevance_8pt is not None:
            relevances.append(int(mention.relevance_8pt))

        pt = mention.pull_through_match
        if isinstance(pt, dict) and pt.get("matched"):
            pullthrough_articles.add(art.id)
            for m in pt.get("matches", []):
                mid = str(m.get("message_id", ""))
                if mid:
                    matched_message_counts[mid] = matched_message_counts.get(mid, 0) + 1

        if art.id not in all_articles:
            all_articles[art.id] = {
                "article_id": art.id,
                "title": art.title,
                "url": art.url,
                "source_domain": art.source_domain,
                "published_at": art.published_at.isoformat(),
                "sentiment_label": mention.sentiment_label,
                "sentiment_score": mention.sentiment_score,
                "relevance_8pt": mention.relevance_8pt,
                "pull_through_matched": bool(isinstance(pt, dict) and pt.get("matched")),
            }

    unique_articles = len(all_articles)
    pt_rate = (len(pullthrough_articles) / unique_articles) if unique_articles else 0.0

    return {
        "entity": {
            "id": entity.id,
            "canonical_name": entity.canonical_name,
            "wikidata_qid": entity.wikidata_qid,
            "entity_type": entity.entity_type,
        },
        "window_hours": hours,
        "mention_count": len(rows),
        "unique_articles": unique_articles,
        "sentiment_breakdown": sentiment_counts,
        "avg_sentiment": round(sum(scores) / len(scores), 4) if scores else None,
        "avg_relevance_8pt": round(sum(relevances) / len(relevances), 2)
        if relevances
        else None,
        "pull_through": {
            "matched_articles": len(pullthrough_articles),
            "pull_through_rate": round(pt_rate, 4),
            "by_message_id": matched_message_counts,
        },
        "recent_articles": list(all_articles.values())[:limit],
    }


@router.post(
    "/intelligence/inbrief",
    dependencies=[Depends(enforce_inbrief_guard)],
)
async def generate_inbrief(
    payload: InBriefRequest,
    session: DbSession,
    generator: InBriefDep,
) -> dict[str, Any]:
    try:
        report = await generator.generate(
            session=session,
            query=payload.query,
            limit=payload.limit,
            wikidata_qid=payload.wikidata_qid,
            hours=payload.hours,
            max_bullets=payload.max_bullets,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Local Ollama LLM unavailable: {exc}",
        ) from exc
    return report.to_dict()


@router.get("/sentinel/alerts")
async def list_sentinel_alerts(
    session: DbSession,
    status: Annotated[str | None, Query(pattern="^(open|acknowledged|resolved)$")] = None,
    wikidata_qid: Annotated[str | None, Query(min_length=2, max_length=32)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> dict[str, Any]:
    stmt = (
        select(SentinelAlert, Entity.canonical_name, Entity.wikidata_qid)
        .join(Entity, Entity.id == SentinelAlert.entity_id)
        .order_by(SentinelAlert.triggered_at.desc())
        .limit(limit)
    )
    if status:
        stmt = stmt.where(SentinelAlert.status == status)
    if wikidata_qid:
        stmt = stmt.where(Entity.wikidata_qid == wikidata_qid)

    rows = (await session.execute(stmt)).all()
    items = [
        {
            "id": alert.id,
            "entity_id": alert.entity_id,
            "canonical_name": name,
            "wikidata_qid": qid,
            "alert_type": alert.alert_type,
            "z_score": alert.z_score,
            "baseline_mean": alert.baseline_mean,
            "current_value": alert.current_value,
            "unique_domains": alert.unique_domains,
            "article_ids": alert.article_ids,
            "status": alert.status,
            "triggered_at": alert.triggered_at.isoformat(),
        }
        for alert, name, qid in rows
    ]
    return {"count": len(items), "items": items}


@router.post("/sentinel/scan")
async def trigger_sentinel_scan(
    payload: SentinelScanRequest,
    session: DbSession,
) -> dict[str, Any]:
    detector = SentinelDetector(
        window_hours=payload.window_hours,
        baseline_days=payload.baseline_days,
        z_threshold=payload.z_threshold,
        min_unique_domains=payload.min_unique_domains,
    )
    alerts = await detector.scan(session)
    return {
        "alerts_created": len(alerts),
        "alert_ids": [a.id for a in alerts],
    }


@router.patch("/sentinel/alerts/{alert_id}")
async def update_sentinel_alert_status(
    alert_id: int,
    payload: AlertStatusUpdate,
    session: DbSession,
) -> dict[str, Any]:
    alert = await session.get(SentinelAlert, alert_id)
    if alert is None:
        raise HTTPException(status_code=404, detail=f"Sentinel alert {alert_id} not found")
    alert.status = payload.status
    await session.commit()
    await session.refresh(alert)
    return {
        "id": alert.id,
        "status": alert.status,
        "alert_type": alert.alert_type,
        "triggered_at": alert.triggered_at.isoformat(),
    }
