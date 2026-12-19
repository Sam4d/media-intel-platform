import argparse
import asyncio
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.config import settings
from media_intel.storage.models import Article, Entity, EntityMention, SentinelAlert

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class CrisisCandidate:
    entity_id: int
    canonical_name: str
    alert_type: str  # "volume_spike" | "sentiment_crash" | "combined_crisis"
    z_score: float
    baseline_mean: float
    current_value: float
    unique_domains: int
    article_ids: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "canonical_name": self.canonical_name,
            "alert_type": self.alert_type,
            "z_score": round(self.z_score, 3),
            "baseline_mean": round(self.baseline_mean, 3),
            "current_value": round(self.current_value, 3),
            "unique_domains": self.unique_domains,
            "article_ids": self.article_ids,
        }


def compute_z_score(
    current_value: float,
    baseline_buckets: list[float],
    min_std: float = 0.5,
) -> tuple[float, float, float]:
    """Return (z_score, baseline_mean, effective_std) over historical bucket counts."""
    if not baseline_buckets:
        return 0.0, 0.0, min_std
    mean = sum(baseline_buckets) / len(baseline_buckets)
    variance = sum((x - mean) ** 2 for x in baseline_buckets) / len(baseline_buckets)
    std = max(math.sqrt(variance), min_std)
    z = (current_value - mean) / std
    return z, mean, std


def evaluate_entity_window(
    entity_id: int,
    canonical_name: str,
    current_mentions: list[tuple[int, str, str | None, float | None]],
    baseline_volume_buckets: list[float],
    baseline_negative_buckets: list[float],
    z_threshold: float = 2.5,
    min_unique_domains: int = 3,
    negative_avg_threshold: float = -0.30,
) -> CrisisCandidate | None:
    """Evaluate one entity's current window for volume spike or sentiment crash.

    current_mentions rows: (article_id, source_domain, sentiment_label, sentiment_score).
    """
    if not current_mentions:
        return None

    # Deduplicate per article so multiple mentions in one article don't inflate volume
    by_article: dict[int, tuple[str, list[str], list[float]]] = {}
    for art_id, domain, label, score in current_mentions:
        entry = by_article.setdefault(art_id, (domain, [], []))
        if label:
            entry[1].append(label.lower())
        if score is not None:
            entry[2].append(float(score))

    unique_domains = len({d for d, _, _ in by_article.values() if d})
    if unique_domains < min_unique_domains:
        return None

    article_ids = sorted(by_article.keys())
    current_vol = float(len(article_ids))
    z_vol, mean_vol, _ = compute_z_score(current_vol, baseline_volume_buckets)
    vol_triggered = z_vol >= z_threshold

    neg_article_count = sum(
        1
        for _, labels, scores in by_article.values()
        if ("negative" in labels) or (scores and (sum(scores) / len(scores)) <= -0.25)
    )
    all_scores = [s for _, _, scores in by_article.values() for s in scores]
    avg_sentiment = (sum(all_scores) / len(all_scores)) if all_scores else 0.0

    z_neg, mean_neg, _ = compute_z_score(float(neg_article_count), baseline_negative_buckets)
    neg_triggered = (
        neg_article_count >= min_unique_domains
        and z_neg >= z_threshold
        and avg_sentiment <= negative_avg_threshold
    )

    if vol_triggered and neg_triggered:
        return CrisisCandidate(
            entity_id=entity_id,
            canonical_name=canonical_name,
            alert_type="combined_crisis",
            z_score=max(z_vol, z_neg),
            baseline_mean=mean_vol,
            current_value=current_vol,
            unique_domains=unique_domains,
            article_ids=article_ids,
        )
    if neg_triggered:
        return CrisisCandidate(
            entity_id=entity_id,
            canonical_name=canonical_name,
            alert_type="sentiment_crash",
            z_score=z_neg,
            baseline_mean=mean_neg,
            current_value=float(neg_article_count),
            unique_domains=unique_domains,
            article_ids=article_ids,
        )
    if vol_triggered:
        return CrisisCandidate(
            entity_id=entity_id,
            canonical_name=canonical_name,
            alert_type="volume_spike",
            z_score=z_vol,
            baseline_mean=mean_vol,
            current_value=current_vol,
            unique_domains=unique_domains,
            article_ids=article_ids,
        )
    return None


class SentinelDetector:
    """Rolling Z-score crisis detector with multi-domain confirmation & cooldown."""

    def __init__(
        self,
        window_hours: int = 1,
        baseline_days: int = 7,
        z_threshold: float = 2.5,
        min_unique_domains: int = 3,
        cooldown_hours: int = 2,
    ) -> None:
        self.window_hours = window_hours
        self.baseline_days = baseline_days
        self.z_threshold = z_threshold
        self.min_unique_domains = min_unique_domains
        self.cooldown_hours = cooldown_hours

    async def scan(
        self,
        session: AsyncSession,
        now: datetime | None = None,
    ) -> list[SentinelAlert]:
        ref_now = now or datetime.now(UTC)
        current_start = ref_now - timedelta(hours=self.window_hours)
        baseline_start = current_start - timedelta(days=self.baseline_days)
        total_baseline_buckets = max(1, (self.baseline_days * 24) // self.window_hours)
        bucket_seconds = self.window_hours * 3600

        entities = list((await session.scalars(select(Entity))).all())
        if not entities:
            return []

        rows = (
            await session.execute(
                select(
                    EntityMention.entity_id,
                    Article.id,
                    Article.source_domain,
                    Article.published_at,
                    EntityMention.sentiment_label,
                    EntityMention.sentiment_score,
                )
                .join(Article, Article.id == EntityMention.article_id)
                .where(
                    Article.status == "enriched",
                    Article.published_at >= baseline_start,
                    Article.published_at <= ref_now,
                )
            )
        ).all()

        by_entity: dict[int, list[tuple[int, str, datetime, str | None, float | None]]] = {}
        for eid, art_id, domain, pub_at, lbl, score in rows:
            by_entity.setdefault(int(eid), []).append(
                (int(art_id), str(domain), pub_at, lbl, score)
            )

        created_alerts: list[SentinelAlert] = []
        cooldown_cutoff = ref_now - timedelta(hours=self.cooldown_hours)

        for entity in entities:
            ent_rows = by_entity.get(entity.id, [])
            if not ent_rows:
                continue

            current_mentions: list[tuple[int, str, str | None, float | None]] = []
            vol_bucket_articles: dict[int, set[int]] = {}
            neg_bucket_articles: dict[int, set[int]] = {}

            for art_id, domain, pub_at, lbl, score in ent_rows:
                if pub_at >= current_start:
                    current_mentions.append((art_id, domain, lbl, score))
                else:
                    delta_sec = (pub_at - baseline_start).total_seconds()
                    b_idx = int(delta_sec // bucket_seconds)
                    if 0 <= b_idx < total_baseline_buckets:
                        vol_bucket_articles.setdefault(b_idx, set()).add(art_id)
                        if (lbl and lbl.lower() == "negative") or (
                            score is not None and float(score) <= -0.25
                        ):
                            neg_bucket_articles.setdefault(b_idx, set()).add(art_id)

            vol_buckets = [
                float(len(vol_bucket_articles.get(i, set())))
                for i in range(total_baseline_buckets)
            ]
            neg_buckets = [
                float(len(neg_bucket_articles.get(i, set())))
                for i in range(total_baseline_buckets)
            ]

            candidate = evaluate_entity_window(
                entity_id=entity.id,
                canonical_name=entity.canonical_name,
                current_mentions=current_mentions,
                baseline_volume_buckets=vol_buckets,
                baseline_negative_buckets=neg_buckets,
                z_threshold=self.z_threshold,
                min_unique_domains=self.min_unique_domains,
            )
            if candidate is None:
                continue

            existing = await session.scalar(
                select(SentinelAlert).where(
                    SentinelAlert.entity_id == entity.id,
                    SentinelAlert.alert_type == candidate.alert_type,
                    SentinelAlert.status == "open",
                    SentinelAlert.triggered_at >= cooldown_cutoff,
                )
            )
            if existing is not None:
                continue

            alert = SentinelAlert(
                entity_id=candidate.entity_id,
                alert_type=candidate.alert_type,
                z_score=round(candidate.z_score, 4),
                baseline_mean=round(candidate.baseline_mean, 4),
                current_value=round(candidate.current_value, 4),
                unique_domains=candidate.unique_domains,
                article_ids=candidate.article_ids,
                status="open",
                triggered_at=ref_now,
            )
            session.add(alert)
            created_alerts.append(alert)
            logger.warning("sentinel_alert_triggered", **candidate.to_dict())

        if created_alerts:
            await session.commit()
            for alert in created_alerts:
                await session.refresh(alert)

        return created_alerts


async def _cli_main() -> None:
    parser = argparse.ArgumentParser(description="Sentinel Rolling Z-Score Crisis Detector")
    parser.add_argument("--window-hours", type=int, default=1)
    parser.add_argument("--baseline-days", type=int, default=7)
    parser.add_argument("--z-threshold", type=float, default=2.5)
    parser.add_argument("--min-domains", type=int, default=3)
    args = parser.parse_args()

    eng = create_async_engine(settings.database_url, poolclass=NullPool)
    sf = async_sessionmaker(eng, class_=AsyncSession, expire_on_commit=False)
    try:
        detector = SentinelDetector(
            window_hours=args.window_hours,
            baseline_days=args.baseline_days,
            z_threshold=args.z_threshold,
            min_unique_domains=args.min_domains,
        )
        async with sf() as session:
            alerts = await detector.scan(session)
        logger.info("sentinel_scan_complete", alerts_created=len(alerts))
    finally:
        await eng.dispose()


if __name__ == "__main__":
    asyncio.run(_cli_main())
