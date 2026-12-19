import hashlib
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from media_intel.api.app import app
from media_intel.api.intelligence import get_inbrief_generator
from media_intel.config import settings
from media_intel.enrichment.iptc import BgeEmbedder
from media_intel.enrichment.onnx_loader import get_onnx_models
from media_intel.intelligence.inbrief import InBriefGenerator
from media_intel.storage.db import get_session
from media_intel.storage.models import Article, Entity, EntityMention

MODELS_MANIFEST = Path("models/manifest.json")


class _ApiStubOllama:
    model = "qwen2.5:3b-api-stub"

    async def generate(self, prompt: str, system: str | None = None) -> str:
        return (
            "- AeroTest Corp faced a multi-country safety recall investigation today [1]\n"
        )


@pytest.mark.skipif(not MODELS_MANIFEST.exists(), reason="Local ONNX models not exported")
async def test_intelligence_api_hybrid_search_analytics_inbrief_and_sentinel() -> None:
    engine = create_async_engine(settings.database_url, poolclass=NullPool)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    bundle = get_onnx_models()
    embedder = BgeEmbedder(bundle.bge_small)
    stub_gen = InBriefGenerator(
        embedder=embedder,
        ollama=_ApiStubOllama(),  # type: ignore[arg-type]
    )

    test_qid = "Q888888888"
    url_hashes: list[str] = []
    now = datetime.now(UTC)

    async def override_session() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_inbrief_generator] = lambda: stub_gen

    try:
        # Seed 3 enriched multi-domain articles for a synthetic entity
        async with session_factory() as session:
            await session.execute(delete(Entity).where(Entity.wikidata_qid == test_qid))
            ent = Entity(
                canonical_name="AeroTest Corp",
                wikidata_qid=test_qid,
                aliases=["AeroTest Corp"],
                entity_type="organization",
                description="Synthetic aerospace company for API integration test",
            )
            session.add(ent)
            await session.flush()

            domains = ["wire1.test", "wire2.test", "wire3.test"]
            for idx, domain in enumerate(domains):
                url = f"https://{domain}/aerotest-api-recall-{idx}"
                u_hash = hashlib.sha256(url.encode()).hexdigest()
                url_hashes.append(u_hash)
                title = f"AeroTest Corp faces safety recall investigation #{idx}"
                body = (
                    "AeroTest Corp faced a multi-country safety recall investigation today "
                    "after regulators flagged turbine wing assembly defects."
                )
                vec = embedder.embed_text(f"{title}\n\n{body}").tolist()
                art = Article(
                    url=url,
                    url_hash=u_hash,
                    source_id="test_api_intel",
                    source_domain=domain,
                    title=title,
                    body=body,
                    language="en",
                    published_at=now - timedelta(minutes=5 + idx),
                    fetched_at=now,
                    status="enriched",
                    embedding=vec,
                    iptc_topics=[{"code": "medtop:04000000", "label": "economy", "score": 0.7}],
                )
                session.add(art)
                await session.flush()
                session.add(
                    EntityMention(
                        article_id=art.id,
                        entity_id=ent.id,
                        surface_text="AeroTest Corp",
                        char_span=[0, 13],
                        sentiment_label="negative",
                        sentiment_score=-0.88,
                        relevance_8pt=8,
                        pull_through_match={
                            "matched": True,
                            "threshold": 0.62,
                            "matches": [{"message_id": "safety_first", "score": 0.74}],
                        },
                    )
                )
            await session.commit()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Hybrid RRF Search
            hs_resp = await client.get(
                "/articles/hybrid-search",
                params={"q": "AeroTest safety recall", "wikidata_qid": test_qid, "limit": 5},
            )
            assert hs_resp.status_code == 200
            hs_data = hs_resp.json()
            assert hs_data["fusion"] == "rrf"
            assert hs_data["count"] == 3
            assert hs_data["items"][0]["rrf_score"] > 0

            # 2. Entities Roster & Analytics
            ents_resp = await client.get("/entities")
            assert ents_resp.status_code == 200
            assert any(e["wikidata_qid"] == test_qid for e in ents_resp.json()["items"])

            ana_resp = await client.get(f"/entities/{test_qid}/analytics", params={"hours": 24})
            assert ana_resp.status_code == 200
            ana = ana_resp.json()
            assert ana["mention_count"] == 3
            assert ana["sentiment_breakdown"]["negative"] == 3
            assert ana["avg_relevance_8pt"] == 8.0
            assert ana["pull_through"]["pull_through_rate"] == 1.0

            # 3. InBrief RAG Endpoint
            ib_resp = await client.post(
                "/intelligence/inbrief",
                json={
                    "query": "Summarize AeroTest Corp safety recall",
                    "wikidata_qid": test_qid,
                    "limit": 3,
                    "max_bullets": 2,
                },
            )
            assert ib_resp.status_code == 200
            ib_data = ib_resp.json()
            assert len(ib_data["sources"]) == 3
            assert ib_data["grounding_score"] == 1.0

            # 4. Sentinel Scan -> List Alerts -> Acknowledge Alert
            scan_resp = await client.post(
                "/sentinel/scan",
                json={"window_hours": 1, "baseline_days": 7, "z_threshold": 2.5},
            )
            assert scan_resp.status_code == 200
            assert scan_resp.json()["alerts_created"] >= 1

            alerts_resp = await client.get(
                "/sentinel/alerts",
                params={"wikidata_qid": test_qid, "status": "open"},
            )
            assert alerts_resp.status_code == 200
            alerts = alerts_resp.json()["items"]
            assert len(alerts) == 1
            alert_id = alerts[0]["id"]

            patch_resp = await client.patch(
                f"/sentinel/alerts/{alert_id}",
                json={"status": "acknowledged"},
            )
            assert patch_resp.status_code == 200
            assert patch_resp.json()["status"] == "acknowledged"
    finally:
        app.dependency_overrides.clear()
        async with session_factory() as cleanup:
            if url_hashes:
                await cleanup.execute(delete(Article).where(Article.url_hash.in_(url_hashes)))
            await cleanup.execute(delete(Entity).where(Entity.wikidata_qid == test_qid))
            await cleanup.commit()
        await engine.dispose()
