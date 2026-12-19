import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import structlog
import yaml
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from media_intel.enrichment.iptc import BgeEmbedder
from media_intel.enrichment.ner import ExtractedEntity
from media_intel.enrichment.onnx_loader import OnnxModelBundle
from media_intel.storage.models import Entity

logger = structlog.get_logger(__name__)

DEFAULT_BRANDS_PATH = Path("configs/monitored_brands.yaml")
DEFAULT_CONTEXT_SIM_AMBIGUOUS = 0.54
DEFAULT_CONTEXT_SIM_UNAMBIGUOUS = 0.25


def _normalize_alias(text: str) -> str:
    cleaned = re.sub(r"[^\w\s&.-]", "", text.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


@dataclass(frozen=True)
class MonitoredEntitySpec:
    canonical_name: str
    wikidata_qid: str
    entity_type: str
    aliases: tuple[str, ...]
    description: str
    key_messages: tuple[dict[str, Any], ...]
    ambiguous: bool
    min_context_sim: float
    desc_emb: np.ndarray
    db_id: int | None = None


@dataclass(frozen=True)
class LinkedMention:
    entity_id: int | None
    wikidata_qid: str
    canonical_name: str
    entity_type: str
    surface_text: str
    char_span: tuple[int, int]
    ner_score: float
    context_similarity: float


def load_monitored_brands_yaml(path: Path = DEFAULT_BRANDS_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing monitored brands config at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return list(raw.get("entities", []))


class WikidataEntityLinker:
    """Resolves NER mentions to monitored Wikidata QIDs using alias + context embedding checks."""

    def __init__(
        self,
        embedder: BgeEmbedder,
        specs: list[MonitoredEntitySpec],
    ) -> None:
        self.embedder = embedder
        self.specs = specs
        self._alias_index: dict[str, list[MonitoredEntitySpec]] = {}
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._alias_index.clear()
        for spec in self.specs:
            names = {spec.canonical_name, *spec.aliases}
            for name in names:
                norm = _normalize_alias(name)
                if norm:
                    self._alias_index.setdefault(norm, []).append(spec)

    @classmethod
    def from_yaml(
        cls,
        embedder: BgeEmbedder,
        config_path: Path = DEFAULT_BRANDS_PATH,
    ) -> "WikidataEntityLinker":
        entries = load_monitored_brands_yaml(config_path)
        descriptions = [
            f"{e['canonical_name']}: {e.get('description', '').strip()}" for e in entries
        ]
        embeddings = embedder.embed_batch(descriptions, batch_size=16)

        specs: list[MonitoredEntitySpec] = []
        for entry, emb in zip(entries, embeddings, strict=True):
            ambiguous = bool(entry.get("ambiguous", False))
            default_sim = (
                DEFAULT_CONTEXT_SIM_AMBIGUOUS if ambiguous else DEFAULT_CONTEXT_SIM_UNAMBIGUOUS
            )
            specs.append(
                MonitoredEntitySpec(
                    canonical_name=str(entry["canonical_name"]),
                    wikidata_qid=str(entry["wikidata_qid"]),
                    entity_type=str(entry["entity_type"]),
                    aliases=tuple(str(a) for a in entry.get("aliases", [])),
                    description=str(entry.get("description", "")).strip(),
                    key_messages=tuple(entry.get("key_messages", []) or []),
                    ambiguous=ambiguous,
                    min_context_sim=float(entry.get("min_context_sim", default_sim)),
                    desc_emb=emb.astype(np.float32),
                )
            )
        return cls(embedder=embedder, specs=specs)

    @classmethod
    def from_bundle(
        cls,
        bundle: OnnxModelBundle,
        config_path: Path = DEFAULT_BRANDS_PATH,
    ) -> "WikidataEntityLinker":
        return cls.from_yaml(BgeEmbedder(bundle.bge_small), config_path=config_path)

    async def sync_to_db(self, session: AsyncSession) -> int:
        """Upsert monitored entities + desc_emb into PostgreSQL and populate db_id on specs."""
        for spec in self.specs:
            stmt = (
                pg_insert(Entity)
                .values(
                    canonical_name=spec.canonical_name,
                    wikidata_qid=spec.wikidata_qid,
                    aliases=list(spec.aliases),
                    entity_type=spec.entity_type,
                    description=spec.description,
                    key_messages=list(spec.key_messages),
                    desc_emb=spec.desc_emb.tolist(),
                )
                .on_conflict_do_update(
                    index_elements=[Entity.wikidata_qid],
                    set_={
                        "canonical_name": spec.canonical_name,
                        "aliases": list(spec.aliases),
                        "entity_type": spec.entity_type,
                        "description": spec.description,
                        "key_messages": list(spec.key_messages),
                        "desc_emb": spec.desc_emb.tolist(),
                    },
                )
            )
            await session.execute(stmt)
        await session.commit()

        qids = [s.wikidata_qid for s in self.specs]
        rows = (
            await session.execute(
                select(Entity.id, Entity.wikidata_qid).where(Entity.wikidata_qid.in_(qids))
            )
        ).all()
        qid_to_id = {qid: int(eid) for eid, qid in rows}

        self.specs = [
            MonitoredEntitySpec(
                canonical_name=s.canonical_name,
                wikidata_qid=s.wikidata_qid,
                entity_type=s.entity_type,
                aliases=s.aliases,
                description=s.description,
                key_messages=s.key_messages,
                ambiguous=s.ambiguous,
                min_context_sim=s.min_context_sim,
                desc_emb=s.desc_emb,
                db_id=qid_to_id.get(s.wikidata_qid),
            )
            for s in self.specs
        ]
        self._rebuild_index()
        logger.info("monitored_entities_synced", count=len(self.specs))
        return len(self.specs)

    @staticmethod
    def _extract_snippet(text: str, char_span: tuple[int, int], window_chars: int = 240) -> str:
        start = max(0, char_span[0] - window_chars)
        end = min(len(text), char_span[1] + window_chars)
        return text[start:end].strip()

    def link_mentions(
        self,
        text: str,
        mentions: list[ExtractedEntity],
    ) -> list[LinkedMention]:
        """Link NER mentions to monitored Wikidata entities with context similarity check."""
        if not mentions:
            return []

        linked: list[LinkedMention] = []
        for mention in mentions:
            norm = _normalize_alias(mention.surface_text)
            candidates = self._alias_index.get(norm)
            if not candidates:
                continue

            snippet = self._extract_snippet(text, mention.char_span)
            snippet_emb = self.embedder.embed_text(snippet)

            best_spec: MonitoredEntitySpec | None = None
            best_sim = -1.0
            for spec in candidates:
                sim = float(np.dot(snippet_emb, spec.desc_emb))
                if sim > best_sim:
                    best_sim = sim
                    best_spec = spec

            if best_spec is None or best_sim < best_spec.min_context_sim:
                continue

            linked.append(
                LinkedMention(
                    entity_id=best_spec.db_id,
                    wikidata_qid=best_spec.wikidata_qid,
                    canonical_name=best_spec.canonical_name,
                    entity_type=best_spec.entity_type,
                    surface_text=mention.surface_text,
                    char_span=mention.char_span,
                    ner_score=mention.score,
                    context_similarity=round(best_sim, 4),
                )
            )
        return linked
