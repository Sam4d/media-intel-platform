from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_WEIGHTS_PATH = Path("configs/relevance_weights.yaml")


@dataclass(frozen=True)
class RelevanceWeights:
    base_score: float = 1.0
    headline_bonus: float = 3.0
    lead_paragraph_bonus: float = 1.5
    lead_paragraph_chars: int = 350
    frequency_bonus_per_extra_mention: float = 0.75
    max_frequency_bonus: float = 1.5
    centrality_bonus_max: float = 1.0
    min_score: int = 1
    max_score: int = 8

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_WEIGHTS_PATH) -> "RelevanceWeights":
        if not path.exists():
            return cls()
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls(
            base_score=float(raw.get("base_score", 1.0)),
            headline_bonus=float(raw.get("headline_bonus", 3.0)),
            lead_paragraph_bonus=float(raw.get("lead_paragraph_bonus", 1.5)),
            lead_paragraph_chars=int(raw.get("lead_paragraph_chars", 350)),
            frequency_bonus_per_extra_mention=float(
                raw.get("frequency_bonus_per_extra_mention", 0.75)
            ),
            max_frequency_bonus=float(raw.get("max_frequency_bonus", 1.5)),
            centrality_bonus_max=float(raw.get("centrality_bonus_max", 1.0)),
            min_score=int(raw.get("min_score", 1)),
            max_score=int(raw.get("max_score", 8)),
        )


class RelevanceScorer:
    """Computes an integer 1-8 PR relevance score per entity within an article."""

    def __init__(self, weights: RelevanceWeights | None = None) -> None:
        self.weights = weights or RelevanceWeights.from_yaml()

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_WEIGHTS_PATH) -> "RelevanceScorer":
        return cls(RelevanceWeights.from_yaml(path))

    def score_article_entities(
        self,
        title: str,
        body: str,
        mentions: list[dict[str, Any]],
    ) -> dict[str, int]:
        """Return {wikidata_qid: relevance_8pt} for all linked entities in an article."""
        if not mentions:
            return {}

        title_len = len(title.strip())
        # full_text is built as f"{title.strip()}\n\n{body.strip()}"
        body_start = title_len + 2 if title_len > 0 else 0
        lead_end = body_start + self.weights.lead_paragraph_chars

        by_qid: dict[str, list[tuple[int, int]]] = {}
        for m in mentions:
            qid = str(m["wikidata_qid"])
            span = m["char_span"]
            by_qid.setdefault(qid, []).append((int(span[0]), int(span[1])))

        total_mentions = len(mentions)
        scores: dict[str, int] = {}
        w = self.weights

        for qid, spans in by_qid.items():
            in_headline = any(s < title_len for s, _ in spans)
            in_lead = any(body_start <= s < lead_end for s, _ in spans)
            extra_mentions = max(0, len(spans) - 1)

            raw_score = w.base_score
            if in_headline:
                raw_score += w.headline_bonus
            if in_lead:
                raw_score += w.lead_paragraph_bonus
            raw_score += min(
                w.max_frequency_bonus,
                extra_mentions * w.frequency_bonus_per_extra_mention,
            )
            centrality = len(spans) / total_mentions
            raw_score += centrality * w.centrality_bonus_max

            clamped = max(w.min_score, min(w.max_score, int(round(raw_score))))
            scores[qid] = clamped

        return scores
