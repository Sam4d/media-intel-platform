import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from media_intel.enrichment.iptc import BgeEmbedder
from media_intel.intelligence.pullthrough import split_sentences

CITATION_RE = re.compile(r"\[(\d+)\]")
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
NEGATION_WORDS = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "denied",
        "denies",
        "rejected",
        "cancelled",
        "canceled",
        "halted",
        "failed",
    }
)


@dataclass(frozen=True)
class SourceArticle:
    index: int
    article_id: int
    title: str
    body: str
    source_domain: str
    url: str
    published_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "article_id": self.article_id,
            "title": self.title,
            "source_domain": self.source_domain,
            "url": self.url,
            "published_at": self.published_at,
        }


@dataclass(frozen=True)
class GroundedClaim:
    text: str
    citations: list[int]
    status: str  # "supported" | "unverified" | "unsupported"
    entailment_score: float
    reason: str
    evidence_sentence: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "citations": self.citations,
            "status": self.status,
            "entailment_score": round(self.entailment_score, 4),
            "reason": self.reason,
            "evidence_sentence": self.evidence_sentence,
        }


def extract_citations(text: str) -> list[int]:
    seen: list[int] = []
    for match in CITATION_RE.finditer(text):
        idx = int(match.group(1))
        if idx not in seen:
            seen.append(idx)
    return seen


def strip_citations(text: str) -> str:
    cleaned = CITATION_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip(" -*•\t")


def _extract_numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", "") for m in NUMBER_RE.finditer(text)}


def _has_negation(text: str) -> bool:
    tokens = set(re.findall(r"[a-z']+", text.lower()))
    return bool(tokens & NEGATION_WORDS)


class GroundingVerifier:
    """Verifies generated InBrief claims against cited source articles."""

    def __init__(
        self,
        embedder: BgeEmbedder,
        support_threshold: float = 0.62,
        unverified_threshold: float = 0.48,
    ) -> None:
        self.embedder = embedder
        self.support_threshold = support_threshold
        self.unverified_threshold = unverified_threshold

    def verify_claims(
        self,
        raw_claims: list[str],
        sources: list[SourceArticle],
    ) -> list[GroundedClaim]:
        if not raw_claims:
            return []

        source_map = {s.index: s for s in sources}
        source_sents: dict[int, list[str]] = {}
        source_vecs: dict[int, np.ndarray] = {}

        for src in sources:
            full = f"{src.title.strip()}. {src.body.strip()}".strip()
            sents = split_sentences(full, min_chars=12)
            source_sents[src.index] = sents
            source_vecs[src.index] = self.embedder.embed_batch(sents, batch_size=16)

        results: list[GroundedClaim] = []
        for raw in raw_claims:
            citations = extract_citations(raw)
            claim_text = strip_citations(raw)
            if not claim_text:
                continue

            if not citations:
                results.append(
                    GroundedClaim(
                        text=claim_text,
                        citations=[],
                        status="unsupported",
                        entailment_score=0.0,
                        reason="missing_citation",
                    )
                )
                continue

            valid_cites = [c for c in citations if c in source_map]
            if not valid_cites:
                results.append(
                    GroundedClaim(
                        text=claim_text,
                        citations=citations,
                        status="unsupported",
                        entailment_score=0.0,
                        reason="invalid_citation_index",
                    )
                )
                continue

            claim_vec = self.embedder.embed_text(claim_text)
            best_score = -1.0
            best_sent = ""
            cited_full_text_parts: list[str] = []

            for c_idx in valid_cites:
                src = source_map[c_idx]
                cited_full_text_parts.append(f"{src.title} {src.body}")
                vecs = source_vecs[c_idx]
                sims = vecs @ claim_vec
                top_i = int(np.argmax(sims))
                if float(sims[top_i]) > best_score:
                    best_score = float(sims[top_i])
                    best_sent = source_sents[c_idx][top_i]

            cited_blob = " ".join(cited_full_text_parts)
            claim_nums = _extract_numbers(claim_text)
            source_nums = _extract_numbers(cited_blob)
            ungrounded_nums = claim_nums - source_nums

            if ungrounded_nums:
                results.append(
                    GroundedClaim(
                        text=claim_text,
                        citations=valid_cites,
                        status="unsupported",
                        entailment_score=best_score,
                        reason=f"ungrounded_numbers:{','.join(sorted(ungrounded_nums))}",
                        evidence_sentence=best_sent[:260],
                    )
                )
                continue

            if _has_negation(claim_text) != _has_negation(best_sent):
                results.append(
                    GroundedClaim(
                        text=claim_text,
                        citations=valid_cites,
                        status="unsupported",
                        entailment_score=best_score,
                        reason="negation_polarity_mismatch",
                        evidence_sentence=best_sent[:260],
                    )
                )
                continue

            if best_score >= self.support_threshold:
                status = "supported"
                reason = "entailed_by_source"
            elif best_score >= self.unverified_threshold:
                status = "unverified"
                reason = "weak_semantic_support"
            else:
                status = "unsupported"
                reason = "low_semantic_similarity"

            results.append(
                GroundedClaim(
                    text=claim_text,
                    citations=valid_cites,
                    status=status,
                    entailment_score=best_score,
                    reason=reason,
                    evidence_sentence=best_sent[:260],
                )
            )

        return results
