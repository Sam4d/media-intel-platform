import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from media_intel.enrichment.iptc import BgeEmbedder
from media_intel.enrichment.linker import MonitoredEntitySpec

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
DEFAULT_PULLTHROUGH_THRESHOLD = 0.62


@dataclass(frozen=True)
class EmbeddedKeyMessage:
    message_id: str
    text: str
    embedding: np.ndarray


def split_sentences(text: str, min_chars: int = 20) -> list[str]:
    parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(text.strip()) if s.strip()]
    kept = [s for s in parts if len(s) >= min_chars]
    if not kept and text.strip():
        return [text.strip()]
    return kept


class PullThroughMatcher:
    """Matches article sentences against each brand's PR key messages via BGE-small cosine."""

    def __init__(
        self,
        embedder: BgeEmbedder,
        specs: list[MonitoredEntitySpec],
        threshold: float = DEFAULT_PULLTHROUGH_THRESHOLD,
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self._by_qid: dict[str, list[EmbeddedKeyMessage]] = {}
        self._build_index(specs)

    def _build_index(self, specs: list[MonitoredEntitySpec]) -> None:
        all_texts: list[str] = []
        meta: list[tuple[str, str, str]] = []
        for spec in specs:
            for msg in spec.key_messages:
                msg_text = str(msg.get("text", "")).strip()
                msg_id = str(msg.get("id", "")).strip()
                if msg_text and msg_id:
                    all_texts.append(msg_text)
                    meta.append((spec.wikidata_qid, msg_id, msg_text))

        if not all_texts:
            return

        matrix = self.embedder.embed_batch(all_texts, batch_size=32)
        for (qid, msg_id, msg_text), emb in zip(meta, matrix, strict=True):
            self._by_qid.setdefault(qid, []).append(
                EmbeddedKeyMessage(
                    message_id=msg_id,
                    text=msg_text,
                    embedding=emb.astype(np.float32),
                )
            )

    def match_article(
        self,
        title: str,
        body: str,
        qids: set[str],
        threshold: float | None = None,
    ) -> dict[str, dict[str, Any] | None]:
        """Compute PR pull-through matches per wikidata_qid, reusing sentence embeddings."""
        active_threshold = self.threshold if threshold is None else threshold
        relevant_qids = [qid for qid in qids if qid in self._by_qid]
        if not relevant_qids:
            return {qid: None for qid in qids}

        full_text = f"{title.strip()}\n\n{body.strip()}".strip()
        sentences = split_sentences(full_text)
        if not sentences:
            return {qid: None for qid in qids}

        sent_matrix = self.embedder.embed_batch(sentences, batch_size=16)
        results: dict[str, dict[str, Any] | None] = {qid: None for qid in qids}

        for qid in relevant_qids:
            key_msgs = self._by_qid[qid]
            msg_matrix = np.vstack([km.embedding for km in key_msgs])
            sim_matrix = msg_matrix @ sent_matrix.T  # (num_msgs, num_sents)

            matched_items: list[dict[str, Any]] = []
            for m_idx, km in enumerate(key_msgs):
                best_s_idx = int(np.argmax(sim_matrix[m_idx]))
                best_score = float(sim_matrix[m_idx, best_s_idx])
                if best_score >= active_threshold:
                    matched_items.append(
                        {
                            "message_id": km.message_id,
                            "message_text": km.text,
                            "score": round(best_score, 4),
                            "matched_sentence": sentences[best_s_idx][:300],
                        }
                    )

            if matched_items:
                matched_items.sort(key=lambda x: x["score"], reverse=True)
                results[qid] = {
                    "matched": True,
                    "threshold": active_threshold,
                    "matches": matched_items,
                }

        return results
