import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from media_intel.enrichment.onnx_loader import LoadedOnnxModel, OnnxModelBundle

WORD_PATTERN = re.compile(r"\w+(?:[-_]\w+)*|\S")
DEFAULT_NER_LABELS: tuple[str, ...] = ("company", "organization", "person")
LABEL_NORMALIZATION: dict[str, str] = {"company": "organization"}


@dataclass(frozen=True)
class ExtractedEntity:
    surface_text: str
    char_span: tuple[int, int]
    entity_type: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface_text": self.surface_text,
            "char_span": [self.char_span[0], self.char_span[1]],
            "entity_type": self.entity_type,
            "score": round(self.score, 4),
        }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class GlinerExtractor:
    """Pure ONNX Runtime INT8 zero-shot NER extractor for GLiNER (markerV0)."""

    def __init__(
        self,
        gliner_model: LoadedOnnxModel,
        labels: tuple[str, ...] = DEFAULT_NER_LABELS,
        threshold: float = 0.35,
    ) -> None:
        self._model = gliner_model
        self.labels = labels
        self.threshold = threshold

        cfg_path = gliner_model.model_path.parent / "gliner_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        self.max_width = int(cfg.get("max_width", 12))
        self.max_len = int(cfg.get("max_len", 384))
        self.ent_token = str(cfg.get("ent_token", "<<ENT>>"))
        self.sep_token = str(cfg.get("sep_token", "<<SEP>>"))

        tok = self._model.tokenizer
        self.cls_id = int(tok.cls_token_id if tok.cls_token_id is not None else 1)
        self.eos_id = int(tok.sep_token_id if tok.sep_token_id is not None else 2)
        self.ent_id = int(tok.convert_tokens_to_ids(self.ent_token))
        self.sep_id = int(tok.convert_tokens_to_ids(self.sep_token))

    @classmethod
    def from_bundle(
        cls,
        bundle: OnnxModelBundle,
        labels: tuple[str, ...] = DEFAULT_NER_LABELS,
        threshold: float = 0.35,
    ) -> "GlinerExtractor":
        return cls(bundle.gliner, labels=labels, threshold=threshold)

    def _split_words(self, text: str) -> list[tuple[str, int, int]]:
        return [(m.group(0), m.start(), m.end()) for m in WORD_PATTERN.finditer(text)]

    def _build_prompt_ids(self, labels: tuple[str, ...]) -> list[int]:
        tok = self._model.tokenizer
        ids: list[int] = [self.cls_id]
        for lbl in labels:
            ids.append(self.ent_id)
            ids.extend(tok.encode(lbl, add_special_tokens=False))
        ids.append(self.sep_id)
        return ids

    def _infer_chunk(
        self,
        text: str,
        words: list[tuple[str, int, int]],
        labels: tuple[str, ...],
        threshold: float,
    ) -> list[ExtractedEntity]:
        if not words:
            return []

        tok = self._model.tokenizer
        input_ids = self._build_prompt_ids(labels)
        words_mask = [0] * len(input_ids)

        kept_words: list[tuple[str, int, int]] = []
        # Reserve 1 slot for trailing [SEP]
        budget = self.max_len - 1
        for word_text, start, end in words:
            sub_ids = tok.encode(word_text, add_special_tokens=False)
            if not sub_ids:
                sub_ids = [int(tok.unk_token_id or 3)]
            if len(input_ids) + len(sub_ids) > budget:
                break
            kept_words.append((word_text, start, end))
            word_idx = len(kept_words)  # 1-based word index for GLiNER markerV0
            input_ids.extend(sub_ids)
            words_mask.append(word_idx)
            if len(sub_ids) > 1:
                words_mask.extend([0] * (len(sub_ids) - 1))

        if not kept_words:
            return []

        input_ids.append(self.eos_id)
        words_mask.append(0)

        num_words = len(kept_words)
        seq_len = len(input_ids)
        num_spans = num_words * self.max_width

        span_idx = np.zeros((1, num_spans, 2), dtype=np.int64)
        span_mask = np.zeros((1, num_spans), dtype=bool)
        for i in range(num_words):
            base = i * self.max_width
            max_w = min(self.max_width, num_words - i)
            for w in range(max_w):
                span_idx[0, base + w, 0] = i
                span_idx[0, base + w, 1] = i + w
                span_mask[0, base + w] = True

        ort_inputs = {
            "input_ids": np.array([input_ids], dtype=np.int64),
            "attention_mask": np.ones((1, seq_len), dtype=np.int64),
            "words_mask": np.array([words_mask], dtype=np.int64),
            "text_lengths": np.array([[num_words]], dtype=np.int64),
            "span_idx": span_idx,
            "span_mask": span_mask,
        }
        (logits,) = self._model.session.run(["logits"], ort_inputs)
        # logits shape: (1, num_words, max_width, num_labels)
        probs = _sigmoid(logits[0])

        candidates: list[ExtractedEntity] = []
        valid_mask = span_mask[0].reshape(num_words, self.max_width)
        hits = np.argwhere((probs >= threshold) & valid_mask[:, :, None])
        for start_w, width_w, label_i in hits:
            s_idx = int(start_w)
            e_idx = s_idx + int(width_w)
            char_start = kept_words[s_idx][1]
            char_end = kept_words[e_idx][2]
            surface = text[char_start:char_end].strip()
            if not surface:
                continue
            candidates.append(
                ExtractedEntity(
                    surface_text=surface,
                    char_span=(char_start, char_end),
                    entity_type=LABEL_NORMALIZATION.get(labels[int(label_i)], labels[int(label_i)]),
                    score=float(probs[s_idx, int(width_w), int(label_i)]),
                )
            )

        return self._greedy_dedup(candidates)

    @staticmethod
    def _greedy_dedup(candidates: list[ExtractedEntity]) -> list[ExtractedEntity]:
        ordered = sorted(
            candidates,
            key=lambda c: (-c.score, -(c.char_span[1] - c.char_span[0])),
        )
        selected: list[ExtractedEntity] = []
        for cand in ordered:
            c_start, c_end = cand.char_span
            overlaps = any(
                not (c_end <= kept.char_span[0] or c_start >= kept.char_span[1])
                for kept in selected
            )
            if not overlaps:
                selected.append(cand)
        return sorted(selected, key=lambda c: c.char_span[0])

    def extract(
        self,
        text: str,
        labels: tuple[str, ...] | None = None,
        threshold: float | None = None,
        max_words_per_chunk: int = 220,
    ) -> list[ExtractedEntity]:
        cleaned = text.strip()
        if not cleaned:
            return []

        active_labels = labels or self.labels
        active_threshold = self.threshold if threshold is None else threshold
        words = self._split_words(cleaned)
        if not words:
            return []

        all_entities: list[ExtractedEntity] = []
        for start in range(0, len(words), max_words_per_chunk):
            chunk_words = words[start : start + max_words_per_chunk]
            all_entities.extend(
                self._infer_chunk(cleaned, chunk_words, active_labels, active_threshold)
            )
        return self._greedy_dedup(all_entities)
