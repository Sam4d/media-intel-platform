import re
from dataclasses import dataclass

import numpy as np

from media_intel.enrichment.onnx_loader import LoadedOnnxModel, OnnxModelBundle

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
CLAUSE_SPLIT_RE = re.compile(
    r"(?:,\s*|\s+)(?:as|while|whereas|but|yet|although|though|however)\s+|;\s*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AbsaResult:
    sentiment_label: str
    sentiment_score: float
    confidence: float
    probabilities: dict[str, float]
    window_text: str


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def extract_entity_window(
    text: str,
    char_span: tuple[int, int],
    max_chars: int = 240,
) -> str:
    """Extract a clause-aware local window around char_span to isolate entity sentiment."""
    start, end = char_span
    start = max(0, min(start, len(text)))
    end = max(start, min(end, len(text)))

    # 1. Find the sentence containing the mention
    sent_start, sent_end = 0, len(text)
    cursor = 0
    for match in SENTENCE_SPLIT_RE.finditer(text):
        if cursor <= start < match.start():
            sent_start, sent_end = cursor, match.start()
            break
        cursor = match.end()
    else:
        sent_start, sent_end = cursor, len(text)

    sentence = text[sent_start:sent_end]
    rel_start = start - sent_start
    rel_end = end - sent_start

    # 2. Split comparative clauses inside the sentence so rival clauses do not bleed sentiment
    clause_start, clause_end = 0, len(sentence)
    c_cursor = 0
    for match in CLAUSE_SPLIT_RE.finditer(sentence):
        if c_cursor <= rel_start < match.start():
            clause_start, clause_end = c_cursor, match.start()
            break
        c_cursor = match.end()
    else:
        clause_start, clause_end = c_cursor, len(sentence)

    clause = sentence[clause_start:clause_end].strip()
    if len(clause.split()) >= 3 and rel_start >= clause_start and rel_end <= clause_end:
        window = clause
    else:
        window = sentence.strip()

    if len(window) <= max_chars:
        return window or text[max(0, start - 100) : min(len(text), end + 100)].strip()

    half = max_chars // 2
    w_start = max(0, start - half)
    w_end = min(len(text), end + half)
    return text[w_start:w_end].strip()


class DebertaAbsaScorer:
    """ONNX Runtime INT8 Aspect-Based Sentiment Analysis scorer (DeBERTa-v3)."""

    def __init__(
        self,
        absa_model: LoadedOnnxModel,
        id2label: dict[int, str],
        max_length: int = 256,
    ) -> None:
        self._model = absa_model
        self.id2label = {int(k): str(v).lower() for k, v in id2label.items()}
        self._max_length = max_length

    @classmethod
    def from_bundle(cls, bundle: OnnxModelBundle) -> "DebertaAbsaScorer":
        return cls(bundle.deberta_absa, bundle.absa_id2label)

    def score_mention(
        self,
        text: str,
        surface_text: str,
        char_span: tuple[int, int],
    ) -> AbsaResult:
        window = extract_entity_window(text, char_span)
        enc = self._model.tokenizer(
            window,
            surface_text,
            return_tensors="np",
            truncation=True,
            max_length=self._max_length,
        )
        ort_inputs = {k: enc[k].astype(np.int64) for k in self._model.input_names}
        (logits,) = self._model.session.run(None, ort_inputs)
        probs = _softmax(logits[0].astype(np.float32))

        prob_map = {
            self.id2label[idx]: round(float(probs[idx]), 4)
            for idx in range(len(probs))
        }
        best_idx = int(np.argmax(probs))
        label = self.id2label[best_idx]
        confidence = float(probs[best_idx])

        pos_p = prob_map.get("positive", 0.0)
        neg_p = prob_map.get("negative", 0.0)
        neu_p = prob_map.get("neutral", 0.0)
        score = round(pos_p - neg_p, 4)

        # When neutral is below 0.75 and polarity gap is decisive (>=0.25), surface the direction
        if label == "neutral" and neu_p < 0.75 and abs(score) >= 0.25:
            label = "positive" if score > 0 else "negative"
            confidence = pos_p if score > 0 else neg_p

        return AbsaResult(
            sentiment_label=label,
            sentiment_score=score,
            confidence=round(confidence, 4),
            probabilities=prob_map,
            window_text=window,
        )
