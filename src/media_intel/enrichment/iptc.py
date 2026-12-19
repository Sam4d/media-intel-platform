import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from media_intel.enrichment.onnx_loader import LoadedOnnxModel, OnnxModelBundle

logger = structlog.get_logger(__name__)

DEFAULT_TAXONOMY_PATH = Path("data/iptc/mediatopics.json")
DEFAULT_EMBEDDINGS_PATH = Path("data/iptc/mediatopic_embeddings.npz")


@dataclass(frozen=True)
class IptcTopicMatch:
    code: str
    label: str
    level: int
    parent_code: str | None
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "label": self.label,
            "level": self.level,
            "parent_code": self.parent_code,
            "score": round(self.score, 4),
        }


class BgeEmbedder:
    """CPU ONNX INT8 embedder for BAAI/bge-small-en-v1.5 (384-dim, CLS pooling, L2-normalized)."""

    def __init__(self, bge_model: LoadedOnnxModel, max_length: int = 256) -> None:
        self._model = bge_model
        self._max_length = max_length

    def embed_batch(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = [t.strip() or "empty" for t in texts[start : start + batch_size]]
            enc = self._model.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self._max_length,
                return_tensors="np",
            )
            ort_inputs = {k: enc[k].astype(np.int64) for k in self._model.input_names}
            (last_hidden,) = self._model.session.run(None, ort_inputs)
            cls_vecs = last_hidden[:, 0, :].astype(np.float32)
            norms = np.linalg.norm(cls_vecs, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            chunks.append(cls_vecs / norms)

        return np.vstack(chunks)

    def embed_text(self, text: str) -> np.ndarray:
        return self.embed_batch([text], batch_size=1)[0]


class IptcClassifier:
    """Zero-shot IPTC Level-1 & Level-2 media topic classifier via BGE-small cosine similarity."""

    def __init__(
        self,
        embedder: BgeEmbedder,
        manifest_id: str,
        taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    ) -> None:
        if not taxonomy_path.exists():
            raise FileNotFoundError(
                f"Missing IPTC taxonomy at {taxonomy_path}. Run `scripts/fetch_iptc_taxonomy.py`."
            )

        self.embedder = embedder
        self.manifest_id = manifest_id
        self.taxonomy_path = taxonomy_path
        self.embeddings_path = embeddings_path

        doc = json.loads(taxonomy_path.read_text(encoding="utf-8"))
        self.topics: list[dict[str, Any]] = doc["topics"]
        self.topic_matrix: np.ndarray = self._load_or_build_topic_matrix()

    @classmethod
    def from_bundle(
        cls,
        bundle: OnnxModelBundle,
        taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
        embeddings_path: Path = DEFAULT_EMBEDDINGS_PATH,
    ) -> "IptcClassifier":
        embedder = BgeEmbedder(bundle.bge_small)
        return cls(
            embedder=embedder,
            manifest_id=bundle.manifest_id,
            taxonomy_path=taxonomy_path,
            embeddings_path=embeddings_path,
        )

    def _load_or_build_topic_matrix(self) -> np.ndarray:
        expected_codes = [t["code"] for t in self.topics]
        if self.embeddings_path.exists():
            cached = np.load(self.embeddings_path, allow_pickle=False)
            cached_manifest = str(cached["manifest_id"].item())
            cached_codes = cached["codes"].tolist()
            if cached_manifest == self.manifest_id and cached_codes == expected_codes:
                return cached["embeddings"].astype(np.float32)

        texts = [t["embedding_text"] for t in self.topics]
        matrix = self.embedder.embed_batch(texts, batch_size=32)
        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.embeddings_path,
            manifest_id=np.array(self.manifest_id),
            codes=np.array(expected_codes),
            embeddings=matrix,
        )
        logger.info(
            "iptc_topic_embeddings_computed",
            topics=len(expected_codes),
            manifest_id=self.manifest_id,
            path=self.embeddings_path.as_posix(),
        )
        return matrix

    def classify_embedding(
        self,
        article_vec: np.ndarray,
        top_k: int = 3,
    ) -> list[IptcTopicMatch]:
        scores = self.topic_matrix @ article_vec.astype(np.float32)
        top_indices = np.argsort(scores)[::-1][:top_k]
        matches: list[IptcTopicMatch] = []
        for idx in top_indices:
            topic = self.topics[int(idx)]
            matches.append(
                IptcTopicMatch(
                    code=topic["code"],
                    label=topic["label"],
                    level=int(topic["level"]),
                    parent_code=topic.get("parent_code"),
                    score=float(scores[int(idx)]),
                )
            )
        return matches

    def classify_article(
        self,
        title: str,
        body: str,
        top_k: int = 3,
    ) -> tuple[list[float], list[dict[str, Any]]]:
        """Generate a 384-dim L2-normalized embedding and top-K IPTC media topics."""
        combined = f"{title.strip()}\n\n{body.strip()[:1500]}".strip()
        vec = self.embedder.embed_text(combined)
        matches = self.classify_embedding(vec, top_k=top_k)
        return vec.tolist(), [m.to_dict() for m in matches]
