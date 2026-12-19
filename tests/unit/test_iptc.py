import time
from pathlib import Path

import numpy as np
import pytest

from media_intel.enrichment.iptc import DEFAULT_TAXONOMY_PATH, IptcClassifier
from media_intel.enrichment.onnx_loader import get_onnx_models

MODELS_MANIFEST = Path("models/manifest.json")


@pytest.mark.skipif(
    not (MODELS_MANIFEST.exists() and DEFAULT_TAXONOMY_PATH.exists()),
    reason="ONNX models or IPTC taxonomy not present",
)
def test_iptc_embedding_unit_norm_latency_and_topic_relevance() -> None:
    bundle = get_onnx_models()
    clf = IptcClassifier.from_bundle(bundle)

    assert len(clf.topics) >= 100
    assert clf.topic_matrix.shape == (len(clf.topics), 384)

    clf.classify_article("Warmup headline", "Warmup body text for ONNX cache.")

    samples = [
        (
            "Federal Reserve cuts interest rates as inflation cools",
            "Central bankers lowered the benchmark rate by 25 basis points amid easing CPI.",
            {"economy", "business", "finance", "monetary", "macro", "market", "bank"},
        ),
        (
            "NASA James Webb space telescope images distant galaxy cluster",
            "Astronomers observed deep-space infrared starlight and orbital physics spectra.",
            {"science", "astronomy", "space", "technology", "research"},
        ),
        (
            "Ceasefire talks stall as artillery clashes intensify along border",
            "Military officials reported heavy shelling and troop movements despite mediation.",
            {"conflict", "war", "peace", "armed", "defence", "defense", "military"},
        ),
    ]

    for title, body, expected_keywords in samples:
        t0 = time.perf_counter()
        vec, topics = clf.classify_article(title, body, top_k=3)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert len(vec) == 384
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
        assert len(topics) == 3
        assert topics[0]["score"] >= topics[1]["score"] >= topics[2]["score"]
        assert elapsed_ms < 100.0, f"BGE-small exceeded 100ms SLA: {elapsed_ms:.1f}ms"

        joined_labels = " ".join(t["label"].lower() for t in topics)
        assert any(kw in joined_labels for kw in expected_keywords), (
            f"None of {expected_keywords} found in top-3 IPTC labels: {topics}"
        )
