import time
from pathlib import Path

import pytest

from media_intel.enrichment.absa import DebertaAbsaScorer
from media_intel.enrichment.onnx_loader import get_onnx_models

MODELS_MANIFEST = Path("models/manifest.json")


@pytest.mark.skipif(not MODELS_MANIFEST.exists(), reason="Local ONNX models not exported")
def test_absa_comparative_rival_headline_produces_opposite_polarities() -> None:
    bundle = get_onnx_models()
    scorer = DebertaAbsaScorer.from_bundle(bundle)

    # Warmup
    scorer.score_mention("Apple shares rose strongly today.", "Apple", (0, 5))

    headlines = [
        (
            "Airbus surges on record profits as Boeing stumbles over safety delays.",
            "Airbus",
            "Boeing",
        ),
        (
            "Brand A surges to record highs as Rival B stumbles on weak sales.",
            "Brand A",
            "Rival B",
        ),
    ]

    for headline, winner, loser in headlines:
        w_start = headline.index(winner)
        l_start = headline.index(loser)

        t0 = time.perf_counter()
        w_res = scorer.score_mention(headline, winner, (w_start, w_start + len(winner)))
        w_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        l_res = scorer.score_mention(headline, loser, (l_start, l_start + len(loser)))
        l_ms = (time.perf_counter() - t1) * 1000

        assert w_ms < 350.0, f"ABSA winner exceeded 350ms SLA: {w_ms:.1f}ms"
        assert l_ms < 350.0, f"ABSA loser exceeded 350ms SLA: {l_ms:.1f}ms"
        assert w_res.sentiment_label == "positive", f"Expected positive for {winner}: {w_res}"
        assert l_res.sentiment_label == "negative", f"Expected negative for {loser}: {l_res}"
        assert w_res.sentiment_score >= 0.20
        assert l_res.sentiment_score <= -0.20

    # Truly neutral news must remain neutral
    neutral_text = "Boeing scheduled its annual shareholder meeting for Tuesday in Chicago."
    n_res = scorer.score_mention(neutral_text, "Boeing", (0, 6))
    assert n_res.sentiment_label == "neutral", f"Expected neutral: {n_res}"
