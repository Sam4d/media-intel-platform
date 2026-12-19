from pathlib import Path

import pytest

from media_intel.enrichment.iptc import BgeEmbedder
from media_intel.enrichment.linker import WikidataEntityLinker
from media_intel.enrichment.onnx_loader import get_onnx_models
from media_intel.intelligence.pullthrough import PullThroughMatcher
from media_intel.intelligence.relevance import RelevanceScorer

MODELS_MANIFEST = Path("models/manifest.json")


def test_relevance_8pt_ranks_headline_primary_above_passing_footnote() -> None:
    scorer = RelevanceScorer.from_yaml()
    title = "Airbus surges on record A350 deliveries"
    body = (
        "Airbus reported booming quarterly deliveries across Europe today. "
        + ("Analysts reviewed regional aviation traffic and fuel contracts. " * 8)
        + "A brief footnote also mentioned Boeing."
    )
    full_text = f"{title}\n\n{body}"

    mentions = [
        {"wikidata_qid": "Q67", "char_span": [0, 6]},  # Airbus in headline
        {"wikidata_qid": "Q67", "char_span": [len(title) + 2, len(title) + 8]},  # Airbus in lead
        {"wikidata_qid": "Q67", "char_span": [len(title) + 20, len(title) + 26]},  # Airbus extra
        {
            "wikidata_qid": "Q66",
            "char_span": [full_text.index("Boeing"), full_text.index("Boeing") + 6],
        },
    ]

    scores = scorer.score_article_entities(title, body, mentions)
    assert 1 <= scores["Q67"] <= 8
    assert 1 <= scores["Q66"] <= 8
    assert scores["Q67"] >= 7, f"Primary headline entity should score 7-8, got {scores['Q67']}"
    assert scores["Q66"] <= 2, f"Passing footnote entity should score 1-2, got {scores['Q66']}"


@pytest.mark.skipif(not MODELS_MANIFEST.exists(), reason="Local ONNX models not exported")
def test_pullthrough_matches_brand_key_message_and_rejects_unrelated_text() -> None:
    bundle = get_onnx_models()
    embedder = BgeEmbedder(bundle.bge_small)
    linker = WikidataEntityLinker.from_yaml(embedder)
    matcher = PullThroughMatcher(embedder, linker.specs, threshold=0.62)

    # Strong match for Apple privacy & AI key messages (Q312)
    title = "Apple highlights on-device privacy for Apple Intelligence"
    body = (
        "Apple emphasized strict on-device user data protection while bringing private "
        "generative AI features to iPhone and Mac devices across its ecosystem."
    )
    res = matcher.match_article(title, body, {"Q312"})
    assert res["Q312"] is not None
    assert res["Q312"]["matched"] is True
    matched_ids = {m["message_id"] for m in res["Q312"]["matches"]}
    assert "apple_privacy" in matched_ids or "apple_ai" in matched_ids

    # Unrelated topic should NOT match Apple's PR key messages
    unrelated = matcher.match_article(
        "Apple opens a new retail store entrance in downtown Milan",
        "Architects designed a glass fountain plaza outside the downtown building.",
        {"Q312"},
    )
    assert unrelated["Q312"] is None
