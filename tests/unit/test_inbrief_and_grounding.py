from pathlib import Path

import pytest

from media_intel.enrichment.iptc import BgeEmbedder
from media_intel.enrichment.onnx_loader import get_onnx_models
from media_intel.intelligence.grounding import GroundingVerifier, SourceArticle
from media_intel.intelligence.inbrief import InBriefGenerator

MODELS_MANIFEST = Path("models/manifest.json")


class _StubOllama:
    model = "qwen2.5:3b-stub"

    def __init__(self, response_text: str) -> None:
        self._text = response_text

    async def generate(self, prompt: str, system: str | None = None) -> str:
        assert "[1]" in prompt
        return self._text


def _sample_sources() -> list[SourceArticle]:
    return [
        SourceArticle(
            index=1,
            article_id=101,
            title="Airbus delivers 766 commercial aircraft in strong annual finish",
            body=(
                "Airbus delivered 766 commercial jets this year as European assembly lines "
                "expanded A320 and A350 output by 11%."
            ),
            source_domain="reuters.example",
            url="https://reuters.example/airbus-766",
            published_at="2026-12-19T12:00:00+00:00",
        ),
        SourceArticle(
            index=2,
            article_id=102,
            title="Boeing slows 737 production amid FAA safety audit",
            body=(
                "Boeing slowed 737 MAX output in Seattle while federal inspectors reviewed "
                "factory quality controls and fuselage suppliers."
            ),
            source_domain="ap.example",
            url="https://ap.example/boeing-faa",
            published_at="2026-12-19T13:00:00+00:00",
        ),
    ]


@pytest.mark.skipif(not MODELS_MANIFEST.exists(), reason="Local ONNX models not exported")
def test_grounding_verifier_separates_supported_from_hallucinated_claims() -> None:
    bundle = get_onnx_models()
    verifier = GroundingVerifier(BgeEmbedder(bundle.bge_small))
    sources = _sample_sources()

    claims = [
        "Airbus delivered 766 commercial jets as A320 and A350 output rose 11%. [1]",
        "Airbus delivered 950 commercial jets and doubled profits to $12 billion. [1]",
        "Boeing did not slow 737 MAX output during the FAA audit. [2]",
        "Aviation fuel prices dropped globally last quarter.",
    ]

    verified = verifier.verify_claims(claims, sources)
    assert len(verified) == 4
    assert verified[0].status == "supported"
    assert verified[1].status == "unsupported"
    assert "ungrounded_numbers" in verified[1].reason
    assert verified[2].status == "unsupported"
    assert verified[2].reason == "negation_polarity_mismatch"
    assert verified[3].status == "unsupported"
    assert verified[3].reason == "missing_citation"


@pytest.mark.skipif(not MODELS_MANIFEST.exists(), reason="Local ONNX models not exported")
async def test_inbrief_generator_scores_grounded_executive_summary() -> None:
    bundle = get_onnx_models()
    stub_response = (
        "- Airbus delivered 766 commercial jets as European assembly lines "
        "expanded output by 11% [1]\n"
        "- Boeing slowed 737 MAX production in Seattle during an FAA safety audit [2]\n"
    )
    gen = InBriefGenerator(
        embedder=BgeEmbedder(bundle.bge_small),
        ollama=_StubOllama(stub_response),  # type: ignore[arg-type]
    )
    report = await gen.generate_from_sources("Aerospace production update", _sample_sources())
    assert len(report.claims) == 2
    assert all(c.status == "supported" for c in report.claims)
    assert report.grounding_score == 1.0
