from pathlib import Path

import pytest

from media_intel.enrichment.iptc import BgeEmbedder
from media_intel.enrichment.onnx_loader import get_onnx_models
from media_intel.intelligence.grounding import GroundingVerifier
from tests.eval.golden_cases import build_golden_grounding_case

MODELS_MANIFEST = Path("models/manifest.json")


@pytest.mark.skipif(not MODELS_MANIFEST.exists(), reason="Local ONNX models not exported")
def test_golden_grounding_harness_meets_precision_gate() -> None:
    sources, case = build_golden_grounding_case()
    verifier = GroundingVerifier(BgeEmbedder(get_onnx_models().bge_small))
    verified = verifier.verify_claims(case.claims, sources)

    actual = [c.status for c in verified]
    assert actual == case.expected_statuses
    matches = sum(1 for a, e in zip(actual, case.expected_statuses, strict=True) if a == e)
    precision = matches / len(case.expected_statuses)
    assert precision >= 0.75
