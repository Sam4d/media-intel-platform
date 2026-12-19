import time
from pathlib import Path

import pytest

from media_intel.enrichment.linker import WikidataEntityLinker
from media_intel.enrichment.ner import ExtractedEntity, GlinerExtractor
from media_intel.enrichment.onnx_loader import get_onnx_models

MODELS_MANIFEST = Path("models/manifest.json")


@pytest.mark.skipif(not MODELS_MANIFEST.exists(), reason="Local ONNX models not exported")
def test_gliner_extracts_org_and_person_within_latency_sla() -> None:
    bundle = get_onnx_models()
    ner = GlinerExtractor.from_bundle(bundle)

    # Warmup
    ner.extract("Airbus CEO announced new deliveries in Toulouse.")

    text = (
        "Apple CEO Tim Cook met with Microsoft chief Satya Nadella in Seattle "
        "to discuss enterprise AI chips from NVIDIA."
    )
    t0 = time.perf_counter()
    entities = ner.extract(text)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert elapsed_ms < 600.0, f"GLiNER exceeded 600ms SLA: {elapsed_ms:.1f}ms"
    surfaces = {e.surface_text for e in entities}
    assert {"Apple", "Tim Cook", "Microsoft", "Satya Nadella", "NVIDIA"} <= surfaces
    for ent in entities:
        start, end = ent.char_span
        assert text[start:end] == ent.surface_text


@pytest.mark.skipif(not MODELS_MANIFEST.exists(), reason="Local ONNX models not exported")
def test_wikidata_linker_disambiguates_apple_shell_and_delta() -> None:
    bundle = get_onnx_models()
    linker = WikidataEntityLinker.from_bundle(bundle)

    # True positives (corporate contexts)
    corp_cases = [
        (
            "Apple reported record iPhone sales and Mac revenue in quarterly earnings.",
            "Apple",
            "Q312",
        ),
        (
            "Shell signed a major offshore liquefied natural gas supply deal in Europe.",
            "Shell",
            "Q154950",
        ),
        (
            "Delta cancelled 40 commercial passenger flights out of Atlanta airport today.",
            "Delta",
            "Q188920",
        ),
    ]
    for text, surface, expected_qid in corp_cases:
        idx = text.index(surface)
        fake_mention = ExtractedEntity(
            surface_text=surface,
            char_span=(idx, idx + len(surface)),
            entity_type="organization",
            score=0.9,
        )
        linked = linker.link_mentions(text, [fake_mention])
        assert len(linked) == 1, f"Expected {surface} to link in corporate context: {text}"
        assert linked[0].wikidata_qid == expected_qid

    # False positives (non-corporate contexts must be rejected!)
    non_corp_cases = [
        ("Grandma baked a warm apple pie with cinnamon from the orchard harvest.", "apple"),
        ("Tourists collected a pink sea shell along the sandy Mediterranean beach.", "shell"),
        ("Farmers irrigated rice fields across the fertile Nile river delta.", "delta"),
    ]
    for text, surface in non_corp_cases:
        idx = text.index(surface)
        fake_mention = ExtractedEntity(
            surface_text=surface,
            char_span=(idx, idx + len(surface)),
            entity_type="organization",
            score=0.6,
        )
        linked = linker.link_mentions(text, [fake_mention])
        assert linked == [], f"Ambiguous non-corporate '{surface}' should NOT link: {linked}"
