from pathlib import Path

import numpy as np
import pytest

from media_intel.enrichment.onnx_loader import load_onnx_models

MODELS_MANIFEST = Path("models/manifest.json")


@pytest.mark.skipif(not MODELS_MANIFEST.exists(), reason="Local ONNX models not exported")
def test_load_all_three_onnx_sessions_and_smoke_infer() -> None:
    bundle = load_onnx_models()

    assert bundle.manifest_id.startswith("onnx-int8-")
    assert bundle.bge_small.session.get_providers() == ["CPUExecutionProvider"]
    assert bundle.gliner.session.get_providers() == ["CPUExecutionProvider"]
    assert bundle.deberta_absa.session.get_providers() == ["CPUExecutionProvider"]

    # Smoke test BGE-small -> 384-dim embedding
    enc = bundle.bge_small.tokenizer(
        "European central banks hold interest rates steady.",
        return_tensors="np",
        truncation=True,
        max_length=128,
    )
    bge_inputs = {k: enc[k].astype(np.int64) for k in bundle.bge_small.input_names}
    (hidden,) = bundle.bge_small.session.run(None, bge_inputs)
    assert hidden.shape[0] == 1
    assert hidden.shape[2] == 384

    # Smoke test DeBERTa-v3 ABSA -> 3 sentiment logits (Negative / Neutral / Positive)
    absa_enc = bundle.deberta_absa.tokenizer(
        "Brand A surges in quarterly earnings as Rival B stumbles.",
        "Brand A",
        return_tensors="np",
        truncation=True,
        max_length=128,
    )
    absa_inputs = {k: absa_enc[k].astype(np.int64) for k in bundle.deberta_absa.input_names}
    (logits,) = bundle.deberta_absa.session.run(None, absa_inputs)
    assert logits.shape == (1, 3)
    assert bundle.absa_id2label[int(np.argmax(logits[0]))].lower() == "positive"
