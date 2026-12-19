import hashlib
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Enforce CPU-only execution (GTX 960 sm_52 is unsupported by PyTorch 2.8+ / CUDA 12.8+)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ORT_PROVIDERS"] = "CPUExecutionProvider"

import onnx
import onnxruntime as ort
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

MODELS_DIR = Path("models")
BGE_REPO = "BAAI/bge-small-en-v1.5"
GLINER_ONNX_REPO = "onnx-community/gliner_small-v2.1"
ABSA_REPO = "yangheng/deberta-v3-base-absa-v1.1"


class BgeOnnxWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        return out.last_hidden_state


class AbsaOnnxWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        return out.logits


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_onnx(path: Path) -> dict[str, Any]:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return {
        "inputs": [i.name for i in sess.get_inputs()],
        "outputs": [o.name for o in sess.get_outputs()],
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(path),
    }


def export_bge_small() -> dict[str, Any]:
    out_dir = MODELS_DIR / "bge-small-en-v1.5"
    out_dir.mkdir(parents=True, exist_ok=True)
    int8_path = out_dir / "model_int8.onnx"

    print(f"[1/3] Exporting & quantizing {BGE_REPO} -> {int8_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(BGE_REPO)
    tokenizer.save_pretrained(out_dir)

    base_model = AutoModel.from_pretrained(BGE_REPO, attn_implementation="eager")
    base_model.eval()
    wrapper = BgeOnnxWrapper(base_model).eval()

    dummy = tokenizer("Sample news headline for ONNX export.", return_tensors="pt")
    with tempfile.TemporaryDirectory() as td, torch.no_grad():
        fp32_path = Path(td) / "model_fp32.onnx"
        torch.onnx.export(
            wrapper,
            (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "token_type_ids": {0: "batch", 1: "seq"},
                "last_hidden_state": {0: "batch", 1: "seq"},
            },
            opset_version=14,
            do_constant_folding=True,
            dynamo=False,
        )
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )

    meta = inspect_onnx(int8_path)
    meta["repo_id"] = BGE_REPO
    meta["path"] = int8_path.as_posix()
    print(f"      Done: {meta['size_mb']} MB | inputs={meta['inputs']}")
    return meta


def download_gliner_int8() -> dict[str, Any]:
    out_dir = MODELS_DIR / "gliner-small-v2.1"
    out_dir.mkdir(parents=True, exist_ok=True)
    int8_path = out_dir / "model_int8.onnx"

    print(f"[2/3] Fetching INT8 ONNX {GLINER_ONNX_REPO} -> {int8_path} ...")
    repo_files = set(list_repo_files(GLINER_ONNX_REPO))

    onnx_candidates = [
        "onnx/model_int8.onnx",
        "onnx/model_quantized.onnx",
        "model_int8.onnx",
        "model_quantized.onnx",
    ]
    chosen_onnx = next((f for f in onnx_candidates if f in repo_files), None)
    if chosen_onnx is None:
        raise RuntimeError(f"No INT8 ONNX file found in {GLINER_ONNX_REPO}: {sorted(repo_files)}")

    downloaded = Path(hf_hub_download(repo_id=GLINER_ONNX_REPO, filename=chosen_onnx))
    shutil.copy2(downloaded, int8_path)

    for fname in (
        "config.json",
        "gliner_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "spm.model",
        "added_tokens.json",
    ):
        if fname in repo_files:
            src = Path(hf_hub_download(repo_id=GLINER_ONNX_REPO, filename=fname))
            shutil.copy2(src, out_dir / fname)

    meta = inspect_onnx(int8_path)
    meta["repo_id"] = GLINER_ONNX_REPO
    meta["source_file"] = chosen_onnx
    meta["path"] = int8_path.as_posix()
    print(f"      Done: {meta['size_mb']} MB | inputs={meta['inputs']}")
    return meta


def _max_absa_drift(
    pt_model: torch.nn.Module,
    tokenizer: Any,
    onnx_path: Path,
) -> float:
    import numpy as np

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    probes = [
        ("Airbus surges on record A350 deliveries", "Airbus"),
        ("Boeing stumbles over FAA delays", "Boeing"),
        ("Boeing scheduled its annual shareholder meeting for Tuesday in Chicago.", "Boeing"),
    ]
    max_diff = 0.0
    for sent, aspect in probes:
        pt_in = tokenizer(sent, aspect, return_tensors="pt")
        with torch.no_grad():
            pt_probs = torch.softmax(pt_model(**pt_in).logits[0], dim=-1).numpy()
        np_in = tokenizer(sent, aspect, return_tensors="np")
        ort_in = {k: np_in[k].astype(np.int64) for k in in_names}
        (ort_logits,) = sess.run(None, ort_in)
        shifted = ort_logits[0] - np.max(ort_logits[0])
        ort_probs = np.exp(shifted) / np.sum(np.exp(shifted))
        max_diff = max(max_diff, float(np.max(np.abs(pt_probs - ort_probs))))
    return max_diff


def export_deberta_absa() -> dict[str, Any]:
    from onnxruntime.quantization.shape_inference import quant_pre_process

    out_dir = MODELS_DIR / "deberta-v3-absa"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "model_int8.onnx"

    print(f"[3/3] Exporting & verifying {ABSA_REPO} -> {final_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(ABSA_REPO, use_fast=False)
    tokenizer.save_pretrained(out_dir)

    base_model = AutoModelForSequenceClassification.from_pretrained(ABSA_REPO)
    base_model.eval()
    wrapper = AbsaOnnxWrapper(base_model).eval()

    id2label = {str(k): str(v) for k, v in base_model.config.id2label.items()}
    (out_dir / "label_map.json").write_text(json.dumps(id2label, indent=2), encoding="utf-8")

    dummy = tokenizer(
        "Brand A surges in quarterly earnings as Rival B stumbles.",
        "Brand A",
        return_tensors="pt",
    )
    with tempfile.TemporaryDirectory() as td, torch.no_grad():
        fp32_path = Path(td) / "model_fp32.onnx"
        prep_path = Path(td) / "model_prep.onnx"
        cand_int8_path = Path(td) / "model_cand_int8.onnx"

        torch.onnx.export(
            wrapper,
            (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask", "token_type_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "token_type_ids": {0: "batch", 1: "seq"},
                "logits": {0: "batch"},
            },
            opset_version=14,
            do_constant_folding=True,
            dynamo=False,
        )

        fp32_drift = _max_absa_drift(base_model, tokenizer, fp32_path)
        print(f"      FP32 ONNX max prob drift vs PyTorch: {fp32_drift:.5f}")

        # Try preprocessed selective INT8 (FFN only); fall back to FP32 if DeBERTa-v3 drifts
        quant_mode = "fp32_fallback"
        try:
            quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
            proto = onnx.load(str(prep_path))
            exclude = [
                n.name
                for n in proto.graph.node
                if any(
                    tok in n.name.lower()
                    for tok in ("attention", "rel_", "pooler", "classifier", "embeddings")
                )
            ]
            quantize_dynamic(
                model_input=str(prep_path),
                model_output=str(cand_int8_path),
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
                nodes_to_exclude=exclude,
            )
            int8_drift = _max_absa_drift(base_model, tokenizer, cand_int8_path)
            print(f"      Selective INT8 max prob drift vs PyTorch: {int8_drift:.5f}")
            if int8_drift <= 0.08:
                shutil.copy2(cand_int8_path, final_path)
                quant_mode = "selective_uint8"
            else:
                shutil.copy2(fp32_path, final_path)
        except Exception as exc:
            print(f"      INT8 quantization skipped ({exc}); using verified FP32 ONNX.")
            shutil.copy2(fp32_path, final_path)

    meta = inspect_onnx(final_path)
    meta["repo_id"] = ABSA_REPO
    meta["id2label"] = id2label
    meta["quant_mode"] = quant_mode
    meta["path"] = final_path.as_posix()
    print(f"      Done ({quant_mode}): {meta['size_mb']} MB | labels={id2label}")
    return meta


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    models_meta = {
        "bge_small": export_bge_small(),
        "gliner": download_gliner_int8(),
        "deberta_absa": export_deberta_absa(),
    }
    digest_src = "|".join(f"{k}:{v['sha256']}" for k, v in sorted(models_meta.items()))
    manifest_id = f"onnx-int8-{hashlib.sha256(digest_src.encode()).hexdigest()[:12]}"

    manifest = {
        "model_manifest_id": manifest_id,
        "generated_at": datetime.now(UTC).isoformat(),
        "ort_provider": "CPUExecutionProvider",
        "models": models_meta,
    }
    manifest_path = MODELS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nExport complete! Manifest saved to {manifest_path} (id={manifest_id})")


if __name__ == "__main__":
    main()
