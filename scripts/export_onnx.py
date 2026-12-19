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
    ) -> torch.Tensor:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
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


def export_deberta_absa() -> dict[str, Any]:
    out_dir = MODELS_DIR / "deberta-v3-absa"
    out_dir.mkdir(parents=True, exist_ok=True)
    int8_path = out_dir / "model_int8.onnx"

    print(f"[3/3] Exporting & quantizing {ABSA_REPO} -> {int8_path} ...")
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
        torch.onnx.export(
            wrapper,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch"},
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
    meta["repo_id"] = ABSA_REPO
    meta["id2label"] = id2label
    meta["path"] = int8_path.as_posix()
    print(f"      Done: {meta['size_mb']} MB | inputs={meta['inputs']} | labels={id2label}")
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
