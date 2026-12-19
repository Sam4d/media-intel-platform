import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

# Hard guard: GTX 960 (sm_52) is display-only; force CPU execution
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("ORT_PROVIDERS", "CPUExecutionProvider")

import onnxruntime as ort
import structlog
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from media_intel.config import settings

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class LoadedOnnxModel:
    name: str
    model_path: Path
    session: ort.InferenceSession
    tokenizer: PreTrainedTokenizerBase
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class OnnxModelBundle:
    manifest_id: str
    bge_small: LoadedOnnxModel
    gliner: LoadedOnnxModel
    deberta_absa: LoadedOnnxModel
    absa_id2label: dict[int, str]


def _build_session_options(intra_threads: int, inter_threads: int) -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = inter_threads
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_cpu_mem_arena = True
    return opts


def _load_session(
    model_path: Path,
    opts: ort.SessionOptions,
    providers: list[str],
) -> ort.InferenceSession:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing ONNX model at {model_path}. Run `scripts/export_onnx.py` first."
        )
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)


def load_onnx_models(
    models_dir: Path | str | None = None,
    intra_threads: int | None = None,
    inter_threads: int | None = None,
) -> OnnxModelBundle:
    """Load BGE-small, GLiNER, and DeBERTa-v3 ABSA INT8 ONNX sessions once for CPU execution."""
    base_dir = Path(models_dir or settings.models_dir)
    manifest_path = base_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `scripts/export_onnx.py` to export INT8 models."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_id = str(manifest["model_manifest_id"])

    n_intra = intra_threads or settings.ort_intra_op_threads
    n_inter = inter_threads or settings.ort_inter_op_threads
    providers = [p.strip() for p in settings.ort_providers.split(",") if p.strip()]
    if not providers:
        providers = ["CPUExecutionProvider"]

    t0 = time.perf_counter()
    opts = _build_session_options(n_intra, n_inter)

    # 1. BGE-small
    bge_dir = base_dir / "bge-small-en-v1.5"
    bge_path = bge_dir / "model_int8.onnx"
    bge_sess = _load_session(bge_path, opts, providers)
    bge_tok = AutoTokenizer.from_pretrained(str(bge_dir), local_files_only=True)
    bge_model = LoadedOnnxModel(
        name="bge_small",
        model_path=bge_path,
        session=bge_sess,
        tokenizer=bge_tok,
        input_names=tuple(i.name for i in bge_sess.get_inputs()),
        output_names=tuple(o.name for o in bge_sess.get_outputs()),
        metadata=manifest["models"]["bge_small"],
    )

    # 2. GLiNER
    gliner_dir = base_dir / "gliner-small-v2.1"
    gliner_path = gliner_dir / "model_int8.onnx"
    gliner_sess = _load_session(gliner_path, opts, providers)
    gliner_tok = AutoTokenizer.from_pretrained(str(gliner_dir), local_files_only=True)
    gliner_model = LoadedOnnxModel(
        name="gliner",
        model_path=gliner_path,
        session=gliner_sess,
        tokenizer=gliner_tok,
        input_names=tuple(i.name for i in gliner_sess.get_inputs()),
        output_names=tuple(o.name for o in gliner_sess.get_outputs()),
        metadata=manifest["models"]["gliner"],
    )

    # 3. DeBERTa-v3 ABSA
    absa_dir = base_dir / "deberta-v3-absa"
    absa_path = absa_dir / "model_int8.onnx"
    absa_sess = _load_session(absa_path, opts, providers)
    absa_tok = AutoTokenizer.from_pretrained(str(absa_dir), use_fast=False, local_files_only=True)
    raw_labels = json.loads((absa_dir / "label_map.json").read_text(encoding="utf-8"))
    absa_id2label = {int(k): str(v) for k, v in raw_labels.items()}
    absa_model = LoadedOnnxModel(
        name="deberta_absa",
        model_path=absa_path,
        session=absa_sess,
        tokenizer=absa_tok,
        input_names=tuple(i.name for i in absa_sess.get_inputs()),
        output_names=tuple(o.name for o in absa_sess.get_outputs()),
        metadata=manifest["models"]["deberta_absa"],
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    logger.info(
        "onnx_models_loaded",
        manifest_id=manifest_id,
        providers=providers,
        intra_threads=n_intra,
        inter_threads=n_inter,
        load_ms=elapsed_ms,
    )
    return OnnxModelBundle(
        manifest_id=manifest_id,
        bge_small=bge_model,
        gliner=gliner_model,
        deberta_absa=absa_model,
        absa_id2label=absa_id2label,
    )


@lru_cache(maxsize=1)
def get_onnx_models() -> OnnxModelBundle:
    """Process-wide singleton loader for worker startup."""
    return load_onnx_models()
