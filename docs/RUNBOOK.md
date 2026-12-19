# Media Intel Platform — Operations Runbook

## Core Stack
- **API & Workbench UI:** FastAPI (`src/media_intel/api/app.py`), serving `/` (Analyst Workbench), `/health`, `/stats`, `/metrics`, `/articles/hybrid-search`, `/entities`, `/intelligence/inbrief`, `/sentinel/*`, and `/ops/*`.
- **Storage & Streams:** PostgreSQL (`pgvector` HNSW + GIN `tsvector`) and Redis Streams (`stream:raw_articles`, `stream:clean_articles`, `stream:dlq`).
- **Local Inference:** ONNX Runtime CPU (`BGE-small`, `GLiNER`, `DeBERTa-v3` ABSA) + CPU-only Ollama (`qwen2.5:3b`, `OLLAMA_KEEP_ALIVE=5m`).

## Day-2 Commands
- **Run test suite & lint:**
  `uv run ruff check src tests scripts && uv run pytest -v`
- **Replay DLQ (dry-run first):**
  `uv run python -m media_intel.ops.replay replay-dlq --dry-run --limit 50`
- **Reset failed enrichments:**
  `uv run python -m media_intel.ops.replay retry-failed --dry-run --limit 100`
- **Sentinel scan:**
  `uv run python -m media_intel.intelligence.sentinel --window-hours 1 --baseline-days 7`

## Hardening Environment Variables
- `MEDIA_INTEL_API_KEY`: When set, requires matching `X-API-Key` header on `POST /intelligence/inbrief`.
- `INBRIEF_RATE_LIMIT_PER_MIN`: Sliding-window request cap per key/IP (default `12`).
