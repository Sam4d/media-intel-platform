# Media Intel Platform - Operations Runbook (v1.0.0)

## 1. Service Map
- `aisense-api` (`127.0.0.1:8000`): FastAPI REST endpoints, Analyst Workbench (`GET /`), OpenAPI (`GET /docs`), and Prometheus metrics (`GET /metrics`).
- `aisense-enrichment-worker`: Consumes `stream:clean_articles`, runs ONNX CPU inference (`BGE-small`, `GLiNER`, `DeBERTa-v3`), and persists vectors, IPTC topics, entities, sentiment, 8-pt relevance, and pull-through flags.
- `aisense-ollama` (`127.0.0.1:11434`): CPU Ollama server hosting `qwen2.5:3b` with `OLLAMA_KEEP_ALIVE=5m`.
- `media-intel-postgres` (`127.0.0.1:5432`): PostgreSQL 16 with `pgvector` HNSW and `tsvector` GIN indexes.
- `media-intel-redis` (`127.0.0.1:6379`): Redis 7 hosting `stream:raw_articles`, `stream:clean_articles`, `stream:dlq`, consumer groups, and 48h SimHash deduplication keys.

## 2. Standard Verification Commands
```bash
docker compose ps
curl -sf [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
curl -sf [http://127.0.0.1:8000/metrics](http://127.0.0.1:8000/metrics) | grep -E '^media_intel_'
uv run ruff check src tests scripts
uv run pytest -v
```

## 3. Recovery Commands
```bash
# Inspect and replay Redis Dead Letter Queue
uv run python -m media_intel.ops.replay replay-dlq --dry-run --limit 50
uv run python -m media_intel.ops.replay replay-dlq --limit 50 --delete

# Preview and reset enrichment_failed PostgreSQL rows
uv run python -m media_intel.ops.replay retry-failed --dry-run --limit 100
uv run python -m media_intel.ops.replay retry-failed --limit 100

# Trigger manual Sentinel crisis detection scan
uv run python -m media_intel.intelligence.sentinel --window-hours 1 --baseline-days 7
```

## 4. Security and Alerting Environment Variables
- `MEDIA_INTEL_API_KEY`: Enables `X-API-Key` header enforcement on `POST /intelligence/inbrief`.
- `INBRIEF_RATE_LIMIT_PER_MIN`: Sliding-window request limit per key or client IP (default `12`).
- `ALERT_WEBHOOK_URL`, `ALERT_SLACK_WEBHOOK_URL`, `ALERT_SMTP_HOST`: Outbound alert and daily digest channels for `AlertNotifier`.
