# Media Intel Platform

Ten outlets can publish the same wire story. Counting every copy can make a routine announcement look like a surge in coverage. This Python pipeline groups repeated stories, identifies who appears in them and lets analysts trace a briefing back to its sources.

![Collect → Compare → Investigate](docs/workflow.svg)

## Run locally

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/), a Python package manager. These two checks run without Docker or model downloads.

```bash
git clone https://github.com/Sam4d/media-intel-platform.git
cd media-intel-platform
uv sync --group dev
uv run pytest -q tests/unit/test_dedup.py -k 'normalization or short_alert'
```

Expect two passing tests. The first checks that campaign tags disappear while article IDs survive. The second checks that very short alerts skip the text comparison.

## How it works

- The [collector](src/media_intel/ingestion/collector.py) keeps raw articles for replay. A queue in Redis lets processing continue independently of feed downloads.
- The [duplicate checker](src/media_intel/ingestion/dedup.py) compares normalized links and uses **SimHash**, a short fingerprint that stays similar when only a few words change.
- The [enrichment worker](src/media_intel/enrichment/worker.py) runs language models on a CPU. It records people, organizations and the tone of coverage toward each one. An article can praise one company and criticize another.
- [Search and briefings](src/media_intel/api/intelligence.py) use PostgreSQL and pgvector. A vector is a list of numbers representing meaning, so a search can find related wording even without an exact keyword match.

## Start the workbench

Use Docker Compose v2 on Linux. The first run downloads model weights and exports them to ONNX, a format that runs on the CPU. Allow time and disk space for PyTorch and the models.

```bash
uv run --with torch --with onnx python scripts/export_onnx.py
docker compose up -d --wait postgres redis
uv run alembic upgrade head
docker compose up -d --build ollama api enrichment-worker
docker compose exec ollama ollama pull qwen2.5:3b
docker compose up -d --build collector ingestion-worker
curl -fsS http://127.0.0.1:8000/health
```

Open the [workbench](http://127.0.0.1:8000/) or [API explorer](http://127.0.0.1:8000/docs). Allow the workers to ingest articles before searching. Use `docker compose logs -f collector ingestion-worker enrichment-worker` to follow progress.

## Verify and stop

```bash
uv run pytest -q
docker compose down
```

[Feed settings](configs/feeds.yaml) · [Relevance weights](configs/relevance_weights.yaml) · [Operations and recovery](docs/RUNBOOK.md) · [Example article](docs/project1_pipeline/outputs/sample_clean_article.json)
