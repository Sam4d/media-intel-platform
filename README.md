# Local-First Media Intelligence Platform (Ingestion Engine)

Asynchronous, local-first news ingestion pipeline backed by PostgreSQL 16 (`pgvector`), Redis 7 Streams, FastStream, and FastAPI—memory-capped under 3 GB RAM.

## Architecture

1. **Collector (`media_intel.ingestion.collector`):** Polls 32 multilingual RSS feeds (5 min) and GDELT 2.0 queries (15 min) with Redis ETag/304 caching, archives raw XML/JSON to `./data/raw_vault/YYYY/MM/DD/<source_id>/`, and publishes `RawArticleEvent` pointers to `stream:raw_articles`.
2. **Ingestion Worker (`media_intel.ingestion.worker`):** Consumes `stream:raw_articles` via Redis Consumer Groups (`XAUTOCLAIM` crash recovery), extracts clean UTF-8 text via `trafilatura`, normalizes dates to UTC, applies two-stage deduplication (SHA-256 canonical URL + 64-bit SimHash 48h window with a 25-word short-alert guard), upserts idempotently to PostgreSQL (`status='pending_enrichment'`), publishes to `stream:clean_articles`, and quarantines poison payloads to `stream:dlq`.
3. **API (`media_intel.api.app`):** Exposes `/health`, `/stats`, and full-text `/articles/search` on `http://127.0.0.1:8000`.

## Quick Commands

~~~bash
make up       # Build and start all 5 services (Postgres, Redis, Collector, Worker, API)
make health   # Check Postgres & Redis health via FastAPI
make stats    # View article counts, stream lengths, PEL lag, and DLQ count
make logs     # Tail collector, worker, and API logs
make replay   # Re-queue all archived raw_vault payloads without external HTTP calls
make test     # Run unit and integration test suite
make lint     # Run ruff linter
~~~
