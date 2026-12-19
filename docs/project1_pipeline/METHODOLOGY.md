# Project 1 Methodology: Local-First Media Ingestion & Data Engineering Pipeline

## 1. Problem Statement & Architecture Choice

Global news feeds are noisy, inconsistent, and fragile: RSS feeds mix HTML navigation boilerplate into summaries, omit timezone offsets, repeat identical wire stories across dozens of outlets, and occasionally serve malformed XML or rate-limit requests.

Rather than deploying a heavy cloud stack (Kafka, Airflow, managed databases), this pipeline is engineered **local-first** on a single Ubuntu workstation (Intel i3-8100, 16 GB RAM, 480 GB SSD) using **Docker Compose**, **PostgreSQL 16 (`pgvector`)**, **Redis 7 Streams**, **FastStream**, and **FastAPI** at **$0/month recurring cloud cost** and **under 3 GB capped RAM**.

---

## 2. Step-by-Step Article Lifecycle

1. **Discovery (`media_intel.ingestion.collector`):**
   - Polls **32 multilingual RSS/Atom feeds** (22 English, 10 French) concurrently every 5 minutes via `httpx.AsyncClient` (strict 10s timeout, 3 retries with exponential backoff) and **2 GDELT 2.0 DOC API queries** every 15 minutes.
   - Each source is isolated: a rate-limited or offline feed logs a structured `structlog` warning and never blocks the remaining feeds.
   - HTTP `ETag` and `Last-Modified` headers are cached in Redis. Unchanged feeds return **`304 Not Modified`** and are skipped immediately without parsing.

2. **Immutable Raw Archiving (`media_intel.ingestion.vault`):**
   - Before any transformation, 100% of fetched payloads are written verbatim in UTF-8 to `./data/raw_vault/YYYY/MM/DD/<source_id>/<timestamp>_<uuid>.<xml|json>`.
   - This S3-style date-partitioned layout guarantees full replayability via `scripts/replay_vault.py` without re-hitting external publishers and makes future cloud sync a single `rclone sync` command.
   - Only a lightweight `RawArticleEvent` pointer (file path + metadata) is published to Redis Stream `stream:raw_articles`.

3. **Cleaning & UTC Normalization (`media_intel.ingestion.cleaner`):**
   - The ingestion worker reads the raw payload from disk and strips HTML navigation, scripts, and boilerplate using **`trafilatura`** while preserving UTF-8 accents (`é, à, ç`).
   - All publication timestamps are standardized to **UTC ISO-8601**. If an entry omits a timezone offset, the cleaner applies that source's mandatory `default_tz` from `configs/feeds.yaml` before converting to UTC, eliminating negative freshness lag.
   - Every output record is validated through the strict Pydantic v2 contract `CleanArticleEvent` (`schema_version="1.0"`).

4. **Two-Stage Deduplication (`media_intel.ingestion.dedup`):**
   - **Stage 1 — Exact URL Deduplication:** Strips tracking parameters (`utm_*`, `fbclid`, `gclid`, etc.), lowercases hostnames, removes trailing slashes, computes a **SHA-256 `url_hash`**, and enforces uniqueness via PostgreSQL `INSERT ... ON CONFLICT (url_hash) DO NOTHING`.
   - **Stage 2 — Syndicated Near-Duplicate Detection:** Computes a signed 64-bit **SimHash** fingerprint over article body tokens and checks Hamming distance (`<= 6` bits) against a rolling **48-hour Redis Sorted Set** (`dedup:simhash:48h`).
   - **25-Word Short-Alert Guard:** Breaking alerts shorter than 25 words bypass SimHash (`simhash=None`) and rely solely on exact URL matching so concise headlines never falsely collide.

5. **Resilient Persistence, Handoff & Quarantine (`media_intel.ingestion.worker`):**
   - Cleaned, unique articles are upserted into PostgreSQL (`status='pending_enrichment'`, automatic `tsvector` GIN search index, reserved `VECTOR(384)` slot) and published to **`stream:clean_articles`** for Project 2.
   - **Dead-Letter Queue (`stream:dlq`):** Malformed XML/JSON or Pydantic validation failures retry 3 times, then write the raw file pointer and full traceback to `stream:dlq` and `XACK` so poison pills never stall the pipeline.
   - **PostgreSQL Outage Backoff:** Database connection errors pause `XACK` and enter exponential backoff (`1s -> 2s -> 4s -> ... -> 30s`) until Postgres returns, guaranteeing zero data loss.
   - **Crash Recovery (`XAUTOCLAIM`):** On startup (and periodically while idle), the worker reclaims unacknowledged entries stuck in the Redis Pending Entries List (PEL) after a `SIGKILL` or power loss.

---

## 3. Measured Benchmarks & Failure-Recovery Results

All results below were captured live on the running 5-container Docker Compose stack (raw logs archived in `docs/project1_pipeline/outputs/`):

| Metric / Drill | Roadmap Target | Measured Result | Status |
|---|---|---|---|
| Live RSS poll cycle (32 feeds) | < 4.0 s | **2.17 s** (Cycle 1), **1.23 s** w/ 304 cache hits (Cycle 2) | Pass |
| End-to-end article throughput | < 800 ms / article | **4.86 ms / article** (1,760 items in 8.55 s) | Pass |
| Two-stage deduplication | Catch exact & wire dupes | **906 unique** kept; **463 exact + 391 SimHash** dropped | Pass |
| Historical vault replay (`replay_vault.py`) | 0 duplicate rows | **58 files** replayed in **0.04 s**, **0** duplicates | Pass |
| 500-item traffic burst | Push < 2 s, < 400 MB RAM, 0 OOM | Pushed in **0.14 s**, drained in **45 s**, **81.5 MiB** RAM, 0 OOM | Pass |
| 30 s PostgreSQL outage drill | Backoff, 0 data loss | `/health` -> `503`, backed off `1s..16s`, recovered in **2 s** | Pass |
| Worker `SIGKILL` crash drill | `XAUTOCLAIM` recovers PEL | Reclaimed **2 orphaned PEL entries** on restart, 0 duplicates | Pass |
| Total 5-container memory footprint | < 3.0 GB RAM | **~248 MiB active** (2.88 GiB hard cap) | Pass |
| Automated test suite | All pass + clean `ruff` | **26 / 26 pytest passed**, 0 lint errors | Pass |

---

## 4. Key Trade-Offs & Known Limitations

- **RSS Summary Depth:** Many publishers only include 1–3 paragraph teasers in public RSS feeds rather than full article HTML. By design, the collector never bypasses paywalls or scrapes blocked pages; body length reflects publicly syndicated content.
- **GDELT Public API Rate Limits (`429`):** GDELT's free DOC API occasionally throttles bursts with HTTP 429 or empty responses. We tuned spacing (`6s`) and retries (`max_retries=2`) so GDELT failures stay cleanly isolated from RSS polling.
- **Redis SimHash Linear Scan Window:** Checking Hamming distance iterates over fingerprints inside the rolling 48-hour Sorted Set. At local news ingestion scale (a few thousand unique articles per 48 hours), this runs in sub-millisecond time; scaling to millions of articles per day would warrant LSH bucketing.
- **Host File Ownership:** Containerized `collector` and `worker` services run with `user: "${UID:-1000}:${GID:-1000}"` so archived files in `./data/raw_vault/` remain directly editable and cleanable by the host user without `sudo`.

---

## 5. Verification Artifacts

- `outputs/sample_clean_article.json` — Sanitized English & French cleaned rows from PostgreSQL (`articles`)
- `outputs/etag_304_cache_log.txt` — Live RSS poll showing Redis `304 Not Modified` cache hits
- `outputs/dlq_poison_pill_trace.json` — Quarantined malformed XML traceback in `stream:dlq` after 3 retries
- `outputs/replay_vault_log.txt` — Filtered `--date` and `--source` replay proving zero duplicate inserts
- `outputs/failure_recovery_drills.txt` — Live logs from the 500-item burst, 30s Postgres outage, and `SIGKILL` recovery drills
