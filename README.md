# Local-First Media Intelligence Platform (Project 1: Ingestion Engine)

[![Release](https://img.shields.io/badge/release-v1.0.0--ingestion-blue)](#release--milestones)
[![Tests](https://img.shields.io/badge/tests-26%20passed-brightgreen)](#what-we-tested--proved)
[![Memory](https://img.shields.io/badge/RAM-~250%20MiB%20active%20(%3C3%20GB%20cap)-informational)](#hardware--memory-budget)
[![Cost](https://img.shields.io/badge/cloud%20cost-$0%2Fmonth-success)](#the-problem)

An unattended, local-first news ingestion pipeline built for a single Ubuntu workstation. It collects **32 English and French RSS feeds + GDELT 2.0**, saves every raw payload to disk for replay, extracts clean UTF-8 text, drops exact and near-duplicate stories, quarantines broken feeds, and stores searchable articles in **PostgreSQL 16 (`pgvector`)** + **Redis 7 Streams**.

> **Project 1 -> Project 2 Handoff:** Clean rows land in PostgreSQL with `status='pending_enrichment'` and publish to `stream:clean_articles`, so **Project 2 (Embeddings & Semantic Search)** plugs straight in without touching ingestion code.

---

## The Problem

News pipelines usually fail in three boring, expensive ways:
1. **Messy feeds & timezones:** RSS payloads bundle ads/navigation HTML, drop accents (`é, à, ç`), or omit timezones—causing broken timestamps and bad sorting.
2. **Duplicate noise:** Tracking links (`utm_*`, `fbclid`) and wire syndication repeat the same story across outlets.
3. **Fragile crashes & cloud bills:** One bad XML feed or database hiccup can stall a scraper, while managed Kafka/DB stacks burn money and RAM.

---

## Architecture

![Project 1 Architecture](docs/project1_pipeline/architecture.png)

| Component | What It Does in Plain English | RAM Cap | Live Usage |
| :--- | :--- | :---: | :---: |
| **Collector** | Polls 32 RSS feeds (5m) & GDELT (15m) with Redis `304` caching | 200 MiB | ~53 MiB |
| **Raw Vault** | Saves raw XML/JSON to `data/raw_vault/YYYY/MM/DD/<source>/` | Disk | Replayable |
| **Redis 7 Streams** | Buffers `stream:raw_articles`, `stream:clean_articles`, `stream:dlq` | 640 MiB | ~6 MiB |
| **Ingestion Worker** | Cleans HTML (`trafilatura`), deduplicates, upserts, recovers crashes | 384 MiB | ~80 MiB |
| **PostgreSQL 16** | Stores articles, `tsvector` GIN search, and reserved `VECTOR(384)` | 1.5 GiB | ~30 MiB |
| **FastAPI** | Serves `/health`, `/stats`, and `/articles/search` | 192 MiB | ~84 MiB |

---

## Real Outputs (From Live Run)

### 1. Live `/stats` Snapshot
~~~json
{
  "articles": {
    "total": 957,
    "by_language": { "en": 691, "fr": 266 },
    "by_status": { "pending_enrichment": 957 }
  },
  "streams": {
    "raw_articles": 852,
    "clean_articles": 960,
    "dlq": 0,
    "pel_pending": 0
  }
}
~~~

### 2. Full-Text Search (`GET /articles/search?q=Ukraine&limit=2`)
~~~json
{
  "query": "Ukraine",
  "count": 2,
  "items": [
    {
      "id": 386,
      "title": "Foreign fighters in the Russia-Ukraine war: Colombian soldiers train in Ukraine",
      "source_id": "france24_en",
      "language": "en",
      "status": "pending_enrichment",
      "published_at": "2026-12-19T11:10:31+00:00",
      "rank": 0.0827
    }
  ]
}
~~~

### 3. Two-Stage Deduplication & Replay Proof
- **First drain of 58 live RSS files:** `906` unique articles kept, `463` exact URL duplicates skipped, `391` SimHash near-duplicates skipped, `0` DLQ errors (`4.86 ms/article`).
- **Replay of all 58 files (`replay_vault.py`):** `0` new duplicate rows inserted.
- **Short-alert guard:** Stories under **25 words** skip SimHash so brief breaking alerts do not falsely collide.

---

## What We Tested & Proved

- **500-item burst:** Pushed in `0.14s`, drained with `0` OOM kills (`81.5 MiB / 384 MiB`), `0` duplicate rows.
- **30s PostgreSQL outage:** `/health` returned `503 degraded`, worker backed off (`1s -> 16s`) without dropping `XACK`, and auto-recovered in `2s` after restart.
- **Worker `SIGKILL` crash:** `XAUTOCLAIM` reclaimed orphaned `PEL` entries on startup (`pel_reclaimed_on_startup count=2`).
- **Poison-pill XML:** Quarantined to `stream:dlq` after 3 retries with full traceback.

---

## Quick Start

~~~bash
make up       # Start Postgres, Redis, Collector, Worker, and API
make health   # Check DB + Redis status
make stats    # View article counts and stream lag
make replay   # Re-queue archived raw_vault files (no HTTP calls)
make test     # Run all 26 unit & integration tests
~~~

---

## Connecting to Project 2 (Upcoming)

Project 2 (**AI Enrichment & Semantic Search**) will sit right on top of this stack without changing ingestion:
1. **Consume** `stream:clean_articles` (or query `WHERE status = 'pending_enrichment'`).
2. **Generate** local 384-dim embeddings and write them into the already-migrated `articles.embedding VECTOR(384)` column.
3. **Add** semantic + hybrid ranking on top of `/articles/search`, then flip rows to `status = 'enriched'`.

---

## Deep-Dive Docs & Proof Files

- [Engineering Methodology & Trade-Offs](docs/project1_pipeline/METHODOLOGY.md)
- [7-Slide Architecture Deck (PDF)](docs/project1_pipeline/presentation.pdf)
- [Sanitized Outputs & Drill Logs](docs/project1_pipeline/outputs/)

## Release & Milestones

- `v0.1.0-foundation` — Docker Compose, Pydantic v2 schemas, Alembic `articles` migration
- `v0.1.5-collector` — 32 RSS + GDELT pollers, Raw Vault, `304` ETag cache
- `v0.2.0-pipeline` — `trafilatura` cleaner, UTC normalization, dedup, `XAUTOCLAIM`, `stream:dlq`
- `v1.0.0-ingestion` — FastAPI observability/search API, UID/GID fix, docs & drill proofs
