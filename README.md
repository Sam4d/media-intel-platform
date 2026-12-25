<p align="center">
  <img src="docs/assets/swiss-header.svg" width="100%" alt="Media Intel Platform v1.0.0 Header" />
</p>

# Media Intel Platform

A self-hosted news pipeline for analysts tracking companies and events. It collects articles from RSS and GDELT, filters syndicated copies, and runs NLP models on a CPU to identify who appears in each story and how the coverage describes them.

For example, if ten outlets republish the same wire story, an analyst needs to distinguish that repetition from ten independent reports. The pipeline checks for duplicates before measuring coverage trends and generating briefings.

[Explore the architecture](#02-system-architecture) · [Run locally](#06-quickstart-and-running-the-full-stack) · [Open the workbench guide](#07-api-reference-and-analyst-workbench)

## Table of Contents

1. [What This Software Is](#01-what-this-software-is)
2. [System Architecture](#02-system-architecture)
3. [What Every Module and File Does](#03-what-every-module-and-file-does)
4. [Complete Tech Stack, Frameworks, and Extensions](#04-complete-tech-stack-frameworks-and-extensions)
5. [Methodology, Weights, and LLM Architecture](#05-methodology-weights-and-llm-architecture)
6. [Quickstart and Running the Full Stack](#06-quickstart-and-running-the-full-stack)
7. [API Reference and Analyst Workbench](#07-api-reference-and-analyst-workbench)
8. [How to Edit and Extend Every Part of the Platform](#08-how-to-edit-and-extend-every-part-of-the-platform)
9. [Day-2 Operations, Backfills, and Recovery](#09-day-2-operations-backfills-and-recovery)
10. [Complex Troubleshooting Guide](#10-complex-troubleshooting-guide)

---

## 01. What This Software Is

**Media Intel Platform** is a self-hosted media monitoring, brand analytics, executive briefing, and crisis detection platform built to run entirely on modest CPU hardware (validated on a 4-core Intel Core i3-8100 without a discrete GPU or paid external AI APIs).

In plain terms, the platform performs four jobs end to end:

1. **Collects and cleans the news:** Polls RSS feeds and GDELT global news endpoints, strips HTML clutter, normalizes links and timestamps, archives raw copies on disk, and filters out syndicated reposts.
2. **Reads and scores each article locally:** Uses three compact ONNX machine learning models on the CPU to classify topics, recognize companies and people, link ambiguous names (like Apple the tech firm vs. an apple orchard) to Wikidata IDs, score sentiment per entity, rate how central each brand is to the story, and measure whether official PR talking points appeared in the coverage.
3. **Searches by both exact words and meaning:** Combines a classic inverted word index (the core lookup structure search engines use to map words directly to document IDs) with a dense vector index in PostgreSQL so analysts find exact tickers and paraphrased coverage in one query.
4. **Drafts fact-checked briefings and watches for crises:** Runs a local 3-billion-parameter language model (`qwen2.5:3b` via Ollama) to write cited executive bullet points, checks every generated bullet against the source articles to flag unsupported claims, and monitors rolling statistical spikes across news domains to trigger crisis alerts.

---

## 02. System Architecture

<p align="center">
  <img src="docs/assets/swiss-architecture.svg" width="100%" alt="End-to-End System Topology" />
</p>

### Why the Pipeline Uses Streams Instead of Direct HTTP Calls

Fetching news feeds, running neural networks on a 4-core CPU, and serving an interactive dashboard happen at very different speeds. Redis Streams (`stream:raw_articles`, `stream:clean_articles`, and `stream:dlq`) decouple these stages:

- If 500 breaking articles arrive in ten seconds, the collector writes them to Redis immediately without blocking or running out of RAM.
- Workers pull articles at a controlled pace using Redis consumer groups.
- If a worker container crashes mid-article, the unacknowledged message stays in the Redis Pending Entries List (PEL) and is automatically reclaimed via `XAUTOCLAIM`.
- If an article payload is corrupted beyond repair, it moves to the Dead Letter Queue (`stream:dlq`) instead of crashing the worker loop.

---

## 03. What Every Module and File Does

```text
media-intel-platform/
├── configs/                                 # YAML/JSON registries for RSS feeds, tracked entities, and brand messages
├── data/
│   ├── iptc/                                # IPTC Media Topics taxonomy definitions and precomputed labels
│   └── raw_vault/                           # Immutable YYYY/MM/DD raw payload archive for deterministic replay
├── docs/
│   ├── assets/                              # Swiss-grid SVG architecture and methodology diagrams
│   └── RUNBOOK.md                           # Operator quick-reference manual
├── models/                                  # Local ONNX model graphs, tokenizers, and manifest.json checksums
├── scripts/                                 # Model export, seed, and operational helper scripts
├── src/media_intel/
│   ├── config.py                            # Central Pydantic settings loaded from environment variables and .env
│   ├── streams.py                           # Canonical Redis Stream constants (raw, clean, dlq)
│   ├── ingestion/
│   │   ├── rss_poller.py                    # Async RSS collector with ETag / If-Modified-Since (HTTP 304) caching
│   │   ├── gdelt.py                         # GDELT Doc API JSON collector with 429 backoff and MIME validation
│   │   ├── vault.py                         # Writes date-partitioned UTF-8 raw snapshots to data/raw_vault
│   │   ├── replay_vault.py                  # Replays historical raw_vault files back into Redis by date or source
│   │   ├── cleaner.py                       # Strips HTML, normalizes UTF-8, and enforces timezone-aware UTC dates
│   │   ├── dedup.py                         # URL canonicalization, SHA-256 hashing, and 48h Redis SimHash dedup
│   │   └── worker.py                        # Consumer-group worker with XAUTOCLAIM recovery and DLQ routing
│   ├── enrichment/
│   │   ├── onnx_loader.py                   # Singleton ONNX Runtime CPU session loader with thread caps
│   │   ├── iptc.py                          # BGE-small 384-d unit-norm embedder and IPTC topic classifier
│   │   ├── ner.py                           # GLiNER entity extractor + context-aware Wikidata QID linker
│   │   ├── absa.py                          # DeBERTa-v3 aspect-based sentiment scorer per extracted entity
│   │   ├── relevance.py                     # 8-point structural relevance scorer (headline, lead, density, slots)
│   │   ├── pullthrough.py                   # Semantic + lexical matcher for PR key-message adoption
│   │   └── worker.py                        # Consumes clean articles, runs ONNX pipeline, persists enriched rows
│   ├── storage/
│   │   ├── db.py                            # Async SQLAlchemy engine and session factory
│   │   ├── models.py                        # ORM tables: Article (tsvector + pgvector), EntityMention, SentinelAlert
│   │   └── repositories.py                  # Idempotent upserts on url_hash and analytical query helpers
│   ├── intelligence/
│   │   ├── inbrief.py                       # Hybrid retrieval context builder + Ollama qwen2.5:3b RAG client
│   │   ├── grounding.py                     # GroundingVerifier (citation, numeric, negation, and BGE cosine checks)
│   │   └── sentinel.py                      # Rolling Z-score crisis detector with multi-domain and cooldown guards
│   ├── ops/
│   │   ├── notifier.py                      # Webhook, Slack, and SMTP alert dispatcher + daily InBrief digest builder
│   │   └── replay.py                        # CLI and async helpers to inspect/replay DLQ and retry failed enrichments
│   ├── api/
│   │   ├── app.py                           # FastAPI application entrypoint and router registration
│   │   ├── intelligence.py                  # Hybrid RRF search, entity analytics, InBrief RAG, and Sentinel routes
│   │   ├── metrics.py                       # Prometheus GET /metrics and /ops/* administrative endpoints
│   │   ├── security.py                      # Optional X-API-Key authentication and sliding-window rate limiter
│   │   └── ui.py                            # Mounts the same-origin Analyst Workbench at GET /
│   └── ui/
│       └── index.html                       # Dark-mode Analyst Workbench (Tailwind CSS + modular vanilla JS)
├── tests/
│   ├── eval/golden_cases.py                 # Golden RAG grounding benchmark fixtures
│   ├── unit/                                # Fast isolated tests for scorers, dedup, schemas, security, and ONNX
│   └── integration/                         # Live Postgres, pgvector, Redis Streams, FastAPI, and UI contract tests
├── Dockerfile                               # Multi-stage Python 3.11 slim image built with uv and non-root appuser
└── docker-compose.yml                       # Supervised services: postgres, redis, ollama, api, workers, scheduler
```

---

## 04. Complete Tech Stack, Frameworks, and Extensions

Every library, database extension, runtime, and tool used in the repository is listed below with its specific role.

### Core Language and Packaging
| Technology | Role in Platform |
| --- | --- |
| **Python 3.11** | Primary application language across collectors, workers, ML inference, and API. |
| **uv** | Fast deterministic dependency resolver, virtual environment manager, and lockfile runner (`uv.lock`). |
| **Pydantic v2 + pydantic-settings** | Strict data contracts, UTC timestamp validation, SHA-256 hash validation, and environment configuration. |

### Web API, HTTP, and User Interface
| Technology | Role in Platform |
| --- | --- |
| **FastAPI** | Async REST framework serving intelligence routes, Prometheus metrics, ops endpoints, OpenAPI docs, and the UI. |
| **Uvicorn** | High-concurrency ASGI HTTP server running the FastAPI application. |
| **httpx** | Async HTTP client for RSS polling, GDELT requests, Ollama generation calls, webhook dispatch, and ASGI test transports. |
| **Tailwind CSS (CDN) + Vanilla JS** | Zero-build single-page Analyst Workbench served directly from FastAPI (`GET /`) without Node.js build bloat. |

### Database, Search Indexes, and Streaming
| Technology | Role in Platform |
| --- | --- |
| **PostgreSQL 16** | Primary relational system of record for articles, entity mentions, provenance, and crisis alerts. |
| **pgvector (`vector` extension)** | Stores 384-dimensional `BGE-small` embeddings and runs **HNSW** (`vector_cosine_ops`) approximate nearest-neighbor search. |
| **PostgreSQL `tsvector` + `GIN`** | Built-in **Generalized Inverted Index** mapping stemmed words directly to article IDs for fast exact-keyword search. |
| **SQLAlchemy 2.0 (Async) + asyncpg** | Non-blocking PostgreSQL ORM and binary driver (`NullPool` used in workers/CLIs to prevent cross-loop connection leaks). |
| **Redis 7 Alpine + `redis.asyncio`** | Powers Redis Streams (`XADD`, `XREADGROUP`, `XACK`, `XAUTOCLAIM`), consumer groups, DLQ storage, and the 48-hour SimHash cache. |

### Local Machine Learning and LLM Inference
| Technology | Role in Platform |
| --- | --- |
| **ONNX Runtime (`CPUExecutionProvider`)** | Executes quantized/exported transformer graphs on CPU without requiring PyTorch at runtime inside slim containers. |
| **Hugging Face `tokenizers` / `transformers`** | Fast Rust-backed tokenization and model configuration loading for the three ONNX pipelines. |
| **BGE-small (`BAAI/bge-small-en-v1.5` ONNX)** | Generates 384-d unit-normalized vectors used three ways: semantic search, IPTC topic matching, and RAG claim grounding. |
| **GLiNER (ONNX)** | Zero-shot Named Entity Recognition extracting organizations, people, and locations without fixed class limits. |
| **DeBERTa-v3 ABSA (ONNX)** | Aspect-Based Sentiment Analysis evaluating positive, neutral, or negative polarity specifically toward each target entity. |
| **Ollama (`qwen2.5:3b`)** | Local CPU LLM server generating cited executive summaries with controlled memory residency (`OLLAMA_KEEP_ALIVE=5m`). |

### Ingestion, Observability, Containers, and Quality
| Technology | Role in Platform |
| --- | --- |
| **feedparser / HTML cleaners** | Parses RSS/Atom XML feeds and strips raw markup down to clean article prose. |
| **structlog** | Structured key-value logging across workers, collectors, Sentinel scans, and API handlers. |
| **Prometheus Exposition Format (`0.0.4`)** | Plain-text gauge metrics exposed at `GET /metrics` for corpus counts, alerts, stream lengths, and PEL lag. |
| **Docker + Docker Compose** | Multi-stage builds, non-root `appuser`, healthchecks, read-only model/config volume mounts, and `mem_limit` caps. |
| **pytest + pytest-asyncio + anyio** | Runs the 50-test unit, integration, and golden evaluation suite against live Postgres and Redis. |
| **Ruff** | Enforces PEP 8 formatting, line lengths, unused-code checks, and import sorting (`I001`, `E501`, etc.). |

---

## 05. Methodology, Weights, and LLM Architecture

<p align="center">
  <img src="docs/assets/swiss-methodology.svg" width="100%" alt="Methodology, Scoring Weights, and Grounding Gates" />
</p>

### 1. URL + 48-Hour SimHash Deduplication
News wires syndicate the same story across dozens of outlets with minor headline edits. Deduplication happens in two layers:
- **Exact layer:** Strips tracking parameters (`utm_*`, `fbclid`, fragments), normalizes host casing and trailing slashes, and computes a 64-character SHA-256 `url_hash`. PostgreSQL enforces uniqueness on `url_hash` so re-runs stay idempotent.
- **Near-duplicate layer (SimHash):** Hashes text tokens into a 64-bit locality-sensitive fingerprint stored in Redis for 48 hours. If a new article lands within a tiny Hamming distance of a recent story, it is dropped as a syndicated repost.
- **Short-alert guard:** Very short breaking news flashes bypass SimHash so two brief alerts sharing boilerplate phrases ("BREAKING: Regulators announce...") are not mistakenly treated as duplicates.

### 2. Entity Disambiguation and Per-Entity Sentiment (ABSA)
Standard document sentiment fails on comparative news. Consider the headline:
> *"Airbus wins record widebody order as rival carrier grounds jets over engine defects."*

A document-level classifier averages that into "neutral" or "negative", blaming Airbus for a rival's defect. Instead, this platform runs:
1. **GLiNER + Wikidata Linker:** Extracts entity spans and resolves ambiguous surface names (`Apple`, `Shell`, `Delta`) to canonical Wikidata QIDs (`Q312`, `Q154950`, `Q188920`) using surrounding context keywords.
2. **DeBERTa-v3 ABSA:** Evaluates `[CLS] article context [SEP] target entity [SEP]` separately for every detected entity, assigning positive polarity to the winner and negative polarity to the troubled rival on the exact same article.

### 3. The 8-Point Entity Relevance Score (`0.0` to `8.0`)
Mentioning a company once in the final paragraph of a market roundup should not carry the same weight as a dedicated investigative feature. Each `(article, entity)` pair receives a score from `0.0` to `8.0` composed of:
- **Headline slot (`+3.0`):** Entity name or alias appears directly in the article title.
- **Lead / opening slot (`+2.0`):** Entity appears in the opening lead sentences where journalists state the core subject.
- **Frequency saturation (`0.0` to `+2.0`):** Scales with repeated mentions up to a saturation cap so long transcripts cannot game the score indefinitely.
- **Prominence and focus (`0.0` to `+1.0`):** Rewards early first-appearance offset and high share of entity mentions relative to competing entities in the text.

### 4. PR Key-Message Pull-Through
Communications teams track whether press coverage repeats their strategic talking points (for example, *"sustainable aviation fuel partnership"* or *"zero-trust cloud migration"*). The pull-through matcher encodes configured brand key messages with `BGE-small` and checks article passages against both semantic cosine similarity and key-term overlap, recording a boolean pull-through flag and similarity score per mention.

### 5. Hybrid Search: Inverted Index + Vector Index + Reciprocal Rank Fusion (RRF)
Keyword search and vector search have opposite blind spots:
- **GIN Inverted Index (`tsvector`):** Works like a massive back-of-the-book index mapping stemmed words straight to article IDs. Excels at exact proper nouns, flight numbers (`A350`), stock tickers, and regulatory codes, yet misses synonyms.
- **HNSW Vector Index (`pgvector`):** Organizes 384-dimensional `BGE-small` vectors in a navigable small-world graph. Excels at conceptual queries (*"supply chain disruption in European aviation"*), yet can drift on rare acronyms.

Rather than adding raw keyword scores to raw cosine scores (which sit on incompatible numerical scales), `/articles/hybrid-search` combines the two ranked lists using **Reciprocal Rank Fusion**:

```text
RRF_score(article) = 1 / (k + rank_lexical) + 1 / (k + rank_semantic)
```

With smoothing constant `k = 60` (and configurable lexical/semantic candidate pools), articles appearing near the top of **both** exact-word and conceptual rankings rise cleanly to #1, while strong exact-only or concept-only matches remain visible.

### 6. CPU LLM (`qwen2.5:3b`) and the 4-Gate Grounding Verifier
Small local language models run fast on CPU hardware, yet any generative model can overstate numbers or invert a negation if left unchecked. InBrief RAG pairs **Ollama `qwen2.5:3b`** with a deterministic + semantic **Grounding Verifier**:

- **Why `qwen2.5:3b` with `OLLAMA_KEEP_ALIVE=5m`:** Quantized 3B weights fit comfortably in roughly 2.0 to 2.5 GB of system RAM, follow structured bullet-and-citation prompts (`[1]`, `[2]`), and generate executive summaries on an i3-8100 in seconds. Setting `keep_alive=5m` keeps weights warm across back-to-back queries and releases RAM back to Linux after five idle minutes.
- **Post-Generation Verification (`GroundingVerifier`):** Every generated bullet claim is tested independently against the retrieved source articles:
  1. **Citation Gate:** Must contain valid bracketed source references (`[1]`, `[2]`) pointing to actual retrieved articles; uncited rumors are marked `unsupported`.
  2. **Numeric Fidelity Gate:** Extracts numeric tokens, percentages, and dollar figures from the claim and verifies they appear in the cited source text (catching invented numbers like `"$9B profit"` or `"412 jets"`).
  3. **Negation / Polarity Gate:** Detects contradiction flips where the source states *"no fleet grounding occurred"* while a claim asserts *"grounded the fleet"*.
  4. **Semantic Alignment Gate (`BGE-small`):** Computes cosine similarity between the claim vector and cited source sentences to classify each bullet as `supported`, `unverified`, or `unsupported`, returning a transparent `grounding_score` (`0.0` to `1.0`) alongside the summary.

### 7. Sentinel Crisis Detection
Sentinel scans enriched mentions over a rolling active window (default `1 hour`) against a historical baseline (default `7 days`) per Wikidata entity:

```text
Z = (current_window_value - baseline_mean) / max(baseline_std, std_floor)
```

An alert (`volume_spike`, `sentiment_drop`, or `combined_crisis`) triggers only when **all three** guards pass:
1. **Statistical anomaly:** `Z >= 2.5` (configurable threshold).
2. **Multi-domain confirmation:** Covered by **`>= 3` distinct publisher domains**, preventing a single spam blog or broken RSS feed from waking up an analyst.
3. **Cooldown check:** No open/recent alert was already emitted for the same entity within the **2-hour cooldown window**.

---

## 06. Quickstart and Running the Full Stack

### Prerequisites (Ubuntu 22.04 / 24.04+)
- Docker Engine + Docker Compose v2 (`docker compose version`)
- Python 3.11+ and `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- Local ONNX models exported/present under `models/` (verified by `models/manifest.json`)

### 1. Clone and Install Dependencies
```bash
git clone [https://github.com/Sam4d/media-intel-platform.git](https://github.com/Sam4d/media-intel-platform.git)
cd media-intel-platform
uv sync
```

### 2. Configure Environment (Optional Overrides)
Defaults in `src/media_intel/config.py` work out of the box for local development. Key environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql+asyncpg://...` | Async PostgreSQL + pgvector connection string |
| `REDIS_URL` | `redis://127.0.0.1:6379/0` | Redis Streams and SimHash cache endpoint |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local CPU Ollama HTTP server |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Ollama model tag for InBrief RAG generation |
| `OLLAMA_KEEP_ALIVE` | `5m` | How long Ollama holds model weights in RAM after a request |
| `MEDIA_INTEL_API_KEY` | *(unset / disabled)* | When set, requires `X-API-Key` header on `POST /intelligence/inbrief` |
| `INBRIEF_RATE_LIMIT_PER_MIN` | `12` | Sliding-window requests/minute per API key or client IP |
| `ALERT_WEBHOOK_URL` | *(unset)* | Generic JSON webhook target for Sentinel alerts and digests |
| `ALERT_SLACK_WEBHOOK_URL` | *(unset)* | Slack incoming webhook URL |
| `ALERT_SMTP_HOST` | *(unset)* | Optional SMTP server for email alert/digest delivery |

### 3. Start Supervised Services with Docker Compose
```bash
# Start Postgres (pgvector), Redis, Ollama, FastAPI Workbench, and Enrichment Worker
docker compose up -d --build postgres redis ollama api enrichment-worker

# Ensure qwen2.5:3b is pulled inside the Ollama container (first run only)
docker exec -it aisense-ollama ollama pull qwen2.5:3b

# Optional: start continuous ingestion worker and 15-minute Sentinel scheduler
docker compose up -d ingestion-worker sentinel-scheduler
```

### 4. Verify Health, Workbench UI, and Metrics
```bash
curl -sf [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
curl -sf [http://127.0.0.1:8000/metrics](http://127.0.0.1:8000/metrics) | grep -E '^media_intel_'
```
- **Analyst Workbench UI:** `http://127.0.0.1:8000/`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Prometheus Scrape Endpoint:** `http://127.0.0.1:8000/metrics`

---

## 07. API Reference and Analyst Workbench

| Method and Path | Description |
| --- | --- |
| `GET /` | Serves the single-page Analyst Workbench (Hybrid Search, Brand Intelligence, InBrief Studio, Sentinel Command). |
| `GET /health` | Verifies database and service readiness. |
| `GET /stats` | Corpus summary counts across ingestion and enrichment states. |
| `GET /articles/hybrid-search?q=...&limit=20` | Runs lexical (`tsvector` GIN) + semantic (`pgvector` HNSW) retrieval fused via RRF. |
| `GET /entities` | Returns tracked/detected Wikidata entities, mention totals, average 8-point relevance, sentiment split, and pull-through rate. |
| `POST /intelligence/inbrief` | Retrieves top evidence, generates cited executive summary via `qwen2.5:3b`, and runs `GroundingVerifier` per bullet. Guarded by rate limiter and optional `X-API-Key`. |
| `GET /sentinel/alerts` | Lists open and historical crisis alerts with Z-scores, baseline comparisons, and domain counts. |
| `POST /sentinel/scan` | Triggers an on-demand Sentinel anomaly scan across the active rolling window. |
| `GET /metrics` | Prometheus text exposition for article statuses, entity mentions, open alerts, stream lengths, and PEL lag. |
| `POST /ops/dlq/replay` | Inspects or replays entries from `stream:dlq` back into `stream:clean_articles` (supports `dry_run` and `delete_replayed`). |
| `POST /ops/enrichment/retry-failed` | Resets `enrichment_failed` rows in PostgreSQL back to `pending_enrichment` (supports `dry_run`). |

### Sample `POST /intelligence/inbrief` Call
```bash
curl -s -X POST [http://127.0.0.1:8000/intelligence/inbrief](http://127.0.0.1:8000/intelligence/inbrief) \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${MEDIA_INTEL_API_KEY:-}" \
  -d '{
    "query": "aviation supply chain and fleet expansion",
    "limit": 6,
    "max_bullets": 4
  }' | python3 -m json.tool
```

---

## 08. How to Edit and Extend Every Part of the Platform

This codebase is structured so you can modify one layer without breaking upstream or downstream stages. After any code change, run `uv run ruff check src tests scripts && uv run pytest -v`.

### A. Add or Edit News Feeds
1. Open the feed registry in `configs/` (loaded by `src/media_intel/ingestion/`).
2. Add the feed URL, unique `source_id`, polling interval, and default IANA timezone (used when an older RSS feed omits timezone offsets).
3. Test feed parsing and ETag caching:
   ```bash
   uv run pytest tests/unit/test_rss_poller.py tests/unit/test_vault_and_registry.py -v
   ```

### B. Add Tracked Brands, Disambiguation Rules, or PR Talking Points
1. Update the entity/brand configuration in `configs/` or the Wikidata catalog mapping in `src/media_intel/enrichment/`:
   - Add the canonical brand name, **Wikidata QID** (for example `Q66` for Boeing), surface aliases, context keywords (to disambiguate common English words), and a list of **key PR messages** for pull-through tracking.
2. Re-run linker and pull-through unit tests:
   ```bash
   uv run pytest tests/unit/test_ner_and_linker.py tests/unit/test_relevance_and_pullthrough.py -v
   ```

### C. Tune Scoring Weights, Hybrid Search RRF, or Sentinel Thresholds
- **8-Point Relevance Weights:** Edit `src/media_intel/enrichment/relevance.py` to adjust headline, lead, or frequency caps.
- **Hybrid Search RRF Constant (`k`):** Edit the hybrid search query in `src/media_intel/api/intelligence.py` (lowering `k` increases emphasis on #1 top-ranked items; raising `k` blends deeper ranks more evenly).
- **Grounding Strictness:** Edit similarity and numeric/negation checks in `src/media_intel/intelligence/grounding.py`, then validate against `tests/unit/test_golden_eval.py` so precision stays above the golden gate (`>= 0.75`).
- **Sentinel Crisis Sensitivity:** Adjust `z_threshold` (default `2.5`), `min_unique_domains` (default `3`), or `cooldown_hours` (default `2`) in `src/media_intel/intelligence/sentinel.py`.

### D. Swap the Ollama LLM or Re-Export ONNX Models
- **Change the LLM:** Pull any CPU-friendly model in Ollama (for example `ollama pull llama3.2:3b` or `qwen2.5:1.5b`) and set `OLLAMA_MODEL=<tag>`. No Python code edits required.
- **Update an ONNX Model:** Export the new ONNX graph into `models/`, update `models/manifest.json` checksums/paths, and run `uv run pytest tests/unit/test_onnx_loader.py -v` to confirm tensor input/output shapes and latency budgets.

### E. Add a New API Endpoint or Workbench UI Tab
1. Add your Pydantic request/response schema and async FastAPI route in `src/media_intel/api/intelligence.py` (or a new router mounted in `src/media_intel/api/app.py`).
2. Add a corresponding navigation button and panel `<section>` in `src/media_intel/ui/index.html` calling your route with `fetch(...)` (same-origin, no CORS proxy needed).
3. Rebuild the API container so the updated static HTML and Python package are baked in:
   ```bash
   docker compose up -d --build api
   ```

---

## 09. Day-2 Operations, Backfills, and Recovery

### Run Lint, Unit, Integration, and Golden Evaluation Suites
```bash
uv run ruff check src tests scripts
uv run pytest -v
```

### Inspect and Replay the Dead Letter Queue (`stream:dlq`)
Always preview with `--dry-run` before mutating streams:
```bash
# Dry-run inspection of up to 50 dead-lettered messages
uv run python -m media_intel.ops.replay replay-dlq --dry-run --limit 50

# Replay messages back into stream:clean_articles and delete replayed entries from stream:dlq
uv run python -m media_intel.ops.replay replay-dlq --limit 50 --delete
```

### Reset Failed Enrichments and Backfill Pending Articles
```bash
# Preview failed articles in PostgreSQL
uv run python -m media_intel.ops.replay retry-failed --dry-run --limit 100

# Reset status from enrichment_failed back to pending_enrichment
uv run python -m media_intel.ops.replay retry-failed --limit 100
```

### Replay Historical Raw Vault Snapshots
```bash
# Discover and replay archived raw payloads from data/raw_vault for a specific date
uv run python -m media_intel.ingestion.replay_vault --date 2026-12-19
```

### Run Manual Sentinel Crisis Scan
```bash
uv run python -m media_intel.intelligence.sentinel --window-hours 1 --baseline-days 7
```

---

## 10. Complex Troubleshooting Guide

### 1. `Errno 98: address already in use` on Port `8000`
- **Symptom:** Starting `uvicorn` on the host or recreating containers fails to bind `127.0.0.1:8000`, or `/metrics` returns an outdated schema.
- **Root Cause:** An older container (such as legacy `media-intel-api`) or background `uvicorn` process still owns port `8000`.
- **Fix:**
  ```bash
  docker ps --format "table {{.Names}}\t{{.Image}}\t{{.Ports}}"
  ss -tulpn | grep 8000
  # Remove retired legacy containers if present, then rebuild api
  docker rm -f media-intel-api media-intel-worker media-intel-collector 2>/dev/null || true
  docker compose up -d --build api
  ```

### 2. Enrichment Lag (`pending_enrichment` Growing or `media_intel_redis_pel_pending > 0`)
- **Symptom:** Articles exist in PostgreSQL with `status = 'pending_enrichment'`, or `media_intel_redis_pel_pending` stays non-zero in `/metrics`.
- **Root Cause:** `enrichment-worker` stopped, hit its Docker `mem_limit` because thread counts were set too high, or articles were inserted directly into Postgres without a matching `stream:clean_articles` message.
- **Fix:**
  1. Check worker logs and memory usage:
     ```bash
     docker stats --no-stream
     docker compose logs --tail=80 enrichment-worker
     ```
  2. Ensure `ORT_INTRA_OP_THREADS=4` and `ORT_INTER_OP_THREADS=1` so ONNX Runtime does not spawn excess thread pools.
  3. Restart `enrichment-worker` (`docker compose up -d enrichment-worker`); `XAUTOCLAIM` reclaims unacknowledged PEL messages automatically.
  4. If rows exist in Postgres as `pending_enrichment` without stream entries, publish them in bounded batches of 50 to `stream:clean_articles` so CPU load stays smooth.

### 3. `503 Service Unavailable` or Timeouts on `POST /intelligence/inbrief`
- **Symptom:** Hybrid search and analytics work fast, while InBrief generation fails with `503` or times out on the first request.
- **Root Cause:** `aisense-ollama` is stopped, `qwen2.5:3b` has not been pulled yet, or cold-loading weights coincided with heavy CPU backfill.
- **Fix:**
  ```bash
  curl -sf [http://127.0.0.1:11434/api/tags](http://127.0.0.1:11434/api/tags)
  docker exec -it aisense-ollama ollama pull qwen2.5:3b
  ```
  Pause large batch backfills during interactive executive demos on 4-core CPUs, or lower `limit` (e.g. `4` to `6` source articles) and `max_bullets` (`3` to `4`) to shrink prompt prefill latency.

### 4. Unexpected `401 Unauthorized` or `429 Too Many Requests` on InBrief
- **Symptom:** `POST /intelligence/inbrief` rejects requests immediately before calling Ollama.
- **Root Cause:** `src/media_intel/api/security.py` enforces `X-API-Key` whenever `MEDIA_INTEL_API_KEY` is non-empty, and enforces a sliding-window cap (`INBRIEF_RATE_LIMIT_PER_MIN`, default `12`/min per key or IP) to protect CPU capacity.
- **Fix:** Include `-H "X-API-Key: <your-key>"` in requests (or unset `MEDIA_INTEL_API_KEY` for local single-user Workbench use), and raise `INBRIEF_RATE_LIMIT_PER_MIN` if running automated evaluation batches.

### 5. Asyncio Event Loop / Connection Pool Errors in Custom Scripts or Tests
- **Symptom:** `RuntimeError: Task got Future attached to a different loop` when writing new async CLI scripts or integration tests with `asyncpg`.
- **Root Cause:** Sharing a pooled SQLAlchemy `AsyncEngine` across multiple `asyncio.run(...)` invocations binds pooled connections to a closed loop.
- **Fix:** Instantiate worker/CLI/test engines with `poolclass=NullPool` and call `await engine.dispose()` inside a `finally:` block (see `src/media_intel/ops/replay.py` and `tests/integration/test_metrics_and_ops.py`).

### 6. Ruff Import Sorting (`I001`) or Line-Length (`E501`) Failures
- **Fix:** Run automatic import organization and formatting checks before committing:
  ```bash
  uv run ruff check --fix src tests scripts
  uv run ruff check src tests scripts
  ```

---

## Release History

- `v0.4.0-nlp`: Local ONNX Runtime CPU pipeline (`BGE-small`, `GLiNER` + Wikidata linker, `DeBERTa-v3` ABSA) and `pgvector` HNSW schema.
- `v0.5.0-intelligence`: 8-point relevance scorer, PR pull-through matcher, Hybrid RRF search, CPU Ollama `qwen2.5:3b` InBrief RAG + `GroundingVerifier`, and Sentinel crisis engine.
- `v0.6.0-ui`: Same-origin dark-mode Analyst Workbench UI served from FastAPI (`GET /`).
- `v0.7.0-ops`: Multi-stage `Dockerfile`, supervised `docker-compose.yml`, webhook/Slack/SMTP `AlertNotifier` + daily digests, Prometheus `/metrics`, and DLQ/enrichment replay CLI.
- `v1.0.0`: Golden grounding evaluation harness, optional `X-API-Key` auth + sliding-window rate limiting on InBrief, Swiss architecture documentation, and production operations runbook.
