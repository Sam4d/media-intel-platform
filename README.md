# Media Intel Platform

Ten outlets can publish the same wire story. An analyst needs to know whether ten reporters independently covered an event or one article travelled widely. This Python platform filters repeated stories, analyzes coverage of individual companies and produces briefings with citations.

[Architecture](#architecture) · [Results](#results) · [Run locally](#run-locally) · [Design FAQ](#design-faq) · [Roadmap](#roadmap)

## The gap

A keyword count can inflate the apparent size of a story. A single sentiment score can also hide a comparison. In “Company A won the contract after Company B lost its bid,” one article contains two very different outcomes.

| Analyst question | How to investigate |
| --- | --- |
| Did coverage really spike? | Check distinct articles and sources against previous time windows using [Sentinel](src/media_intel/intelligence/sentinel.py). |
| How did the press describe a competitor? | Inspect the text around each mention and compare companies within the same article. |
| Can I use this statement in a briefing? | Follow its citation, review the supporting sentence and check any numbers in the original. |

## Architecture

![Feeds enter Redis and a worker stores distinct articles. Local models analyze coverage and PostgreSQL serves the workbench.](docs/architecture.svg)

**Collection.** The [collector](src/media_intel/ingestion/collector.py) reads RSS feeds and GDELT news data. It saves raw material for replay and sends work through Redis Streams, a queue that tracks which messages a worker has acknowledged.

**Ingestion.** The [worker](src/media_intel/ingestion/worker.py) parses each item, filters near-duplicates and writes articles to PostgreSQL. Malformed items that exhaust their retries go to a separate queue for inspection. A database outage triggers progressively longer waits between retries.

**Analysis.** The [enrichment worker](src/media_intel/enrichment/worker.py) runs three specialized models on a CPU. ONNX is the format used to run the exported models without loading a full training environment.

| Model | Job | Example output |
| --- | --- | --- |
| BGE-small | Encode meaning as a list of numbers, called an embedding | Related articles can appear together even when they use different words. |
| GLiNER | Find named entities in text | Two organization names in the contract announcement. |
| DeBERTa | Estimate sentiment around a specific mention | Different scores for the winner and the losing bidder. |

**Briefing.** [InBrief](src/media_intel/intelligence/inbrief.py) selects source material and asks a local model served by Ollama to draft cited bullets. The [verifier](src/media_intel/intelligence/grounding.py) checks each claim against the cited sources. A missing citation, an invented number or a disagreement about negation can cause a claim to be flagged.

## How it works

Consider two links to the same article. One includes `?id=42&utm_source=rss` and the other `?id=42&fbclid=xyz`. [URL normalization](src/media_intel/ingestion/dedup.py) removes campaign tags and preserves `id=42`. Changing the ID to 43 still produces a different key.

Different publishers can also host the same text at entirely different addresses. **SimHash** turns a story into a 64-bit fingerprint. The number of bits that differ is called the **Hamming distance**. The default window compares fingerprints seen in the last 48 hours and treats a distance of six or less as a match. Text under 25 words skips this check because a short alert supplies too little context.

## Results

![The identical story differs by zero bits, an edited copy by five, and an unrelated article by 25. The cutoff is six.](docs/distance.svg)

In the [duplicate test](tests/unit/test_dedup.py), replacing “Officials said” with “Officials noted” changed **5 bits**. An unrelated story about radio telescopes differed by **25 bits**. The two pairs fall on opposite sides of the cutoff. They demonstrate the rule on controlled examples. A labeled publisher sample would be needed to estimate real-world accuracy.

| Evidence | Observed result | What it establishes |
| --- | --- | --- |
| [Recorded replay drill](docs/project1_pipeline/outputs/failure_recovery_drills.txt) | 500 raw files replayed in a burst, 45 seconds to drain, 944 articles before and after | The replay added no duplicate rows in that run. |
| [Database outage drill](docs/project1_pipeline/outputs/failure_recovery_drills.txt) | Health returned HTTP 503 during a 30-second stop. Recovery was recorded two seconds after restart. | The worker resumed after that interruption. |
| [Four-claim briefing fixture](tests/eval/golden_cases.py) | One supported claim and three unsupported claims matched expectations. | The verifier caught an invented figure, reversed meaning and an uncited statement. |

The briefing fixture uses synthetic sources. A supported label means the cited text passed the checks. An analyst still needs to assess the source itself.

## Run locally

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/), a Python package manager. These two checks run without Docker or model downloads.

```bash
git clone https://github.com/Sam4d/media-intel-platform.git
cd media-intel-platform
uv sync --group dev
uv run pytest -q tests/unit/test_dedup.py -k 'normalization or short_alert'
```

Expect two passing tests. The first checks that campaign tags disappear while article IDs survive. The second checks that very short alerts skip the text comparison.

To include the edited-copy example and the briefing checks, run the following after exporting the models below. The [four-claim test](tests/unit/test_golden_eval.py) skips when `models/manifest.json` is missing.

```bash
uv run pytest -q tests/unit/test_dedup.py tests/unit/test_golden_eval.py tests/unit/test_inbrief_and_grounding.py -k 'not redis'
```

With the local models available, **six tests passed**. The run used local embeddings and a stubbed text generator. It excluded the Redis window integration test.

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

## Design FAQ

**Why use both keywords and embeddings?**

A ticker or product code benefits from exact matching. A search for “job cuts” may also need articles about “staff reductions.” [Hybrid search](src/media_intel/api/intelligence.py) ranks both lists and adds `1 / (60 + rank)` for each appearance. This is reciprocal rank fusion. It avoids comparing keyword scores and vector distances on incompatible scales.

**Why SimHash instead of using embeddings for duplicates?**

Two independent reports can discuss the same topic and have similar embeddings. At ingestion the goal is to catch copied wording. SimHash is compact and easy to inspect. Its main limitation here is that each new fingerprint is compared with the entire active window. Heavily rewritten copies can also slip through.

**Why use several models instead of one large language model?**

The worker can store entity mentions and scores once, then reuse them in many searches. The generative model runs when a briefing is requested. The trade-off is that an entity missed during extraction may never appear in a company dashboard. The project has no head-to-head cost benchmark against a hosted model.

**Can the worker lose an article during a retry?**

There is a failure window. The worker records a fingerprint in Redis before the database write. If that write fails, the retry can encounter its own fingerprint and skip the item. Raw files help with recovery, but a replay drill alone cannot establish lossless delivery.

## Roadmap

1. **Make retries auditable.** Inject a failure after fingerprint insertion and verify that the article is eventually stored and reaches enrichment once.
2. **Evaluate duplicates by publisher.** Label copied stories, follow-up reports and independent coverage. Measure missed copies and incorrect merges at several thresholds.
3. **Evaluate briefings beyond the fixture.** Add multilingual claims, conflicting sources and corrected numbers. Report unsupported claims separately from claims the verifier could not decide.

[Feed settings](configs/feeds.yaml) · [Relevance weights](configs/relevance_weights.yaml) · [Operations and recovery](docs/RUNBOOK.md) · [Example article](docs/project1_pipeline/outputs/sample_clean_article.json)
