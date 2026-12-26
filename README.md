# QazaqRAG-Prod

**Production-oriented Multilingual (KZ / RU / EN) Enterprise Hybrid RAG Service** with **PostgreSQL 16 `pgvector` HNSW**, **BM25 / GIN `tsvector` + Reciprocal Rank Fusion (`RRF`)**, **Cross-Encoder Reranking**, **Calibrated Abstention**, **Fail-Closed Verbatim Citation Verification**, **Langfuse Observability**, a **Dark-Crimson RAG Explorer Console**, and a **Live `aiogram` 3 Telegram Bot**.

[![CI](https://github.com/olzhasmaliq/qazaqrag-prod/actions/workflows/ci.yml/badge.svg)](https://github.com/olzhasmaliq/qazaqrag-prod/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olzhasmaliq/qazaqrag-prod/blob/main/notebooks/colab_bge_m3_benchmark.ipynb)

> **Disclaimer:** *Engineering demonstration over a frozen public-guide/synthetic benchmark corpus (Kazakhstan Labor Code, eGov.kz public service procedures, and Astana Hub legal/startup guides). Not legal or HR advice. Zero personal data (IINs, phone numbers, or real names) exists anywhere in the corpus.*

---

## 1. Architecture Overview

Offline heavy neural encoding (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, `Qwen2.5-7B-Instruct`) is decoupled onto a free Google Colab T4 GPU (or remote OpenAI-compatible/TEI endpoints) so the online FastAPI + Telegram serving container stays **stateless and low-RAM (`< 250 MiB RSS`)**.

```mermaid
flowchart LR
    subgraph Offline["Offline Indexing (Colab T4 / Batch CLI)"]
        C["Frozen Corpus<br/>1,224 KZ/RU/EN Chunks"] --> E["Embedder<br/>mock (256d) / OpenAI / BGE-M3 (1024d)"]
    end

    subgraph Storage["Layer 1: PostgreSQL 16 + pgvector"]
        DB["corpus_chunks<br/>HNSW cosine + GIN tsvector"]
        TR["query_traces<br/>SHA-256 hashed queries"]
    end

    E --> DB

    subgraph Edge["Layer 4: Edge Channels"]
        WEB["Dark-Crimson Console UI<br/>GET /"]
        API["FastAPI Service<br/>/ask · /retrieve · /metrics"]
        TG["Telegram Bot (aiogram 3)<br/>Webhook / Long-Polling"]
        WEB --> API
        TG --> API
    end

    subgraph Pipeline["Layers 2 & 3: 4-Stage Hybrid RAG & Verification"]
        API --> D1["1. Dense HNSW<br/>Top-30"]
        API --> L1["2. Lexical BM25/GIN<br/>Top-30"]
        DB --> D1
        DB --> L1
        D1 --> RRF["3. RRF Fusion (k=60)<br/>Top-15"]
        L1 --> RRF
        RRF --> RR["4a. Cross-Encoder Reranker<br/>Top-5"]
        RR --> GATE{"4b. Abstention Gate<br/>score < tau?"}
        GATE -- "Yes (0 LLM tokens)" --> REF["Localized Refusal<br/>KZ / RU / EN"]
        GATE -- "No" --> LLM["Grounded JSON LLM<br/>mock / OpenAI-compat"]
        LLM --> VER["Fail-Closed Verifier<br/>chunk_id + verbatim quote"]
    end

    subgraph Obs["Observability"]
        LF["Langfuse Cloud Spans<br/>or logs/traces.jsonl"]
    end

    VER --> TR
    REF --> TR
    VER --> LF
    REF --> LF
```

---

## 2. Measured Evaluation Results (Zero-Leakage Protocol)

The frozen **120-query trilingual evaluation set** (`evals/dataset.jsonl`: `40 KZ / 40 RU / 40 EN`, including `30` out-of-scope unanswerable traps) is split strictly into:
- **`calibration` (`N = 30`: 22 answerable + 8 unanswerable):** used ONLY to fit the abstention threshold `tau` (`tau = 0.3650` for `hybrid_rerank`).
- **`holdout` (`N = 90`: 68 answerable + 22 unanswerable; `30 KZ / 30 RU / 30 EN`):** strictly untouched during tuning. All numbers below are measured deterministically on `holdout` via `uv run --no-sync python evals/run_ablation.py --ci-gate` across all **`1,224`** indexed corpus chunks.

### 4-Way Retrieval Ablation (Untouched Holdout, `N = 90`)

| Strategy | Recall@5 (95% Wilson CI) | MRR@5 (95% Bootstrap CI) | NDCG@5 (95% Bootstrap CI) | Abstention F1 | Citation Precision | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 0.941 [0.858, 0.977] | 0.827 [0.745, 0.902] | 0.846 [0.775, 0.913] | 0.930 | 1.00 | 0.57 ms |
| `dense` | 0.941 [0.858, 0.977] | 0.721 [0.633, 0.803] | 0.776 [0.700, 0.846] | 0.880 | 1.00 | 0.62 ms |
| `hybrid_rrf` (`k=60`) | 0.971 [0.899, 0.992] | 0.788 [0.714, 0.862] | 0.829 [0.765, 0.889] | 0.821 | 1.00 | 1.11 ms |
| **`hybrid_rerank`** | **0.971 [0.899, 0.992]** | **0.862 [0.795, 0.929]** | **0.884 [0.827, 0.937]** | **0.978** | **1.00** | **2.09 ms** |

**Key Takeaways:**
1. **RRF lifts Recall@5 ceiling (`0.941` → `0.971`):** Combining exact lexical matching (`bm25`) with subword character n-gram dense retrieval (`dense`) improves recall by `+3.0 pts` over both single-modality baselines.
2. **Why Reranking Is Mandatory for Abstention:** Raw `hybrid_rrf` scores are rank-only (`1/(k+rank)`), causing uncalibrated abstention (`F1 = 0.821`). Adding cross-encoder reranking lifts MRR@5 to `0.862` (`+3.5 pts` vs BM25, `+14.1 pts` vs Dense) and lifts Abstention F1 to **`0.978`** (`22/22` out-of-scope traps blocked with `$0` generation tokens!).
3. **Fail-Closed Citation Precision (`1.00`):** Every citation is deterministically verified against retrieved chunk IDs and normalized verbatim text spans; unverified outputs fail closed to localized abstention.

### Per-Language Breakdown (`hybrid_rerank`, Holdout `N = 90`)

| Language | Recall@5 | MRR@5 | NDCG@5 | Abstention F1 | Abstention Precision | Abstention Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`KZ` (Kazakh)** | 1.000 | 0.949 | 0.942 | 1.000 | 1.000 | 1.000 |
| **`RU` (Russian)** | 0.913 | 0.748 | 0.790 | 0.933 | 0.875 | 1.000 |
| **`EN` (English)** | 1.000 | 0.890 | 0.923 | 1.000 | 1.000 | 1.000 |

See [evals/ERROR_ANALYSIS.md](evals/ERROR_ANALYSIS.md) for a detailed breakdown of the 2 Russian holdout failures (shared RU/KZ Cyrillic loanword routing collision on `"виза"` and intra-article sibling-facet ranking under LC-RK Art. 97).

### Concurrent Async Load Benchmark (`/ask`, `hybrid_rerank`)

- **Workload:** `50` concurrent async workers, `300/300` HTTP 200 responses (`0` errors)
- **Throughput:** `273.21 req/s` (`1.10 s` wall time)
- **Latency:** `p50 = 132.20 ms`, `p95 = 322.20 ms`, `p99 = 976.50 ms`

---

## 3. Quickstart

### Local Development (Zero API Keys, Zero Docker Required)

```bash
uv sync --python 3.12 --extra dev

# 1. Lint & test (0 warnings enforced)
uv run --no-sync ruff check src tests evals scripts
uv run --no-sync pytest -v

# 2. Run 4-way retrieval ablation + 50-worker load test CI gate
uv run --no-sync python evals/run_ablation.py --ci-gate

# 3. Launch FastAPI + Dark-Crimson RAG Explorer Console on http://127.0.0.1:8000
uv run --no-sync uvicorn qazaqrag.api.main:app --reload
```

### Full Stack with Real PostgreSQL 16 + `pgvector` HNSW

```bash
cp .env.example .env
docker compose up --build
# PostgreSQL 16 pgvector HNSW + GIN runs on :5432, FastAPI Console on http://localhost:8000
```

To run the real PostgreSQL 16 `pgvector` HNSW + GIN E2E test locally against Docker Postgres:

```bash
QAZAQRAG_TEST_POSTGRES_URL=postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/qazaqrag \
  uv run --no-sync pytest -v tests/test_pgvector_hnsw.py
```

### Telegram Bot (Polling Local / Webhook Cloud)

```bash
export TELEGRAM_BOT_TOKEN="<your-botfather-token>"
export QAZAQRAG_API_BASE_URL="http://127.0.0.1:8000"
# Optional for cloud webhook mode:
# export TELEGRAM_WEBHOOK_URL="https://your-service.onrender.com"
uv run --no-sync qazaqrag-bot
```

Or launch API + Postgres + Telegram bot together via Docker Compose profile:

```bash
TELEGRAM_BOT_TOKEN="<token>" docker compose --profile bot up --build
```

### Cloud Deployment (Render / Fly.io + Neon/Supabase `pgvector` + Langfuse)

1. Provision a free PostgreSQL 16 `pgvector` database on **Neon** or **Supabase** and run `sql/schema.sql`.
2. Deploy via one-click blueprint using [`render.yaml`](render.yaml) or [`fly.toml`](fly.toml).
3. Configure environment variables:
   - `QAZAQRAG_DATABASE_URL=postgresql+asyncpg://...`
   - `QAZAQRAG_LLM_PROVIDER=openai`, `QAZAQRAG_LLM_API_KEY=...`, `QAZAQRAG_LLM_MODEL=gpt-4o-mini` (or Gemini/Groq/DeepSeek OpenAI-compatible base URL)
   - `LANGFUSE_PUBLIC_KEY` & `LANGFUSE_SECRET_KEY` (automatically falls back to `logs/traces.jsonl` if unset)
   - `QAZAQRAG_DEV_MODE=0` and `QAZAQRAG_API_KEY=<strong-secret>` to enforce Bearer / `X-API-Key` auth.

---

## 4. API Reference

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Dark-crimson RAG Explorer & Live Trace Waterfall Console (zero inline `onclick=`) |
| `/health` | `GET` | DB backend, `pgvector` HNSW index status, indexed chunk count, providers, Langfuse mode, `tau` |
| `/ask` | `POST` | Full 4-stage RAG + abstention gate + grounded JSON generation + verified citations + span timings |
| `/retrieve` | `POST` | Raw Top-K retrieval debug/ablation endpoint (`bm25` \| `dense` \| `hybrid_rrf` \| `hybrid_rerank`) |
| `/traces/recent` | `GET` | Latest privacy-preserving query traces (SHA-256 hashed queries, scores, latencies, token costs) |
| `/metrics` | `GET` | Prometheus text exposition (request counter, abstention rate, token/cost totals, latency histogram) |

---

## 5. Limitations & Engineering Trade-Offs

- **Static Benchmark Corpus:** The frozen 1,224-chunk corpus (`data/corpus/kz_public_docs.jsonl`) covers structured public-domain norms (KZ Labor Code, eGov.kz procedures, Astana Hub guides) as of early 2025; it is not synced live against legislative amendments and is strictly an engineering demonstration, not legal advice.
- **Offline CI Embedder vs Neural `BGE-M3`:** Default `mock` mode uses deterministic 256-dim char-ngram + prefix-stem hashed vectors to keep CI fast and serving RAM `< 250 MiB`. Pure synonym and cross-lingual queries (e.g., querying in English for a Kazakh-only clause) require running `BAAI/bge-m3` (`VECTOR(1024)`) + `BAAI/bge-reranker-v2-m3` via [`notebooks/colab_bge_m3_benchmark.ipynb`](notebooks/colab_bge_m3_benchmark.ipynb) or an external inference API.
- **Heuristic Cyrillic Language Routing:** As documented in [`evals/ERROR_ANALYSIS.md`](evals/ERROR_ANALYSIS.md), shared RU/KZ Cyrillic loanwords (e.g., `"виза"`) can occasionally misroute a query when no Kazakh-unique letters (`әғқңөұүһі`) appear; the abstention gate safely fails closed rather than hallucinating, and replacing the heuristic with an n-gram classifier is the next planned improvement.
- **In-Memory Rate Limiter:** `SlidingWindowRateLimiter` protects single-instance deployments with zero Redis dependency; horizontal multi-replica deployments should swap in a Redis-backed sliding window.

---

## 6. License

MIT License — see [LICENSE](LICENSE). Built by **Olzhas Malik** (`github.com/olzhasmaliq`), Astana, Kazakhstan.
