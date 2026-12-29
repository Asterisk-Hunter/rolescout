# RoleScout — AI Career Agent & Hybrid Semantic Job Search

An end-to-end AI career agent built with **Next.js + FastAPI + PostgreSQL (`pgvector` + FTS)** and **Google Gemini (`google-genai`)**. Designed around the real production problems of job-matching products: changing indices, two-stage hybrid retrieval, tool-using agents with memory, strict structured outputs, citation grounding, and automated evaluation.

```mermaid
flowchart LR
  UI["Next.js UI\n(Agent Chat · Search Lab · Evals)"] --> API["FastAPI Backend"]
  API --> AG["Career Agent\n(Gemini Function Calling + Pydantic JSON)"]
  AG --> G["Citation Verifier\n(strips unverified job_ids)"]
  AG --> RET["2-Stage Retrieval\nBM25 + Vector RRF -> Personalized Rerank"]
  RET --> DB[("PostgreSQL 16\npgvector HNSW + tsvector GIN\n(SQLite fallback for local dev)")]
  SYNC["Incremental Sync\n(SHA-256 hash dedup + tombstoning)"] --> DB
  EVAL["evals/run_evals.py\nRecall@K · MRR · NDCG@10 · Groundedness"] --> RET
```

## Key features
- **Incremental jobs index (`backend/app/ingest.py`):** Syncs curated seed data plus public JSON APIs (**Arbeitnow**, **RemoteOK**). Computes SHA-256 `content_hash` per job so only new/changed descriptions are re-embedded, and **tombstones (`is_active = false`)** removed roles.
- **Two-stage hybrid search & personalization (`backend/app/retrieval.py`):** Side-by-side comparison of `keyword` (BM25), `vector` (768-dim cosine), `hybrid_rrf` (Reciprocal Rank Fusion, `k=60`), and `hybrid_rerank` (soft-calibrated skill overlap, location/remote fit, seniority, freshness decay, and thumbs-up/down feedback affinity).
- **Tool-calling agent with persistent memory (`backend/app/agent.py`):** Exposes typed tools (`search_jobs`, `get_job_details`, `save_user_preference`, `compare_resume_to_job`), persists user profiles/preferences/chat history, emits strict Pydantic `AgentResponse` JSON, and runs an **anti-hallucination citation check** stripping any `job_id` not returned by a tool in that turn.
- **Zero-config offline mode + drop-in Gemini mode:** Runs locally with zero API cost using deterministic 768-dim hashed semantic embeddings and tool orchestration; set `GEMINI_API_KEY` (and install `google-genai`) to switch live to **Gemini Flash + `gemini-embedding-001`**.

## Measured Evaluation Results (`evals/run_evals.py`)

Evaluated on 16 golden retrieval queries + 3 multi-step agent cases over 40 curated jobs (offline `local-hash-semantic-768` baseline — re-run after adding `GEMINI_API_KEY` to compare Gemini embeddings live):

| Mode | Recall@5 | Recall@10 | MRR | NDCG@10 | p95 Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| `keyword` (BM25) | 0.661 | 0.874 | 0.969 | 0.833 | 13.6 ms |
| `vector` (768-dim cosine) | 0.710 | 0.882 | 0.938 | 0.830 | 14.6 ms |
| `hybrid_rrf` (BM25 + Vector) | 0.705 | 0.915 | 0.938 | 0.866 | 13.5 ms |
| **`hybrid_rerank` (tuned)** | **0.767** | **0.923** | **1.000** | **0.886** | **15.1 ms** |

**What the eval caught & fixed:** Our first `hybrid_rerank` weights used harsh `-0.15` / `-0.18` penalties for remote/seniority mismatches — MRR hit `1.000`, but `Recall@10` dropped from `0.915 → 0.796`. Recalibrating them as softer tie-breakers over `0.78 * rrf_norm` raised `Recall@10` to **`0.923`** and `NDCG@10` to **`0.886`** while keeping **`MRR = 1.000`**.

- Tool-call accuracy: **100.0%**
- Structured-output (Pydantic) pass rate: **100.0%**
- Citation groundedness: **100.0%**
- Memory persistence rate: **100.0%**

## Quick start (local, zero Docker needed)

Backend (terminal 1):
```powershell
cd C:\Data\rolescout\backend
python -m pip install -r requirements.txt
# Optional: copy .env.example -> .env and set GEMINI_API_KEY
uvicorn app.main:app --reload --port 8000
```

Frontend (terminal 2):
```powershell
cd C:\Data\rolescout\frontend
npm install
npm run dev
```

Tests & evals:
```powershell
cd C:\Data\rolescout
python -m pytest backend/tests/test_rolescout.py -q
python evals/run_evals.py
```

## Production stack (PostgreSQL + `pgvector` + Docker)

```powershell
cd C:\Data\rolescout
$env:GEMINI_API_KEY = "your-key"
docker compose up --build
```

## API Reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | DB backend, active/tombstoned job counts, LLM & embedding mode |
| `GET` | `/api/index/stats` | Per-source counts, embedding models, recent sync run history |
| `POST` | `/api/jobs/sync` | Incremental content-hash sync (+ optional live Arbeitnow/RemoteOK pull & tombstoning) |
| `GET` | `/api/jobs`, `/api/jobs/{job_id}` | List active jobs or fetch one job record |
| `POST` | `/api/search` | Compare `keyword`, `vector`, `hybrid_rrf`, and `hybrid_rerank` with full score breakdowns |
| `POST` | `/api/agent/chat` | Tool-calling career agent with memory, strict Pydantic output, and citation verification |
| `GET` | `/api/agent/history` | Persisted conversation history with tool traces |
| `GET` / `PUT` | `/api/profile/{user_id}` | Persistent user memory (skills, locations, remote preference, seniority, resume text) |
| `POST` / `GET` | `/api/feedback` | Explicit thumbs-up/down signals feeding the personalized reranker |
| `GET` | `/api/evals/latest` | Latest JSON output from `evals/run_evals.py` |

## Architecture Decisions (ADRs)

1. **Why Reciprocal Rank Fusion (`k=60`) over raw weighted score sums?**
   BM25 scores are unbounded and vary by query length, while cosine similarity lives in `[-1, 1]`. RRF fuses *rank positions*, making hybrid retrieval robust without fragile per-corpus score calibration.
2. **Why SHA-256 `content_hash` + tombstoning during sync?**
   Re-embedding an entire changing jobs index on every cron run wastes API spend and latency. Hashing normalized job fields ensures embeddings run only for new or changed descriptions, while tombstoning (`is_active = false`) removes expired roles cleanly without breaking foreign-key references in `user_feedback`.
3. **Why a post-generation citation verifier on top of Pydantic structured outputs?**
   Schema validation guarantees valid *JSON shape*, not factual *grounding*. Checking every emitted `job_id` against the exact tool-returned candidate set ensures hallucinated roles are stripped and logged before reaching users.
4. **Why soft reranker weights (`0.78 * rrf_norm`)?**
   Caught directly by `evals/run_evals.py`: aggressive preference penalties hit `MRR=1.000` at the expense of `Recall@10` (`0.796`). Soft tie-breaking preserved `MRR=1.000` while raising `Recall@10` to `0.923`.
5. **Why deterministic offline fallback behind the exact same interfaces?**
   Allows CI, eval regressions, and local development to run instantaneously at zero API cost while keeping Gemini (`google-genai`) a pure env-var toggle (`GEMINI_API_KEY`).

## Project Structure

```text
rolescout/
├── backend/
│   ├── app/
│   │   ├── agent.py        # Gemini function calling + offline tool dispatcher + citation verifier
│   │   ├── config.py       # Env configuration (Postgres/SQLite, Gemini models, CORS)
│   │   ├── db.py           # SQLAlchemy 2.0 schema + pgvector HNSW / tsvector GIN setup
│   │   ├── embeddings.py   # Gemini embeddings + 768-dim deterministic fallback
│   │   ├── ingest.py       # Incremental hash-dedup sync (seed + Arbeitnow + RemoteOK)
│   │   ├── main.py         # FastAPI routes
│   │   ├── retrieval.py    # BM25, vector cosine, RRF, and personalized reranking
│   │   └── schemas.py      # Pydantic structured output & API contracts
│   ├── data/seed_jobs.json # 40 curated jobs (AI/LLM, backend, systems, India & remote)
│   ├── tests/              # End-to-end pytest suite
│   ├── Dockerfile
│   └── requirements.txt
├── evals/
│   ├── golden_dataset.json # 16 retrieval queries + 3 multi-step agent eval cases
│   ├── run_evals.py        # Computes Recall@5/10, MRR, NDCG@10, p95 latency, groundedness
│   └── results/            # Generated latest.json and latest.md reports
├── frontend/               # Next.js 15 + TypeScript + Tailwind (Agent Chat, Search Lab, Evals)
└── docker-compose.yml      # pgvector/pgvector:pg16 + backend + frontend
```
