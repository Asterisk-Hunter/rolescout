<h1 align="center">RoleScout</h1>

<p align="center">An AI career agent with hybrid search, persistent memory, and grounded job recommendations.</p>

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="#api">API</a> ·
  <a href="evals/results/latest.md">Eval report</a> ·
  <a href="#how-it-works">How it works</a>
</p>

<p align="center">
  <a href="./.github/readme/hero.webp">
    <img src="./.github/readme/hero.webp" width="100%" alt="RoleScout agent chat showing tool traces, four grounded job matches, and the persistent memory panel" />
  </a>
</p>

RoleScout is an end-to-end job-search agent built with **Next.js, FastAPI, PostgreSQL (`pgvector` + full-text search), and Google Gemini**. It is a working study of the hard parts of a matching product: changing indices, two-stage retrieval, tool-using agents with memory, structured outputs, citation grounding, and repeatable evals.

## What you get

- **Two-stage hybrid search.** Compare `keyword` (BM25), `vector` (768-dim cosine), `hybrid_rrf` (Reciprocal Rank Fusion, `k=60`), and `hybrid_rerank` in one Search Lab.
- **A tool-using career agent.** Typed tools for job search, job details, profile preferences, and resume comparison. Responses use strict Pydantic schemas, and a citation verifier strips any `job_id` that was not returned by a tool in that turn.
- **Persistent memory and feedback.** Profiles, preferences, chat history, and thumbs-up/down signals persist in the database and feed the personalized reranker.
- **Incremental index sync.** Seeds curated jobs and pulls from Arbeitnow and RemoteOK. SHA-256 content hashes re-embed only new or changed roles, and removed roles are tombstoned instead of deleted.
- **Zero-cost local mode.** Runs offline with deterministic hashed embeddings and tool orchestration. Set `GEMINI_API_KEY` to switch to Gemini Flash and `gemini-embedding-001` behind the same interfaces.
- **Automated evaluation.** A golden dataset measures retrieval modes and multi-step agent behavior instead of relying on spot checks.

## Evaluation

Results on **16 golden retrieval queries and 3 multi-step agent cases** over 40 curated jobs, using the offline `local-hash-semantic-768` baseline:

| Mode | Recall@5 | Recall@10 | MRR | NDCG@10 | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| `keyword` (BM25) | 0.661 | 0.874 | 0.969 | 0.833 | 13.6 ms |
| `vector` (768-dim cosine) | 0.710 | 0.882 | 0.938 | 0.830 | 14.6 ms |
| `hybrid_rrf` (BM25 + vector) | 0.705 | 0.915 | 0.938 | 0.866 | 13.5 ms |
| **`hybrid_rerank`** | **0.767** | **0.923** | **1.000** | **0.886** | **15.1 ms** |

- Tool-call accuracy: **100%**
- Structured-output pass rate: **100%**
- Citation groundedness: **100%**
- Memory persistence rate: **100%**

The first reranker weights used harsh remote/seniority penalties. MRR reached 1.000, but Recall@10 fell from 0.915 to 0.796. Softening those penalties into tie-breakers over `0.78 * rrf_norm` restored Recall@10 to 0.923 and lifted NDCG@10 to 0.886. Full output is in [the latest eval report](evals/results/latest.md).

## How it works

1. **Sync** — [ingest.py](backend/app/ingest.py) pulls jobs, normalizes them, hashes each record, and wraps changes in a sync run.
2. **Retrieve** — [retrieval.py](backend/app/retrieval.py) fuses BM25 and vector rankings, then applies soft skill, location, remote, seniority, freshness, and feedback adjustments.
3. **Answer** — [agent.py](backend/app/agent.py) calls typed tools, writes a validated `AgentResponse`, and checks every emitted citation against the candidates returned in that turn.
4. **Measure** — [evals/run_evals.py](evals/run_evals.py) runs the same retrieval and agent paths against the golden dataset and writes JSON and Markdown reports.

Key design decisions:

- **RRF over raw score sums.** BM25 scores are unbounded while cosine similarity sits in `[-1, 1]`; fusing ranks avoids fragile score calibration.
- **Hashes plus tombstones.** Only changed descriptions are re-embedded, and expired roles stay referenceable from feedback records.
- **Post-generation citation verification.** Schema validation checks JSON shape, not factual grounding, so cited IDs are verified separately.
- **Deterministic offline fallback.** CI, evals, and local development run without API calls while Gemini remains an environment toggle.

## Quick start

Backend (terminal 1):

```powershell
cd backend
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend (terminal 2):

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`. By default, RoleScout seeds a local SQLite database and runs in offline mode. To use live Gemini calls, copy [backend/.env.example](backend/.env.example) to `backend/.env` and set `GEMINI_API_KEY`.

Tests and evals, from the repository root:

```powershell
python -m pytest backend/tests/test_rolescout.py -q
python evals/run_evals.py
```

### PostgreSQL + pgvector

With Docker installed, start the full stack with PostgreSQL 16, `pgvector`, the API, and the frontend:

```powershell
$env:GEMINI_API_KEY = "your-key"
docker compose up --build
```

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | DB backend, active/tombstoned counts, and LLM/embedding mode |
| `GET` | `/api/index/stats` | Source counts, embedding models, and recent sync runs |
| `POST` | `/api/jobs/sync` | Incremental content-hash sync, with optional live API pull and tombstoning |
| `GET` | `/api/jobs`, `/api/jobs/{job_id}` | List active jobs or fetch one job record |
| `POST` | `/api/search` | Compare all four retrieval modes with score breakdowns |
| `POST` | `/api/agent/chat` | Run the tool-calling agent with memory and citation verification |
| `GET` | `/api/agent/history` | Persisted conversation history with tool traces |
| `GET`, `PUT` | `/api/profile/{user_id}` | Read or update persistent user memory |
| `POST`, `GET` | `/api/feedback` | Record or read thumbs-up/down signals |
| `GET` | `/api/evals/latest` | Latest JSON evaluation report |

## Project layout

```text
backend/    FastAPI app, retrieval, agent, ingestion, embeddings, tests
frontend/   Next.js 15 + TypeScript + Tailwind UI (Agent Chat, Search Lab, Eval Report)
evals/      Golden dataset, evaluation runner, and generated reports
docker-compose.yml   PostgreSQL/pgvector + backend + frontend
```
