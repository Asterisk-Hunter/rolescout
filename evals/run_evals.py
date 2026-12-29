"""Reproducible retrieval & agent evaluation harness for RoleScout.

Measures:
1. Retrieval quality across 4 modes (``keyword``, ``vector``, ``hybrid_rrf``, ``hybrid_rerank``):
   - Recall@5, Recall@10, MRR, NDCG@10, and p95 latency
2. Agent quality across golden tool-calling tasks:
   - Tool-call accuracy
   - Strict Pydantic structured-output pass rate
   - Citation groundedness (1 - hallucinated citations / total cited)
   - Persistent memory verification
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent import run_career_agent
from app.config import get_settings
from app.db import Database, UserProfile
from app.embeddings import build_embedder
from app.ingest import load_seed_jobs, sync_source_jobs
from app.retrieval import search_jobs
from app.schemas import AgentResponse

MODES = ("keyword", "vector", "hybrid_rrf", "hybrid_rerank")


def recall_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    hits = len(set(ranked_ids[:k]) & relevant)
    return hits / len(relevant)


def mrr(ranked_ids: list[str], relevant: set[str]) -> float:
    for idx, jid in enumerate(ranked_ids, start=1):
        if jid in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    dcg = 0.0
    for idx, jid in enumerate(ranked_ids[:k], start=1):
        if jid in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (p / 100.0) * (len(s) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo)


def run_all_evals() -> dict[str, Any]:
    cfg = get_settings()
    dataset = json.loads((ROOT / "evals" / "golden_dataset.json").read_text(encoding="utf-8"))
    embedder = build_embedder(
        api_key=cfg.gemini_api_key,
        model=cfg.gemini_embedding_model,
        dim=cfg.embedding_dim,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(f"sqlite:///{Path(tmpdir) / 'eval.db'}", embedding_dim=cfg.embedding_dim)
        try:
            db.init_schema()
            seed_jobs = load_seed_jobs(cfg.seed_jobs_path)
            sync_stats = sync_source_jobs(db, embedder, source="seed", jobs=seed_jobs, tombstone_missing=True)

            # Warm the query embedding cache once so modes share identical embeddings
            # and stay well within Gemini Free Tier RPM limits.
            embedder.embed_texts(
                [case["query"] for case in dataset["retrieval_cases"]],
                task_type="RETRIEVAL_QUERY",
            )

            retrieval_summary: dict[str, Any] = {}
            with db.SessionLocal() as session:
                for mode in MODES:
                    r5s, r10s, mrrs, ndcgs, lats = [], [], [], [], []
                    for case in dataset["retrieval_cases"]:
                        relevant = set(case["relevant_ids"])
                        resp = search_jobs(
                            session,
                            embedder,
                            query=case["query"],
                            mode=mode,  # type: ignore[arg-type]
                            top_k=10,
                            user_id=f"eval-{case['id']}",
                            override_skills=case.get("user_skills") or [],
                            override_locations=case.get("preferred_locations") or [],
                            override_seniority=case.get("seniority"),
                            override_remote_only=bool(case.get("remote_only", False)),
                        )
                        ranked = [r.job_id for r in resp.results]
                        r5s.append(recall_at_k(ranked, relevant, 5))
                        r10s.append(recall_at_k(ranked, relevant, 10))
                        mrrs.append(mrr(ranked, relevant))
                        ndcgs.append(ndcg_at_k(ranked, relevant, 10))
                        lats.append(resp.latency_ms)

                    retrieval_summary[mode] = {
                        "queries": len(dataset["retrieval_cases"]),
                        "recall_at_5": round(statistics.fmean(r5s), 4),
                        "recall_at_10": round(statistics.fmean(r10s), 4),
                        "mrr": round(statistics.fmean(mrrs), 4),
                        "ndcg_at_10": round(statistics.fmean(ndcgs), 4),
                        "p95_latency_ms": round(percentile(lats, 95), 2),
                    }

                # Agent evals
                agent_details: list[dict[str, Any]] = []
                tool_hits = 0
                schema_passes = 0
                total_citations = 0
                verified_citations = 0
                memory_checks = 0
                memory_passes = 0
                for case_idx, case in enumerate(dataset["agent_cases"]):
                    if cfg.has_gemini and case_idx > 0:
                        import time

                        time.sleep(15)
                    uid = f"eval-agent-{case['id']}"
                    resp = run_career_agent(
                        session,
                        embedder,
                        user_id=uid,
                        message=case["message"],
                        gemini_api_key=cfg.gemini_api_key,
                        gemini_model=cfg.gemini_model,
                    )
                    # Strict Pydantic round-trip check.
                    AgentResponse.model_validate(resp.model_dump())
                    schema_passes += 1

                    called_tools = {t.tool for t in resp.tool_trace}
                    expected_tools = set(case["expected_tools"])
                    tool_ok = expected_tools.issubset(called_tools)
                    if tool_ok:
                        tool_hits += 1

                    for rec in resp.recommendations:
                        total_citations += 1
                        if rec.citation_verified:
                            verified_citations += 1

                    if case.get("expect_remote_only"):
                        memory_checks += 1
                        prof = session.get(UserProfile, uid)
                        if prof is not None and prof.remote_only is True:
                            memory_passes += 1

                    agent_details.append(
                        {
                            "id": case["id"],
                            "provider": resp.provider,
                            "expected_tools": sorted(expected_tools),
                            "called_tools": sorted(called_tools),
                            "tool_ok": tool_ok,
                            "citations": len(resp.recommendations),
                            "hallucinations_removed": len(resp.hallucinated_citations_removed),
                            "latency_ms": resp.latency_ms,
                        }
                    )
        finally:
            db.dispose()

    n_agent = len(dataset["agent_cases"])
    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "embedding_model": embedder.model_name,
        "llm_mode": f"gemini:{cfg.gemini_model}" if cfg.has_gemini else "offline-deterministic",
        "corpus_size": sync_stats["inserted"],
        "retrieval": retrieval_summary,
        "agent": {
            "cases": n_agent,
            "tool_call_accuracy": round(tool_hits / max(1, n_agent), 4),
            "structured_output_pass_rate": round(schema_passes / max(1, n_agent), 4),
            "citation_groundedness": round(verified_citations / max(1, total_citations), 4),
            "memory_persistence_rate": round(memory_passes / max(1, memory_checks), 4),
            "details": agent_details,
        },
    }

    out_dir = ROOT / "evals" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# RoleScout Evaluation Report",
        "",
        f"- Generated: `{report['generated_at_utc']}`",
        f"- Corpus size: **{report['corpus_size']}** curated jobs",
        f"- Embedding model: `{report['embedding_model']}`",
        f"- Agent mode: `{report['llm_mode']}`",
        "",
        "## Retrieval Comparison (16 Golden Queries)",
        "",
        "| Mode | Recall@5 | Recall@10 | MRR | NDCG@10 | p95 Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode in MODES:
        m = retrieval_summary[mode]
        md_lines.append(
            f"| `{mode}` | {m['recall_at_5']:.3f} | {m['recall_at_10']:.3f} | "
            f"{m['mrr']:.3f} | {m['ndcg_at_10']:.3f} | {m['p95_latency_ms']:.1f} ms |"
        )
    ag = report["agent"]
    md_lines.extend(
        [
            "",
            "## Agent Evaluation",
            "",
            f"- Providers observed: `{sorted({d['provider'] for d in ag['details']})}`",
            f"- Tool-call accuracy: **{ag['tool_call_accuracy']*100:.1f}%**",
            f"- Structured-output (Pydantic) pass rate: **{ag['structured_output_pass_rate']*100:.1f}%**",
            f"- Citation groundedness: **{ag['citation_groundedness']*100:.1f}%**",
            f"- Memory persistence rate: **{ag['memory_persistence_rate']*100:.1f}%**",
        ]
    )
    (out_dir / "latest.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run_all_evals()
    print((ROOT / "evals" / "results" / "latest.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
