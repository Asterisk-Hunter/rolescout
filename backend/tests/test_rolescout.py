"""End-to-end tests for RoleScout ingestion, hybrid retrieval, agent tools, and guardrails."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.agent import AgentToolkit, verify_and_ground_response
from app.config import Settings
from app.db import Database
from app.embeddings import LocalHashEmbedder
from app.ingest import load_seed_jobs, sync_source_jobs
from app.main import create_app
from app.schemas import AgentResponse, CitedRecommendation


def _make_settings(tmp_path: Path) -> Settings:
    s = Settings()
    s.gemini_api_key = ""
    s.database_url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    return s


def test_incremental_sync_hashes_and_tombstones(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{(tmp_path / 'sync.db').as_posix()}")
    db.init_schema()
    embedder = LocalHashEmbedder()
    seed = load_seed_jobs(BACKEND_DIR / "data" / "seed_jobs.json")[:5]

    r1 = sync_source_jobs(db, embedder, source="seed", jobs=seed, tombstone_missing=True)
    assert r1["inserted"] == 5 and r1["skipped_unchanged"] == 0

    # Second identical run skips every row (zero unnecessary re-embedding!).
    r2 = sync_source_jobs(db, embedder, source="seed", jobs=seed, tombstone_missing=True)
    assert r2["inserted"] == 0 and r2["updated"] == 0 and r2["skipped_unchanged"] == 5

    # Modify 1 job and drop 1 job -> 1 updated, 1 tombstoned, 3 skipped.
    modified = [dict(j) for j in seed[:4]]
    modified[0]["description"] = modified[0]["description"] + " Updated requirement: Kubernetes."
    r3 = sync_source_jobs(db, embedder, source="seed", jobs=modified, tombstone_missing=True)
    assert r3["updated"] == 1 and r3["tombstoned"] == 1 and r3["skipped_unchanged"] == 3
    db.dispose()


def test_anti_hallucination_citation_guardrail(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{(tmp_path / 'guard.db').as_posix()}")
    db.init_schema()
    embedder = LocalHashEmbedder()
    seed = load_seed_jobs(BACKEND_DIR / "data" / "seed_jobs.json")[:3]
    sync_source_jobs(db, embedder, source="seed", jobs=seed, tombstone_missing=True)

    with db.SessionLocal() as session:
        toolkit = AgentToolkit(session, embedder, "u1")
        toolkit.search_jobs("AI career agent", top_k=3)
        fake_resp = AgentResponse(
            summary="Here are jobs",
            recommendations=[
                CitedRecommendation(
                    job_id="seed-elip-01",
                    title="Elip",
                    company="Elip",
                    match_score=0.9,
                    why_it_fits="Great fit",
                ),
                CitedRecommendation(
                    job_id="seed-hallucinated-999",
                    title="Fake Corp",
                    company="Fake Corp",
                    match_score=0.99,
                    why_it_fits="Invented role",
                ),
            ],
        )
        grounded = verify_and_ground_response(fake_resp, toolkit)
        assert [r.job_id for r in grounded.recommendations] == ["seed-elip-01"]
        assert grounded.hallucinated_citations_removed == ["seed-hallucinated-999"]
    db.dispose()


def test_api_search_feedback_memory_and_agent(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["status"] == "ok" and h["active_jobs"] == 40

        s = client.post(
            "/api/search",
            json={"query": "AI career agent semantic search Gurugram", "mode": "hybrid_rerank", "top_k": 5},
        ).json()
        assert s["results"][0]["job_id"] == "seed-elip-01"

        # Agent remembers remote preference and returns verified citations.
        chat = client.post(
            "/api/agent/chat",
            json={"user_id": "u-mem", "message": "I want remote Python FastAPI AI agent internships. Remember I prefer remote only."},
        ).json()
        assert chat["hallucinated_citations_removed"] == []
        assert all(r["citation_verified"] for r in chat["recommendations"])
        profile = client.get("/api/profile/u-mem").json()
        assert profile["remote_only"] is True

        # Thumbs-up feedback boosts the target role's score.
        before = client.post(
            "/api/search",
            json={"query": "backend Python", "mode": "hybrid_rerank", "user_id": "u-fb", "top_k": 20},
        ).json()["results"]
        before_score = next(r["scores"]["final_score"] for r in before if r["job_id"] == "seed-03")
        client.post("/api/feedback", json={"user_id": "u-fb", "job_id": "seed-03", "signal": 1})
        after = client.post(
            "/api/search",
            json={"query": "backend Python", "mode": "hybrid_rerank", "user_id": "u-fb", "top_k": 20},
        ).json()["results"]
        after_score = next(r["scores"]["final_score"] for r in after if r["job_id"] == "seed-03")
        assert after_score > before_score

        # Skill gap comparison tool works cleanly.
        gap = client.post(
            "/api/agent/chat",
            json={"user_id": "u-gap", "message": "Compare my skills (Python, FastAPI, Docker, PostgreSQL) against seed-elip-01."},
        ).json()
        assert any(t["tool"] == "compare_resume_to_job" for t in gap["tool_trace"])
        assert gap["recommendations"][0]["job_id"] == "seed-elip-01"
