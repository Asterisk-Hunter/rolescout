"""FastAPI server for RoleScout — AI Career Agent & Hybrid Semantic Job Search."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select

from app.agent import ensure_profile, run_career_agent
from app.config import Settings, get_settings
from app.db import ChatMessage, Database, JobPosting, UserFeedback, utcnow
from app.embeddings import build_embedder
from app.ingest import (
    fetch_arbeitnow_jobs,
    fetch_remoteok_jobs,
    index_stats,
    load_seed_jobs,
    sync_source_jobs,
)
from app.retrieval import search_jobs
from app.schemas import (
    AgentResponse,
    ChatRequest,
    FeedbackRequest,
    ProfileUpdateRequest,
    SearchRequest,
    SearchResponse,
    SyncRequest,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    db = Database(cfg.database_url, embedding_dim=cfg.embedding_dim)
    embedder = build_embedder(
        api_key=cfg.gemini_api_key,
        model=cfg.gemini_embedding_model,
        dim=cfg.embedding_dim,
    )

    def _bootstrap_seed_if_empty() -> None:
        db.init_schema()
        with db.SessionLocal() as session:
            has_any = session.scalar(select(JobPosting.id).limit(1))
        if has_any is None and cfg.seed_jobs_path.exists():
            seed_jobs = load_seed_jobs(cfg.seed_jobs_path)
            sync_source_jobs(db, embedder, source="seed", jobs=seed_jobs, tombstone_missing=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _bootstrap_seed_if_empty()
        try:
            yield
        finally:
            db.dispose()

    app = FastAPI(
        title="RoleScout API",
        description="AI Career Agent with hybrid BM25+pgvector RRF search, structured tool calling, persistent memory, and automated evals.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["*"],
    )
    app.state.db = db
    app.state.embedder = embedder
    app.state.settings = cfg

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        with db.SessionLocal() as session:
            stats = index_stats(session)
        return {
            "status": "ok" if db.ping() else "degraded",
            "db_backend": "postgresql+pgvector" if db.is_postgres else "sqlite-local",
            "llm_mode": f"gemini:{cfg.gemini_model}" if cfg.has_gemini else "offline-deterministic",
            "embedding_model": embedder.model_name,
            "active_jobs": stats["active_jobs"],
            "tombstoned_jobs": stats["tombstoned_jobs"],
        }

    @app.get("/api/index/stats")
    def get_index_stats() -> dict[str, Any]:
        with db.SessionLocal() as session:
            return index_stats(session)

    @app.get("/api/jobs")
    def list_jobs(include_inactive: bool = False, limit: int = 100) -> dict[str, Any]:
        with db.SessionLocal() as session:
            stmt = select(JobPosting)
            if not include_inactive:
                stmt = stmt.where(JobPosting.is_active.is_(True))
            rows = list(session.scalars(stmt.order_by(JobPosting.posted_at.desc()).limit(max(1, min(250, limit)))))
            return {"count": len(rows), "jobs": [r.to_public_dict() for r in rows]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        with db.SessionLocal() as session:
            row = session.get(JobPosting, job_id)
            if row is None:
                raise HTTPException(status_code=404, detail=f"job {job_id!r} not found")
            return row.to_public_dict()

    @app.post("/api/jobs/sync")
    def sync_jobs(request: SyncRequest) -> dict[str, Any]:
        runs: list[dict[str, Any]] = []
        if cfg.seed_jobs_path.exists():
            seed_jobs = load_seed_jobs(cfg.seed_jobs_path)
            runs.append(sync_source_jobs(db, embedder, source="seed", jobs=seed_jobs, tombstone_missing=True))
        if request.include_live:
            per_source = max(5, request.max_live_jobs // 2)
            an_jobs = fetch_arbeitnow_jobs(limit=per_source)
            if an_jobs:
                runs.append(
                    sync_source_jobs(db, embedder, source="arbeitnow", jobs=an_jobs, tombstone_missing=True)
                )
            rok_jobs = fetch_remoteok_jobs(limit=per_source)
            if rok_jobs:
                runs.append(
                    sync_source_jobs(db, embedder, source="remoteok", jobs=rok_jobs, tombstone_missing=True)
                )
        with db.SessionLocal() as session:
            return {"runs": runs, "index": index_stats(session)}

    @app.post("/api/search", response_model=SearchResponse)
    def search(request: SearchRequest) -> SearchResponse:
        with db.SessionLocal() as session:
            ensure_profile(session, request.user_id)
            return search_jobs(
                session,
                embedder,
                query=request.query,
                mode=request.mode,
                top_k=request.top_k,
                user_id=request.user_id,
                remote_only=request.remote_only,
                location=request.location,
                seniority=request.seniority,
            )

    @app.post("/api/agent/chat", response_model=AgentResponse)
    def agent_chat(request: ChatRequest) -> AgentResponse:
        with db.SessionLocal() as session:
            return run_career_agent(
                session,
                embedder,
                user_id=request.user_id,
                message=request.message,
                gemini_api_key=cfg.gemini_api_key,
                gemini_model=cfg.gemini_model,
            )

    @app.get("/api/agent/history")
    def agent_history(user_id: str = "demo-user", limit: int = 20) -> dict[str, Any]:
        with db.SessionLocal() as session:
            rows = list(
                session.scalars(
                    select(ChatMessage)
                    .where(ChatMessage.user_id == user_id)
                    .order_by(ChatMessage.id.desc())
                    .limit(max(1, min(100, limit)))
                )
            )
            rows.reverse()
            return {
                "user_id": user_id,
                "messages": [
                    {
                        "id": r.id,
                        "role": r.role,
                        "content": r.content,
                        "structured_payload": r.structured_payload,
                        "created_at": r.created_at.isoformat() if r.created_at else None,
                    }
                    for r in rows
                ],
            }

    @app.get("/api/profile/{user_id}")
    def get_profile(user_id: str) -> dict[str, Any]:
        with db.SessionLocal() as session:
            return ensure_profile(session, user_id).to_dict()

    @app.put("/api/profile/{user_id}")
    def update_profile(user_id: str, request: ProfileUpdateRequest) -> dict[str, Any]:
        with db.SessionLocal() as session:
            profile = ensure_profile(session, user_id)
            if request.name is not None:
                profile.name = request.name.strip() or "Candidate"
            if request.target_roles is not None:
                profile.target_roles = [r.strip() for r in request.target_roles if r.strip()]
            if request.skills is not None:
                profile.skills = sorted({s.strip().lower() for s in request.skills if s.strip()})
            if request.preferred_locations is not None:
                profile.preferred_locations = sorted({l.strip().lower() for l in request.preferred_locations if l.strip()})
            if request.remote_only is not None:
                profile.remote_only = bool(request.remote_only)
            if request.seniority is not None:
                profile.seniority = request.seniority.strip().lower()
            if request.resume_text is not None:
                profile.resume_text = request.resume_text
            if request.notes is not None:
                profile.notes = [n.strip() for n in request.notes if n.strip()][:20]
            profile.updated_at = utcnow()
            session.commit()
            return profile.to_dict()

    @app.post("/api/feedback")
    def submit_feedback(request: FeedbackRequest) -> dict[str, Any]:
        with db.SessionLocal() as session:
            ensure_profile(session, request.user_id)
            if session.get(JobPosting, request.job_id) is None:
                raise HTTPException(status_code=404, detail=f"job {request.job_id!r} not found")
            existing = session.scalar(
                select(UserFeedback).where(
                    UserFeedback.user_id == request.user_id,
                    UserFeedback.job_id == request.job_id,
                )
            )
            if existing is None:
                session.add(UserFeedback(user_id=request.user_id, job_id=request.job_id, signal=request.signal))
            else:
                existing.signal = request.signal
                existing.created_at = utcnow()
            session.commit()
            return {"saved": True, "job_id": request.job_id, "signal": request.signal}

    @app.get("/api/feedback/{user_id}")
    def get_feedback(user_id: str) -> dict[str, Any]:
        with db.SessionLocal() as session:
            rows = list(session.scalars(select(UserFeedback).where(UserFeedback.user_id == user_id)))
            return {"user_id": user_id, "feedback": {r.job_id: r.signal for r in rows}}

    @app.get("/api/evals/latest")
    def get_latest_evals() -> dict[str, Any]:
        latest = cfg.evals_dir / "results" / "latest.json"
        if not latest.exists():
            raise HTTPException(status_code=404, detail="No eval report found yet. Run evals/run_evals.py.")
        return json.loads(latest.read_text(encoding="utf-8"))

    return app


app = create_app()
