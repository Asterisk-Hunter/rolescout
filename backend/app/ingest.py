"""Incremental jobs ingestion with content-hash deduplication and tombstoning.

Sources:
- Curated seed dataset (``backend/data/seed_jobs.json``) — deterministic for evals & demos.
- Optional live public JSON APIs (no API key or scraping hacks):
  - Arbeitnow (``https://www.arbeitnow.com/api/job-board-api``)
  - RemoteOK (``https://remoteok.com/api``)

Only new rows or rows whose SHA-256 ``content_hash`` (or ``embedding_model``) changed
are re-embedded. Jobs absent from a source's full sync snapshot are **tombstoned**
(``is_active = False``) so stale/closed roles vanish from live search results.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.db import Database, JobPosting, SyncRun, utcnow
from app.embeddings import EmbeddingProvider

KNOWN_SKILLS: tuple[str, ...] = (
    "python", "fastapi", "django", "flask", "go", "rust", "c++", "java", "javascript",
    "typescript", "react", "nextjs", "nodejs", "tailwind", "postgresql", "postgres",
    "pgvector", "sql", "redis", "docker", "kubernetes", "linux", "gcp", "aws", "cloud run",
    "nginx", "prometheus", "llm", "rag", "agents", "embeddings", "semantic search",
    "evals", "prompt engineering", "tool calling", "structured outputs", "pytorch",
    "huggingface", "duckdb", "parquet", "clickhouse", "kafka", "websockets", "playwright",
    "pytest", "sqlalchemy", "alembic", "opentelemetry", "mcp", "qiskit", "graphql",
)

HTML_TAG_RE = re.compile(r"<[^>]+>")


def strip_html(raw: str) -> str:
    return re.sub(r"\s+", " ", HTML_TAG_RE.sub(" ", raw or "")).strip()


def extract_skills(text_blob: str, existing: list[str] | None = None) -> list[str]:
    lowered = text_blob.lower()
    found = {s.strip().lower() for s in (existing or []) if s and s.strip()}
    for skill in KNOWN_SKILLS:
        if re.search(rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])", lowered):
            found.add(skill)
    return sorted(found)


def compute_content_hash(job: dict[str, Any]) -> str:
    payload = "|".join(
        [
            str(job.get("title", "")).strip(),
            str(job.get("company", "")).strip(),
            str(job.get("location", "")).strip(),
            str(job.get("description", "")).strip(),
            ",".join(sorted(s.lower() for s in (job.get("skills") or []))),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def embedding_text_for_job(job: dict[str, Any]) -> str:
    skills = ", ".join(job.get("skills") or [])
    return (
        f"{job.get('title', '')} at {job.get('company', '')}. "
        f"Location: {job.get('location', '')} ({'remote' if job.get('remote') else 'onsite'}). "
        f"Seniority: {job.get('seniority', 'early-career')}. "
        f"Skills: {skills}. "
        f"{job.get('description', '')}"
    )


def infer_seniority(title: str) -> str:
    t = title.lower()
    if any(k in t for k in ("intern", "trainee", "fellow", "new grad", "junior", "entry")):
        return "intern" if "intern" in t else "early-career"
    if any(k in t for k in ("staff", "principal", "lead", "director", "senior", "sr.")):
        return "senior"
    return "early-career"


def fetch_arbeitnow_jobs(limit: int = 30) -> list[dict[str, Any]]:
    try:
        resp = httpx.get("https://www.arbeitnow.com/api/job-board-api", timeout=15.0)
        resp.raise_for_status()
        data = resp.json().get("data") or []
    except Exception:
        return []
    items: list[dict[str, Any]] = []
    for row in data[:limit]:
        title = str(row.get("title") or "").strip()
        if not title:
            continue
        desc = strip_html(str(row.get("description") or ""))[:1800]
        tags = [str(t).lower() for t in (row.get("tags") or [])]
        slug = str(row.get("slug") or hashlib.md5(title.encode()).hexdigest()[:12])
        items.append(
            {
                "id": f"arbeitnow-{slug[:60]}",
                "external_id": slug,
                "source": "arbeitnow",
                "title": title[:200],
                "company": str(row.get("company_name") or "Unknown")[:160],
                "location": str(row.get("location") or "Remote")[:160],
                "remote": bool(row.get("remote")),
                "seniority": infer_seniority(title),
                "salary_min": None,
                "salary_max": None,
                "currency": "EUR",
                "skills": extract_skills(f"{title} {desc}", tags)[:15],
                "description": desc,
                "apply_url": str(row.get("url") or "")[:500],
                "posted_at": datetime.now(timezone.utc),
            }
        )
    return items


def fetch_remoteok_jobs(limit: int = 30) -> list[dict[str, Any]]:
    try:
        resp = httpx.get(
            "https://remoteok.com/api",
            headers={"User-Agent": "RoleScout/1.0 (+https://github.com/rolescout)"},
            timeout=15.0,
        )
        resp.raise_for_status()
        rows = resp.json()
    except Exception:
        return []
    items: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("position"):
            continue
        title = str(row.get("position") or "").strip()
        desc = strip_html(str(row.get("description") or ""))[:1800]
        ext_id = str(row.get("id") or hashlib.md5(title.encode()).hexdigest()[:12])
        tags = [str(t).lower() for t in (row.get("tags") or [])]
        items.append(
            {
                "id": f"remoteok-{ext_id[:60]}",
                "external_id": ext_id,
                "source": "remoteok",
                "title": title[:200],
                "company": str(row.get("company") or "Unknown")[:160],
                "location": str(row.get("location") or "Remote, Global")[:160],
                "remote": True,
                "seniority": infer_seniority(title),
                "salary_min": row.get("salary_min") or None,
                "salary_max": row.get("salary_max") or None,
                "currency": "USD",
                "skills": extract_skills(f"{title} {desc}", tags)[:15],
                "description": desc,
                "apply_url": str(row.get("url") or "")[:500],
                "posted_at": datetime.now(timezone.utc),
            }
        )
        if len(items) >= limit:
            break
    return items


def load_seed_jobs(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    now = datetime.now(timezone.utc)
    normalized: list[dict[str, Any]] = []
    for row in raw:
        normalized.append(
            {
                **row,
                "external_id": str(row.get("external_id") or row["id"]),
                "source": str(row.get("source") or "seed"),
                "skills": extract_skills(
                    f"{row.get('title', '')} {row.get('description', '')}",
                    list(row.get("skills") or []),
                ),
                "posted_at": now,
            }
        )
    return normalized


def sync_source_jobs(
    db: Database,
    embedder: EmbeddingProvider,
    *,
    source: str,
    jobs: list[dict[str, Any]],
    tombstone_missing: bool = True,
) -> dict[str, Any]:
    """Upsert jobs incrementally, re-embedding ONLY new/changed rows."""
    t0 = time.perf_counter()
    inserted = 0
    updated = 0
    skipped = 0
    tombstoned = 0
    now = utcnow()
    seen_ids: set[str] = set()

    with db.SessionLocal() as session:
        existing_rows = {
            row.id: row
            for row in session.scalars(select(JobPosting).where(JobPosting.source == source))
        }

        to_embed: list[tuple[dict[str, Any], str, bool]] = []  # (job, hash, is_new)
        for job in jobs:
            job_id = str(job["id"])
            seen_ids.add(job_id)
            content_hash = compute_content_hash(job)
            existing = existing_rows.get(job_id)
            if (
                existing is not None
                and existing.content_hash == content_hash
                and existing.embedding_model == embedder.model_name
                and existing.is_active
                and existing.embedding
            ):
                existing.last_seen_at = now
                skipped += 1
            else:
                to_embed.append((job, content_hash, existing is None))

        if to_embed:
            texts = [embedding_text_for_job(item[0]) for item in to_embed]
            vectors = embedder.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
            for (job, content_hash, is_new), vec in zip(to_embed, vectors):
                job_id = str(job["id"])
                if is_new:
                    row = JobPosting(
                        id=job_id,
                        external_id=str(job.get("external_id") or job_id),
                        source=source,
                        title=str(job["title"]),
                        company=str(job["company"]),
                        location=str(job.get("location") or "Remote"),
                        remote=bool(job.get("remote", False)),
                        seniority=str(job.get("seniority") or "early-career"),
                        salary_min=job.get("salary_min"),
                        salary_max=job.get("salary_max"),
                        currency=str(job.get("currency") or "INR"),
                        skills=list(job.get("skills") or []),
                        description=str(job.get("description") or ""),
                        apply_url=str(job.get("apply_url") or ""),
                        content_hash=content_hash,
                        embedding=vec,
                        embedding_model=embedder.model_name,
                        is_active=True,
                        posted_at=job.get("posted_at") or now,
                        last_seen_at=now,
                        updated_at=now,
                    )
                    session.add(row)
                    inserted += 1
                else:
                    row = existing_rows[job_id]
                    row.title = str(job["title"])
                    row.company = str(job["company"])
                    row.location = str(job.get("location") or "Remote")
                    row.remote = bool(job.get("remote", False))
                    row.seniority = str(job.get("seniority") or "early-career")
                    row.salary_min = job.get("salary_min")
                    row.salary_max = job.get("salary_max")
                    row.currency = str(job.get("currency") or "INR")
                    row.skills = list(job.get("skills") or [])
                    row.description = str(job.get("description") or "")
                    row.apply_url = str(job.get("apply_url") or "")
                    row.content_hash = content_hash
                    row.embedding = vec
                    row.embedding_model = embedder.model_name
                    row.is_active = True
                    row.last_seen_at = now
                    row.updated_at = now
                    updated += 1

                if db.is_postgres:
                    vec_literal = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
                    session.flush()
                    session.execute(
                        text("UPDATE job_postings SET embedding_vec = CAST(:v AS vector) WHERE id = :id"),
                        {"v": vec_literal, "id": job_id},
                    )

        if tombstone_missing and seen_ids:
            for row_id, row in existing_rows.items():
                if row_id not in seen_ids and row.is_active:
                    row.is_active = False
                    row.updated_at = now
                    tombstoned += 1

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        session.add(
            SyncRun(
                source=source,
                inserted=inserted,
                updated=updated,
                skipped_unchanged=skipped,
                tombstoned=tombstoned,
                embedding_model=embedder.model_name,
                duration_ms=duration_ms,
            )
        )
        session.commit()

    return {
        "source": source,
        "inserted": inserted,
        "updated": updated,
        "skipped_unchanged": skipped,
        "tombstoned": tombstoned,
        "embedding_model": embedder.model_name,
        "duration_ms": duration_ms,
    }


def index_stats(session: Session) -> dict[str, Any]:
    rows = list(session.scalars(select(JobPosting)))
    active = [r for r in rows if r.is_active]
    tombstoned = len(rows) - len(active)
    by_source: dict[str, int] = {}
    for r in active:
        by_source[r.source] = by_source.get(r.source, 0) + 1
    models = sorted({r.embedding_model for r in active if r.embedding_model})
    last_syncs = list(
        session.scalars(select(SyncRun).order_by(SyncRun.id.desc()).limit(5))
    )
    return {
        "active_jobs": len(active),
        "tombstoned_jobs": tombstoned,
        "by_source": by_source,
        "embedding_models": models,
        "recent_syncs": [
            {
                "source": s.source,
                "inserted": s.inserted,
                "updated": s.updated,
                "skipped_unchanged": s.skipped_unchanged,
                "tombstoned": s.tombstoned,
                "embedding_model": s.embedding_model,
                "duration_ms": s.duration_ms,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
            for s in last_syncs
        ],
    }
