"""Two-stage hybrid retrieval (BM25 + Dense Vector + RRF) and personalized reranking.

Supports 4 modes side-by-side so both the UI and eval harness can measure every stage:
- ``keyword``        BM25-style lexical scoring (title/skills/company weighted higher)
- ``vector``         Dense cosine similarity over 768-dim embeddings
- ``hybrid_rrf``     Reciprocal Rank Fusion (k=60) combining keyword and vector ranks
- ``hybrid_rerank``  RRF top-K reranked with profile skills, location/remote, seniority,
                     freshness, and explicit thumbs-up/down feedback affinity
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import JobPosting, UserFeedback, UserProfile
from app.embeddings import EmbeddingProvider, cosine_similarity
from app.schemas import JobMatchResult, RetrievalMode, ScoreBreakdown, SearchResponse

TOKEN_RE = re.compile(r"[a-z0-9\+\#\.]{2,}")
RRF_K = 60.0

STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "you", "your",
        "our", "will", "have", "has", "can", "but", "not", "all", "into", "over",
        "using", "build", "work", "looking", "role", "want", "find", "need", "show",
    }
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall((text or "").lower()) if t not in STOPWORDS]


def _compute_bm25_scores(query: str, jobs: list[JobPosting]) -> dict[str, float]:
    q_tokens = tokenize(query)
    if not q_tokens or not jobs:
        return {j.id: 0.0 for j in jobs}

    docs: list[Counter[str]] = []
    lengths: list[float] = []
    df: Counter[str] = Counter()

    for job in jobs:
        # Field weighting: title & skills matter more than raw body text.
        weighted_text = " ".join(
            [
                (job.title + " ") * 3,
                (" ".join(job.skills or []) + " ") * 3,
                (job.company + " ") * 2,
                (job.location + " ") * 2,
                job.description or "",
            ]
        )
        toks = tokenize(weighted_text)
        counts = Counter(toks)
        docs.append(counts)
        lengths.append(float(len(toks) or 1))
        for term in counts:
            df[term] += 1

    n_docs = float(len(jobs))
    avgdl = sum(lengths) / n_docs if n_docs else 1.0
    k1 = 1.5
    b = 0.75

    scores: dict[str, float] = {}
    for job, counts, dl in zip(jobs, docs, lengths):
        score = 0.0
        for term in q_tokens:
            tf = float(counts.get(term, 0))
            if tf <= 0.0:
                continue
            doc_freq = float(df.get(term, 0))
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        scores[job.id] = score
    return scores


def _normalize_scores(raw: dict[str, float]) -> dict[str, float]:
    if not raw:
        return {}
    hi = max(raw.values())
    if hi <= 1e-12:
        return {k: 0.0 for k in raw}
    return {k: max(0.0, v) / hi for k, v in raw.items()}


def _freshness_score(posted_at: datetime | None) -> float:
    if posted_at is None:
        return 0.5
    if posted_at.tzinfo is None:
        posted_at = posted_at.replace(tzinfo=timezone.utc)
    age_days = max(0.0, (datetime.now(timezone.utc) - posted_at).total_seconds() / 86400.0)
    return math.exp(-age_days / 30.0)


def _location_matches(job: JobPosting, preferred: list[str]) -> bool:
    if not preferred:
        return False
    hay = f"{job.location} {'remote' if job.remote else ''}".lower()
    for pref in preferred:
        p = pref.strip().lower()
        if not p:
            continue
        if p in hay:
            return True
        if p in ("gurugram", "gurgaon", "delhi ncr") and any(
            alias in hay for alias in ("gurugram", "gurgaon", "delhi ncr", "noida")
        ):
            return True
        if p in ("bengaluru", "bangalore") and any(
            alias in hay for alias in ("bengaluru", "bangalore")
        ):
            return True
    return False


def _seniority_boost(job_seniority: str, user_seniority: str | None) -> float:
    if not user_seniority:
        return 0.0
    j = job_seniority.lower()
    u = user_seniority.lower()
    if j == u:
        return 0.08
    if u == "intern" and j == "early-career":
        return 0.03
    if u == "intern" and j == "senior":
        return -0.18
    if u == "early-career" and j == "senior":
        return -0.14
    return 0.0


def search_jobs(
    session: Session,
    embedder: EmbeddingProvider,
    *,
    query: str,
    mode: RetrievalMode = "hybrid_rerank",
    top_k: int = 10,
    user_id: str = "demo-user",
    remote_only: bool | None = None,
    location: str | None = None,
    seniority: str | None = None,
    override_skills: list[str] | None = None,
    override_locations: list[str] | None = None,
    override_seniority: str | None = None,
    override_remote_only: bool | None = None,
) -> SearchResponse:
    t0 = time.perf_counter()
    all_active = list(session.scalars(select(JobPosting).where(JobPosting.is_active.is_(True))))
    total_active = len(all_active)

    # Hard metadata filters when explicitly requested on the search call.
    candidates = all_active
    if remote_only is True:
        candidates = [j for j in candidates if j.remote]
    if location:
        loc_list = [location]
        filtered = [j for j in candidates if _location_matches(j, loc_list)]
        if filtered:
            candidates = filtered
    if seniority:
        sen = seniority.strip().lower()
        filtered = [j for j in candidates if j.seniority.lower() == sen]
        if filtered:
            candidates = filtered

    if not candidates:
        return SearchResponse(
            query=query,
            mode=mode,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            total_active_jobs=total_active,
            results=[],
        )

    # Load user memory + feedback signals for personalization.
    profile = session.get(UserProfile, user_id)
    user_skills = {
        s.strip().lower()
        for s in (
            override_skills
            if override_skills is not None
            else (profile.skills if profile else [])
        )
        if s and s.strip()
    }
    pref_locations = (
        override_locations
        if override_locations is not None
        else (list(profile.preferred_locations or []) if profile else [])
    )
    pref_seniority = (
        override_seniority
        if override_seniority is not None
        else (seniority or (profile.seniority if profile else None))
    )
    pref_remote_only = (
        override_remote_only
        if override_remote_only is not None
        else (bool(profile.remote_only) if profile else False)
    )

    feedback_rows = list(
        session.scalars(select(UserFeedback).where(UserFeedback.user_id == user_id))
    )
    feedback_by_job = {f.job_id: int(f.signal) for f in feedback_rows}
    job_by_id = {j.id: j for j in candidates}
    liked_skill_weights: Counter[str] = Counter()
    for f in feedback_rows:
        j = job_by_id.get(f.job_id)
        if j is not None:
            for sk in j.skills or []:
                liked_skill_weights[sk.lower()] += int(f.signal)

    # Stage 1a: Lexical BM25
    bm25_raw = _compute_bm25_scores(query, candidates)
    bm25_norm = _normalize_scores(bm25_raw)

    # Stage 1b: Dense vector cosine similarity
    query_vec = np.asarray(
        embedder.embed_texts([query], task_type="RETRIEVAL_QUERY")[0], dtype=np.float32
    )
    vec_raw: dict[str, float] = {}
    for job in candidates:
        vec_raw[job.id] = cosine_similarity(query_vec, job.embedding or [])
    vec_norm = _normalize_scores(vec_raw)

    # Rank lists for RRF
    kw_ranked = sorted(candidates, key=lambda j: bm25_raw[j.id], reverse=True)
    vec_ranked = sorted(candidates, key=lambda j: vec_raw[j.id], reverse=True)
    kw_rank_map = {j.id: idx + 1 for idx, j in enumerate(kw_ranked)}
    vec_rank_map = {j.id: idx + 1 for idx, j in enumerate(vec_ranked)}

    rrf_raw: dict[str, float] = {}
    for job in candidates:
        rrf_raw[job.id] = (
            1.0 / (RRF_K + kw_rank_map[job.id]) + 1.0 / (RRF_K + vec_rank_map[job.id])
        )
    rrf_norm = _normalize_scores(rrf_raw)

    # Stage 2: Score assembly & optional personalized reranking
    scored: list[tuple[JobPosting, ScoreBreakdown, list[str], list[str]]] = []
    for job in candidates:
        job_skills = [s.lower() for s in (job.skills or [])]
        matched = sorted(s for s in job_skills if s in user_skills)
        missing = sorted(s for s in job_skills if s not in user_skills)[:6]
        skill_overlap = (len(matched) / max(1, min(len(job_skills), len(user_skills) or 1))) if user_skills else 0.0
        freshness = _freshness_score(job.posted_at)

        loc_boost = 0.0
        if pref_locations:
            loc_boost += 0.08 if _location_matches(job, pref_locations) else -0.01
        if pref_remote_only:
            loc_boost += 0.06 if job.remote else -0.03
        sen_boost = _seniority_boost(job.seniority, pref_seniority) * 0.5
        personalization = 0.14 * skill_overlap + loc_boost + sen_boost

        explicit_fb = feedback_by_job.get(job.id, 0)
        affinity = sum(liked_skill_weights.get(sk, 0) for sk in job_skills)
        fb_boost = 0.25 * explicit_fb + max(-0.08, min(0.08, 0.02 * affinity))

        if mode == "keyword":
            final = bm25_norm[job.id]
        elif mode == "vector":
            final = vec_norm[job.id]
        elif mode == "hybrid_rrf":
            final = rrf_norm[job.id]
        else:  # hybrid_rerank
            final = 0.78 * rrf_norm[job.id] + personalization + 0.04 * freshness + fb_boost

        breakdown = ScoreBreakdown(
            keyword_score=round(bm25_norm[job.id], 4),
            vector_score=round(vec_norm[job.id], 4),
            rrf_score=round(rrf_norm[job.id], 4),
            personalization_boost=round(personalization, 4),
            freshness_score=round(freshness, 4),
            feedback_boost=round(fb_boost, 4),
            final_score=round(final, 4),
        )
        scored.append((job, breakdown, matched, missing))

    scored.sort(key=lambda item: item[1].final_score, reverse=True)
    results: list[JobMatchResult] = []
    for job, breakdown, matched, missing in scored[:top_k]:
        snippet = job.description[:220] + ("..." if len(job.description) > 220 else "")
        results.append(
            JobMatchResult(
                job_id=job.id,
                title=job.title,
                company=job.company,
                location=job.location,
                remote=job.remote,
                seniority=job.seniority,
                salary_min=job.salary_min,
                salary_max=job.salary_max,
                currency=job.currency,
                skills=list(job.skills or []),
                matched_skills=matched,
                missing_skills=missing,
                apply_url=job.apply_url,
                description_snippet=snippet,
                scores=breakdown,
            )
        )

    return SearchResponse(
        query=query,
        mode=mode,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        total_active_jobs=total_active,
        results=results,
    )
