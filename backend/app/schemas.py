"""Pydantic schemas for strict structured agent outputs and API contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


RetrievalMode = Literal["keyword", "vector", "hybrid_rrf", "hybrid_rerank"]


class ScoreBreakdown(BaseModel):
    keyword_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    personalization_boost: float = 0.0
    freshness_score: float = 0.0
    feedback_boost: float = 0.0
    final_score: float = 0.0


class JobMatchResult(BaseModel):
    job_id: str
    title: str
    company: str
    location: str
    remote: bool
    seniority: str
    salary_min: int | None = None
    salary_max: int | None = None
    currency: str = "INR"
    skills: list[str] = Field(default_factory=list)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    apply_url: str = ""
    description_snippet: str = ""
    scores: ScoreBreakdown


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=10, ge=1, le=50)
    user_id: str = "demo-user"
    remote_only: bool | None = None
    location: str | None = None
    seniority: str | None = None


class SearchResponse(BaseModel):
    query: str
    mode: RetrievalMode
    latency_ms: float
    total_active_jobs: int
    results: list[JobMatchResult]


class ToolCallTrace(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""


class CitedRecommendation(BaseModel):
    job_id: str
    title: str
    company: str
    match_score: float = Field(ge=0.0, le=1.0)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    why_it_fits: str
    citation_verified: bool = True


class AgentResponse(BaseModel):
    """Strict structured output emitted by the career agent on every turn."""

    summary: str
    recommendations: list[CitedRecommendation] = Field(default_factory=list)
    updated_preferences: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    tool_trace: list[ToolCallTrace] = Field(default_factory=list)
    provider: str = "offline-deterministic"
    hallucinated_citations_removed: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class ChatRequest(BaseModel):
    user_id: str = "demo-user"
    message: str = Field(min_length=1, max_length=2000)


class ProfileUpdateRequest(BaseModel):
    name: str | None = None
    target_roles: list[str] | None = None
    skills: list[str] | None = None
    preferred_locations: list[str] | None = None
    remote_only: bool | None = None
    seniority: str | None = None
    resume_text: str | None = None
    notes: list[str] | None = None


class FeedbackRequest(BaseModel):
    user_id: str = "demo-user"
    job_id: str
    signal: Literal[-1, 1]


class SyncRequest(BaseModel):
    include_live: bool = False
    max_live_jobs: int = Field(default=60, ge=10, le=200)
