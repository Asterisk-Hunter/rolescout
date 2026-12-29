"""Tool-using AI Career Agent with persistent memory, strict Pydantic outputs, and
grounded citation verification.

Supports:
- **Live Gemini mode** via ``google-genai`` SDK (native function/tool calling loop +
  ``response_schema=AgentResponse`` structured JSON output) when ``GEMINI_API_KEY`` is set.
- **Deterministic offline mode** executing the exact same tools against Postgres/SQLite
  so tests, demos, and automated evals work with zero API spend.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from pydantic import BaseModel, Field

from app.db import ChatMessage, JobPosting, UserProfile, utcnow
from app.embeddings import EmbeddingProvider
from app.ingest import KNOWN_SKILLS
from app.retrieval import search_jobs
from app.schemas import AgentResponse, CitedRecommendation, ToolCallTrace


class _GeminiAgentOutput(BaseModel):
    """LLM-facing structured output schema (excludes server-owned audit fields).

    Separating this from ``AgentResponse`` prevents ``additionalProperties`` schema
    rejection on Gemini Developer API and guarantees the model cannot spoof ``tool_trace``.
    """

    summary: str
    recommendations: list[CitedRecommendation] = Field(default_factory=list)
    updated_preferences: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)

JOB_ID_RE = re.compile(r"\b((?:seed|arbeitnow|remoteok)-[a-z0-9\-]+)\b", re.IGNORECASE)
LOCATION_HINTS: tuple[str, ...] = ("gurugram", "gurgaon", "bengaluru", "bangalore", "delhi ncr", "noida", "hyderabad", "pune", "mumbai", "chennai")


def ensure_profile(session: Session, user_id: str) -> UserProfile:
    profile = session.get(UserProfile, user_id)
    if profile is None:
        profile = UserProfile(
            user_id=user_id,
            name="Candidate",
            target_roles=["Software Engineer", "AI Engineer"],
            skills=[],
            preferred_locations=[],
            remote_only=False,
            seniority="intern",
            resume_text="",
            notes=[],
        )
        session.add(profile)
        session.commit()
    return profile


def _extract_skills_from_text(message: str) -> list[str]:
    lowered = message.lower()
    return sorted(
        {
            s
            for s in KNOWN_SKILLS
            if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", lowered)
        }
    )


class AgentToolkit:
    """Typed tool implementations exposed identically to Gemini and offline mode."""

    def __init__(self, session: Session, embedder: EmbeddingProvider, user_id: str) -> None:
        self.session = session
        self.embedder = embedder
        self.user_id = user_id
        self.traces: list[ToolCallTrace] = []
        self.verified_jobs: dict[str, JobPosting] = {}
        self.updated_preferences: list[str] = []

    def search_jobs(
        self,
        query: str,
        remote_only: bool | None = None,
        location: str | None = None,
        seniority: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        resp = search_jobs(
            self.session,
            self.embedder,
            query=query,
            mode="hybrid_rerank",
            top_k=max(1, min(12, int(top_k))),
            user_id=self.user_id,
            remote_only=remote_only,
            location=location,
            seniority=seniority,
        )
        for item in resp.results:
            row = self.session.get(JobPosting, item.job_id)
            if row is not None and row.is_active:
                self.verified_jobs[row.id] = row
        self.traces.append(
            ToolCallTrace(
                tool="search_jobs",
                args={"query": query, "remote_only": remote_only, "location": location, "seniority": seniority, "top_k": top_k},
                summary=f"Retrieved {len(resp.results)} jobs in {resp.latency_ms}ms via hybrid_rerank",
            )
        )
        return {
            "total_active_jobs": resp.total_active_jobs,
            "latency_ms": resp.latency_ms,
            "results": [r.model_dump() for r in resp.results],
        }

    def get_job_details(self, job_id: str) -> dict[str, Any]:
        row = self.session.get(JobPosting, job_id)
        if row is None or not row.is_active:
            self.traces.append(
                ToolCallTrace(tool="get_job_details", args={"job_id": job_id}, summary="Job not found or inactive")
            )
            return {"found": False, "job_id": job_id}
        self.verified_jobs[row.id] = row
        self.traces.append(
            ToolCallTrace(tool="get_job_details", args={"job_id": job_id}, summary=f"Loaded {row.title} @ {row.company}")
        )
        return {"found": True, **row.to_public_dict()}

    def save_user_preference(
        self,
        skills: list[str] | None = None,
        preferred_locations: list[str] | None = None,
        remote_only: bool | None = None,
        seniority: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        profile = ensure_profile(self.session, self.user_id)
        changes: list[str] = []
        if skills:
            merged = sorted({s.strip().lower() for s in (profile.skills or [])} | {s.strip().lower() for s in skills if s.strip()})
            profile.skills = merged
            changes.append(f"skills={merged}")
        if preferred_locations:
            merged_loc = sorted(
                {l.strip().lower() for l in (profile.preferred_locations or [])}
                | {l.strip().lower() for l in preferred_locations if l.strip()}
            )
            profile.preferred_locations = merged_loc
            changes.append(f"locations={merged_loc}")
        if remote_only is not None:
            profile.remote_only = bool(remote_only)
            changes.append(f"remote_only={profile.remote_only}")
        if seniority:
            profile.seniority = seniority.strip().lower()
            changes.append(f"seniority={profile.seniority}")
        if note and note.strip():
            profile.notes = list(profile.notes or [])[-9:] + [note.strip()]
            changes.append(f"note={note.strip()}")
        profile.updated_at = utcnow()
        self.session.commit()
        self.updated_preferences.extend(changes)
        self.traces.append(
            ToolCallTrace(
                tool="save_user_preference",
                args={"skills": skills, "preferred_locations": preferred_locations, "remote_only": remote_only, "seniority": seniority},
                summary="Saved: " + (", ".join(changes) if changes else "no changes"),
            )
        )
        return {"saved": True, "changes": changes, "profile": profile.to_dict()}

    def compare_resume_to_job(self, job_id: str, extra_skills: list[str] | None = None) -> dict[str, Any]:
        row = self.session.get(JobPosting, job_id)
        if row is None or not row.is_active:
            self.traces.append(
                ToolCallTrace(tool="compare_resume_to_job", args={"job_id": job_id}, summary="Job not found")
            )
            return {"found": False, "job_id": job_id}
        self.verified_jobs[row.id] = row
        profile = ensure_profile(self.session, self.user_id)
        candidate_skills = {s.lower() for s in (profile.skills or [])}
        candidate_skills |= {s.lower() for s in (extra_skills or [])}
        candidate_skills |= set(_extract_skills_from_text(profile.resume_text or ""))
        job_skills = sorted({s.lower() for s in (row.skills or [])})
        matched = [s for s in job_skills if s in candidate_skills]
        missing = [s for s in job_skills if s not in candidate_skills]
        coverage = round(len(matched) / max(1, len(job_skills)), 2)
        self.traces.append(
            ToolCallTrace(
                tool="compare_resume_to_job",
                args={"job_id": job_id, "extra_skills": extra_skills},
                summary=f"{int(coverage * 100)}% skill overlap with {row.company} ({len(matched)} matched, {len(missing)} missing)",
            )
        )
        return {
            "found": True,
            "job_id": row.id,
            "title": row.title,
            "company": row.company,
            "coverage_score": coverage,
            "matched_skills": matched,
            "missing_skills": missing,
        }


def verify_and_ground_response(response: AgentResponse, toolkit: AgentToolkit) -> AgentResponse:
    """Anti-hallucination guardrail: strip any recommendation citing an unverified job_id."""
    kept: list[CitedRecommendation] = []
    removed: list[str] = []
    for rec in response.recommendations:
        job = toolkit.verified_jobs.get(rec.job_id)
        if job is None:
            removed.append(rec.job_id)
            continue
        kept.append(
            CitedRecommendation(
                job_id=job.id,
                title=job.title,
                company=job.company,
                match_score=max(0.0, min(1.0, float(rec.match_score))),
                matched_skills=list(rec.matched_skills),
                missing_skills=list(rec.missing_skills),
                why_it_fits=rec.why_it_fits,
                citation_verified=True,
            )
        )
    response.recommendations = kept
    response.hallucinated_citations_removed = removed
    if not response.tool_trace:
        response.tool_trace = list(toolkit.traces)
    if not response.updated_preferences and toolkit.updated_preferences:
        response.updated_preferences = list(toolkit.updated_preferences)
    return response


def _run_offline_agent(toolkit: AgentToolkit, message: str) -> AgentResponse:
    lowered = message.lower()
    skills_found = _extract_skills_from_text(message)
    loc_hits = [loc for loc in LOCATION_HINTS if loc in lowered]
    wants_remote = any(p in lowered for p in ("remote only", "only remote", "prefer remote"))
    wants_remember = any(p in lowered for p in ("remember", "save", "prefer", "my skills"))
    wants_compare = any(p in lowered for p in ("compare", "gap", "match my", "against"))
    explicit_ids = [m.group(1) for m in JOB_ID_RE.finditer(message)]
    seniority_hint = "intern" if "intern" in lowered else ("early-career" if "junior" in lowered or "new grad" in lowered else None)

    if wants_remember or wants_remote or loc_hits:
        pref_args: dict[str, Any] = {}
        if skills_found and (wants_remember or "my skills" in lowered):
            pref_args["skills"] = skills_found
        if loc_hits and wants_remember:
            pref_args["preferred_locations"] = loc_hits
        if wants_remote:
            pref_args["remote_only"] = True
        if seniority_hint and wants_remember:
            pref_args["seniority"] = seniority_hint
        if pref_args:
            toolkit.save_user_preference(**pref_args)

    if wants_compare and explicit_ids:
        target_id = explicit_ids[0]
        cmp = toolkit.compare_resume_to_job(target_id, extra_skills=skills_found or None)
        if cmp.get("found"):
            missing = cmp["missing_skills"]
            matched = cmp["matched_skills"]
            return AgentResponse(
                summary=(
                    f"You match {int(cmp['coverage_score'] * 100)}% of the listed skills for "
                    f"{cmp['title']} at {cmp['company']} ({len(matched)} matched, {len(missing)} missing)."
                ),
                recommendations=[
                    CitedRecommendation(
                        job_id=cmp["job_id"],
                        title=cmp["title"],
                        company=cmp["company"],
                        match_score=cmp["coverage_score"],
                        matched_skills=matched,
                        missing_skills=missing,
                        why_it_fits=(
                            f"Strong overlap on {', '.join(matched[:4]) or 'core engineering'}. "
                            f"Close the gap by building hands-on evidence in {', '.join(missing[:4]) or 'domain projects'}."
                        ),
                    )
                ],
                next_steps=(
                    [f"Add a shipped artifact demonstrating: {', '.join(missing[:3])}"]
                    if missing
                    else ["You cover all listed skills — apply directly with live links."]
                ),
                tool_trace=list(toolkit.traces),
                updated_preferences=list(toolkit.updated_preferences),
                provider="offline-deterministic",
            )

    search_res = toolkit.search_jobs(
        query=message,
        remote_only=True if wants_remote else None,
        location=loc_hits[0] if loc_hits else None,
        seniority=seniority_hint,
        top_k=5,
    )
    recs: list[CitedRecommendation] = []
    for item in search_res["results"][:4]:
        score = max(0.05, min(1.0, float(item["scores"]["final_score"])))
        why_parts = []
        if item["matched_skills"]:
            why_parts.append(f"Matches your skills: {', '.join(item['matched_skills'][:4])}")
        if item["remote"]:
            why_parts.append("remote-friendly")
        else:
            why_parts.append(item["location"])
        recs.append(
            CitedRecommendation(
                job_id=item["job_id"],
                title=item["title"],
                company=item["company"],
                match_score=round(score, 2),
                matched_skills=item["matched_skills"],
                missing_skills=item["missing_skills"],
                why_it_fits=" · ".join(why_parts),
            )
        )

    summary = (
        f"Found {len(recs)} grounded matches out of {search_res['total_active_jobs']} active roles "
        f"using hybrid BM25 + vector RRF + personalized reranking ({search_res['latency_ms']}ms)."
    )
    if toolkit.updated_preferences:
        summary = "Updated your saved preferences. " + summary

    return AgentResponse(
        summary=summary,
        recommendations=recs,
        updated_preferences=list(toolkit.updated_preferences),
        next_steps=[
            "Click thumbs-up/down on any role to adapt the personalized reranker.",
            "Ask: 'Compare my skills against <job_id>' to get a skill-gap breakdown.",
        ],
        tool_trace=list(toolkit.traces),
        provider="offline-deterministic",
    )


def _run_gemini_agent(
    toolkit: AgentToolkit,
    profile: UserProfile,
    history: list[ChatMessage],
    message: str,
    *,
    api_key: str,
    model: str,
) -> AgentResponse:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    def tool_search_jobs(
        query: str,
        remote_only: bool = False,
        location: str = "",
        seniority: str = "",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search the active jobs index with hybrid semantic + keyword retrieval and reranking."""
        return toolkit.search_jobs(
            query=query,
            remote_only=True if remote_only else None,
            location=location or None,
            seniority=seniority or None,
            top_k=top_k,
        )

    def tool_get_job_details(job_id: str) -> dict[str, Any]:
        """Fetch full details for one specific active job_id."""
        return toolkit.get_job_details(job_id)

    def tool_save_user_preference(
        skills: list[str] | None = None,
        preferred_locations: list[str] | None = None,
        remote_only: bool | None = None,
        seniority: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Persist candidate skills, location, remote preference, or notes to long-term memory."""
        return toolkit.save_user_preference(
            skills=skills,
            preferred_locations=preferred_locations,
            remote_only=remote_only,
            seniority=seniority or None,
            note=note or None,
        )

    def tool_compare_resume_to_job(job_id: str, extra_skills: list[str] | None = None) -> dict[str, Any]:
        """Compare candidate profile/resume skills against a specific job_id."""
        return toolkit.compare_resume_to_job(job_id=job_id, extra_skills=extra_skills)

    history_snippet = "\n".join(f"{m.role}: {m.content[:240]}" for m in history[-6:])
    system_prompt = (
        "You are RoleScout, a concise AI career agent. "
        "Always call tools to search the live jobs index before recommending jobs. "
        "If the user shares new preferences or skills to remember, call tool_save_user_preference. "
        "NEVER invent job IDs, companies, or salaries — cite ONLY job_id values returned by tools.\n\n"
        f"Saved user profile: {json.dumps(profile.to_dict())}\n"
        f"Recent conversation:\n{history_snippet}"
    )

    # Step 1: Tool-calling pass via chat session (recommended AFC path in google-genai).
    def _call_with_retry(fn: Any) -> Any:
        for attempt in range(3):
            try:
                return fn()
            except Exception as exc:
                msg = str(exc)
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < 2:
                    time.sleep(20 * (attempt + 1))
                    continue
                raise

    chat = client.chats.create(
        model=model,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[
                tool_search_jobs,
                tool_get_job_details,
                tool_save_user_preference,
                tool_compare_resume_to_job,
            ],
            temperature=0.2,
        ),
    )
    tool_resp = _call_with_retry(lambda: chat.send_message(message))

    # Step 2: Finalize with strict Pydantic structured JSON grounded in tool outputs.
    verified_context = [j.to_public_dict() for j in toolkit.verified_jobs.values()]
    finalize_prompt = (
        f"User message: {message}\n"
        f"Draft notes from tool run: {tool_resp.text or ''}\n"
        f"Updated preferences: {toolkit.updated_preferences}\n"
        f"Verified jobs returned by tools (ONLY cite IDs from this list): "
        f"{json.dumps(verified_context[:10])}\n"
        "Return the final structured JSON response."
    )
    structured = _call_with_retry(
        lambda: client.models.generate_content(
            model=model,
            contents=finalize_prompt,
            config=types.GenerateContentConfig(
                system_instruction="Produce concise, accurate, strictly grounded career recommendations.",
                response_mime_type="application/json",
                response_schema=_GeminiAgentOutput,
                temperature=0.1,
            ),
        )
    )
    output = _GeminiAgentOutput.model_validate_json(structured.text)
    return AgentResponse(
        summary=output.summary,
        recommendations=output.recommendations,
        updated_preferences=list(toolkit.updated_preferences) or output.updated_preferences,
        next_steps=output.next_steps,
        tool_trace=list(toolkit.traces),
        provider=f"gemini:{model}",
    )


def run_career_agent(
    session: Session,
    embedder: EmbeddingProvider,
    *,
    user_id: str,
    message: str,
    gemini_api_key: str = "",
    gemini_model: str = "gemini-flash-latest",
) -> AgentResponse:
    t0 = time.perf_counter()
    profile = ensure_profile(session, user_id)
    history = list(
        session.scalars(
            select(ChatMessage)
            .where(ChatMessage.user_id == user_id)
            .order_by(ChatMessage.id.desc())
            .limit(8)
        )
    )
    history.reverse()

    toolkit = AgentToolkit(session, embedder, user_id)
    response: AgentResponse
    if gemini_api_key.strip():
        try:
            response = _run_gemini_agent(
                toolkit,
                profile,
                history,
                message,
                api_key=gemini_api_key.strip(),
                model=gemini_model,
            )
        except Exception:
            # Graceful fallback so transient quota/network issues never break the UX.
            response = _run_offline_agent(toolkit, message)
            response.provider = "offline-fallback"
    else:
        response = _run_offline_agent(toolkit, message)

    response = verify_and_ground_response(response, toolkit)
    response.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    session.add(ChatMessage(user_id=user_id, role="user", content=message, structured_payload={}))
    session.add(
        ChatMessage(
            user_id=user_id,
            role="assistant",
            content=response.summary,
            structured_payload=response.model_dump(),
        )
    )
    session.commit()
    return response
