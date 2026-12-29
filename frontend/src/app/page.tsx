"use client";

import { useEffect, useState } from "react";

const API = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const USER_ID = "demo-user";

type Tab = "agent" | "search" | "evals";
type Mode = "keyword" | "vector" | "hybrid_rrf" | "hybrid_rerank";

interface Health {
  status: string;
  db_backend: string;
  llm_mode: string;
  embedding_model: string;
  active_jobs: number;
  tombstoned_jobs: number;
}

interface Profile {
  user_id: string;
  name: string;
  target_roles: string[];
  skills: string[];
  preferred_locations: string[];
  remote_only: boolean;
  seniority: string;
  resume_text: string;
}

interface ToolTrace {
  tool: string;
  args: Record<string, unknown>;
  summary: string;
}

interface CitedRec {
  job_id: string;
  title: string;
  company: string;
  match_score: number;
  matched_skills: string[];
  missing_skills: string[];
  why_it_fits: string;
  citation_verified: boolean;
}

interface AgentResponse {
  summary: string;
  recommendations: CitedRec[];
  updated_preferences: string[];
  next_steps: string[];
  tool_trace: ToolTrace[];
  provider: string;
  hallucinated_citations_removed: string[];
  latency_ms: number;
}

interface ChatItem {
  role: "user" | "assistant";
  text: string;
  payload?: AgentResponse;
}

interface JobMatch {
  job_id: string;
  title: string;
  company: string;
  location: string;
  remote: boolean;
  seniority: string;
  skills: string[];
  matched_skills: string[];
  missing_skills: string[];
  apply_url: string;
  description_snippet: string;
  scores: {
    keyword_score: number;
    vector_score: number;
    rrf_score: number;
    personalization_boost: number;
    freshness_score: number;
    feedback_boost: number;
    final_score: number;
  };
}

interface EvalReport {
  generated_at_utc: string;
  embedding_model: string;
  llm_mode: string;
  corpus_size: number;
  retrieval: Record<
    string,
    {
      queries: number;
      recall_at_5: number;
      recall_at_10: number;
      mrr: number;
      ndcg_at_10: number;
      p95_latency_ms: number;
    }
  >;
  agent: {
    cases: number;
    tool_call_accuracy: number;
    structured_output_pass_rate: number;
    citation_groundedness: number;
    memory_persistence_rate: number;
  };
}

const MODE_LABELS: Record<Mode, string> = {
  keyword: "Keyword (BM25)",
  vector: "Dense Vector",
  hybrid_rrf: "Hybrid RRF",
  hybrid_rerank: "Hybrid + Rerank",
};

export default function HomePage() {
  const [tab, setTab] = useState<Tab>("agent");
  const [health, setHealth] = useState<Health | null>(null);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [skillsInput, setSkillsInput] = useState("");
  const [locInput, setLocInput] = useState("");
  const [remoteOnly, setRemoteOnly] = useState(false);
  const [feedback, setFeedback] = useState<Record<string, number>>({});

  // Agent state
  const [messages, setMessages] = useState<ChatItem[]>([]);
  const [chatInput, setChatInput] = useState(
    "Find me AI agent and semantic search internships in Gurugram. Remember my skills: Python, FastAPI, PostgreSQL, Docker."
  );
  const [chatBusy, setChatBusy] = useState(false);

  // Search Lab state
  const [query, setQuery] = useState("LLM agent tool calling RAG evals");
  const [mode, setMode] = useState<Mode>("hybrid_rerank");
  const [results, setResults] = useState<JobMatch[]>([]);
  const [searchMeta, setSearchMeta] = useState<{ latency: number; total: number } | null>(null);
  const [syncBusy, setSyncBusy] = useState(false);
  const [syncNote, setSyncNote] = useState("");

  // Eval Report state
  const [evals, setEvals] = useState<EvalReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function refreshAll() {
    try {
      const [hRes, pRes, fRes] = await Promise.all([
        fetch(`${API}/api/health`),
        fetch(`${API}/api/profile/${USER_ID}`),
        fetch(`${API}/api/feedback/${USER_ID}`),
      ]);
      if (hRes.ok) setHealth(await hRes.json());
      if (pRes.ok) {
        const p: Profile = await pRes.json();
        setProfile(p);
        setSkillsInput((p.skills || []).join(", "));
        setLocInput((p.preferred_locations || []).join(", "));
        setRemoteOnly(Boolean(p.remote_only));
      }
      if (fRes.ok) {
        const f = await fRes.json();
        setFeedback(f.feedback || {});
      }
      setError(null);
    } catch {
      setError(`Backend unreachable at ${API}. Start FastAPI on port 8000.`);
    }
  }

  async function runSearch(selectedMode: Mode = mode) {
    try {
      const res = await fetch(`${API}/api/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, mode: selectedMode, top_k: 8, user_id: USER_ID }),
      });
      if (!res.ok) return;
      const data = await res.json();
      setResults(data.results || []);
      setSearchMeta({ latency: data.latency_ms, total: data.total_active_jobs });
    } catch {
      setError(`Search failed against ${API}`);
    }
  }

  async function loadEvals() {
    try {
      const res = await fetch(`${API}/api/evals/latest`);
      if (res.ok) setEvals(await res.json());
    } catch {
      // ignore if eval file not yet generated
    }
  }

  useEffect(() => {
    refreshAll();
    runSearch("hybrid_rerank");
    loadEvals();
  }, []);

  async function saveProfile() {
    const res = await fetch(`${API}/api/profile/${USER_ID}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        skills: skillsInput.split(",").map((s) => s.trim()).filter(Boolean),
        preferred_locations: locInput.split(",").map((s) => s.trim()).filter(Boolean),
        remote_only: remoteOnly,
      }),
    });
    if (res.ok) {
      setProfile(await res.json());
      runSearch(mode);
    }
  }

  async function sendChat(e: React.FormEvent) {
    e.preventDefault();
    const text = chatInput.trim();
    if (!text || chatBusy) return;
    setChatBusy(true);
    setMessages((prev) => [...prev, { role: "user", text }]);
    setChatInput("");
    try {
      const res = await fetch(`${API}/api/agent/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: USER_ID, message: text }),
      });
      if (!res.ok) throw new Error("chat failed");
      const data: AgentResponse = await res.json();
      setMessages((prev) => [...prev, { role: "assistant", text: data.summary, payload: data }]);
      await refreshAll();
    } catch {
      setError("Agent request failed.");
    } finally {
      setChatBusy(false);
    }
  }

  async function sendFeedback(jobId: string, signal: 1 | -1) {
    await fetch(`${API}/api/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: USER_ID, job_id: jobId, signal }),
    });
    setFeedback((prev) => ({ ...prev, [jobId]: signal }));
    runSearch(mode);
  }

  async function syncJobs(includeLive: boolean) {
    setSyncBusy(true);
    setSyncNote("");
    try {
      const res = await fetch(`${API}/api/jobs/sync`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ include_live: includeLive, max_live_jobs: 40 }),
      });
      if (res.ok) {
        const data = await res.json();
        const summary = (data.runs || [])
          .map(
            (r: { source: string; inserted: number; updated: number; skipped_unchanged: number; tombstoned: number }) =>
              `${r.source}: +${r.inserted} ~${r.updated} skip=${r.skipped_unchanged} drop=${r.tombstoned}`
          )
          .join(" | ");
        setSyncNote(summary || "Sync complete");
        await refreshAll();
        await runSearch(mode);
      }
    } finally {
      setSyncBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
      {/* Header */}
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">RoleScout</h1>
          <p className="text-sm text-slate-400">
            AI career agent · Hybrid BM25 + pgvector RRF search · Persistent memory · Automated evals
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {health && (
            <>
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-emerald-300">
                {health.active_jobs} active jobs
              </span>
              <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 text-sky-300">
                {health.db_backend}
              </span>
              <span className="rounded-full border border-violet-500/30 bg-violet-500/10 px-3 py-1 text-violet-300">
                {health.llm_mode}
              </span>
            </>
          )}
        </div>
      </header>

      {error && (
        <div className="mb-4 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Navigation */}
      <div className="mb-6 flex gap-2">
        {(["agent", "search", "evals"] as Tab[]).map((t) => (
          <button
            key={t}
            onClick={() => {
              setTab(t);
              if (t === "evals") loadEvals();
            }}
            className={`rounded-lg px-4 py-2 text-sm font-medium transition ${
              tab === t
                ? "bg-indigo-600 text-white"
                : "border border-white/10 bg-white/5 text-slate-300 hover:bg-white/10"
            }`}
          >
            {t === "agent" ? "Agent Chat" : t === "search" ? "Search Lab" : "Eval Report"}
          </button>
        ))}
      </div>

      {/* Main layout */}
      {tab === "agent" && (
        <div className="grid gap-6 lg:grid-cols-[1fr_320px]">
          <section className="flex flex-col rounded-xl border border-white/10 bg-[#12161f] p-4">
            <div className="mb-4 min-h-[380px] max-h-[540px] space-y-4 overflow-y-auto pr-1">
              {messages.length === 0 && (
                <div className="rounded-lg border border-dashed border-white/10 p-6 text-center text-sm text-slate-400">
                  Ask RoleScout to find jobs, remember your preferences, or compare your skills against a specific{" "}
                  <code className="text-indigo-300">job_id</code> (e.g.{" "}
                  <code className="text-indigo-300">seed-elip-01</code>).
                </div>
              )}
              {messages.map((m, idx) => (
                <div
                  key={idx}
                  className={`rounded-xl p-4 ${
                    m.role === "user"
                      ? "ml-10 border border-indigo-500/30 bg-indigo-500/10"
                      : "mr-4 border border-white/10 bg-white/[0.03]"
                  }`}
                >
                  <div className="mb-1 flex items-center justify-between text-xs text-slate-400">
                    <span className="font-semibold uppercase tracking-wide">{m.role}</span>
                    {m.payload && (
                      <span>
                        {m.payload.provider} · {m.payload.latency_ms}ms
                      </span>
                    )}
                  </div>
                  <p className="text-sm leading-relaxed text-slate-100">{m.text}</p>

                  {m.payload && m.payload.tool_trace.length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {m.payload.tool_trace.map((tc, i) => (
                        <span
                          key={i}
                          title={JSON.stringify(tc.args)}
                          className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[11px] text-amber-200"
                        >
                          tool: {tc.tool} — {tc.summary}
                        </span>
                      ))}
                    </div>
                  )}

                  {m.payload && m.payload.recommendations.length > 0 && (
                    <div className="mt-3 grid gap-2 sm:grid-cols-2">
                      {m.payload.recommendations.map((rec) => (
                        <div
                          key={rec.job_id}
                          className="rounded-lg border border-white/10 bg-[#0d1018] p-3 text-xs"
                        >
                          <div className="flex items-start justify-between gap-2">
                            <div>
                              <div className="font-semibold text-white">{rec.title}</div>
                              <div className="text-slate-400">
                                {rec.company} · <code className="text-indigo-300">{rec.job_id}</code>
                              </div>
                            </div>
                            <span className="shrink-0 rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-emerald-300">
                              {Math.round(rec.match_score * 100)}%
                            </span>
                          </div>
                          <p className="mt-2 text-slate-300">{rec.why_it_fits}</p>
                          <div className="mt-2 flex items-center justify-between gap-2">
                            <span className="text-[11px] text-emerald-400">
                              {rec.citation_verified ? "verified citation" : "unverified"}
                            </span>
                            <div className="flex gap-1">
                              <button
                                onClick={() => sendFeedback(rec.job_id, 1)}
                                className={`rounded px-2 py-0.5 text-[11px] ${
                                  feedback[rec.job_id] === 1
                                    ? "bg-emerald-600 text-white"
                                    : "bg-white/5 text-slate-300 hover:bg-white/15"
                                }`}
                              >
                                Like
                              </button>
                              <button
                                onClick={() => sendFeedback(rec.job_id, -1)}
                                className={`rounded px-2 py-0.5 text-[11px] ${
                                  feedback[rec.job_id] === -1
                                    ? "bg-rose-600 text-white"
                                    : "bg-white/5 text-slate-300 hover:bg-white/15"
                                }`}
                              >
                                Skip
                              </button>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>

            <form onSubmit={sendChat} className="flex gap-2">
              <input
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="Ask RoleScout about roles, preferences, or skill gaps..."
                className="flex-1 rounded-lg border border-white/15 bg-[#0b0d12] px-3 py-2 text-sm text-white outline-none focus:border-indigo-500"
              />
              <button
                type="submit"
                disabled={chatBusy}
                className="rounded-lg bg-indigo-600 px-5 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                {chatBusy ? "Thinking..." : "Send"}
              </button>
            </form>
          </section>

          <aside className="rounded-xl border border-white/10 bg-[#12161f] p-4">
            <h2 className="mb-3 text-sm font-semibold text-white">Persistent Memory</h2>
            <div className="space-y-3 text-xs">
              <div>
                <label className="mb-1 block text-slate-400">Skills (comma-separated)</label>
                <textarea
                  rows={3}
                  value={skillsInput}
                  onChange={(e) => setSkillsInput(e.target.value)}
                  className="w-full rounded-lg border border-white/15 bg-[#0b0d12] p-2 text-white"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Preferred locations</label>
                <input
                  value={locInput}
                  onChange={(e) => setLocInput(e.target.value)}
                  className="w-full rounded-lg border border-white/15 bg-[#0b0d12] p-2 text-white"
                />
              </div>
              <label className="flex items-center gap-2 text-slate-300">
                <input
                  type="checkbox"
                  checked={remoteOnly}
                  onChange={(e) => setRemoteOnly(e.target.checked)}
                />
                Remote only
              </label>
              <button
                onClick={saveProfile}
                className="w-full rounded-lg bg-white/10 py-2 font-medium text-white hover:bg-white/20"
              >
                Save Memory
              </button>
              {profile && (
                <div className="border-t border-white/10 pt-3 text-[11px] text-slate-400">
                  Stored skills: <span className="text-slate-200">{profile.skills.length}</span> · Seniority:{" "}
                  <span className="text-slate-200">{profile.seniority}</span> · Feedback signals:{" "}
                  <span className="text-slate-200">{Object.keys(feedback).length}</span>
                </div>
              )}
            </div>
          </aside>
        </div>
      )}

      {tab === "search" && (
        <section className="rounded-xl border border-white/10 bg-[#12161f] p-4">
          <div className="mb-4 flex flex-wrap items-center gap-2">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="min-w-[260px] flex-1 rounded-lg border border-white/15 bg-[#0b0d12] px-3 py-2 text-sm text-white"
            />
            <button
              onClick={() => runSearch(mode)}
              className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500"
            >
              Search
            </button>
            <button
              onClick={() => syncJobs(false)}
              disabled={syncBusy}
              className="rounded-lg border border-white/15 bg-white/5 px-3 py-2 text-xs text-slate-200 hover:bg-white/10"
            >
              Re-sync Seed
            </button>
            <button
              onClick={() => syncJobs(true)}
              disabled={syncBusy}
              className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200 hover:bg-emerald-500/20"
            >
              Sync Live APIs
            </button>
          </div>

          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5">
              {(Object.keys(MODE_LABELS) as Mode[]).map((m) => (
                <button
                  key={m}
                  onClick={() => {
                    setMode(m);
                    runSearch(m);
                  }}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium ${
                    mode === m ? "bg-indigo-600 text-white" : "bg-white/5 text-slate-300 hover:bg-white/10"
                  }`}
                >
                  {MODE_LABELS[m]}
                </button>
              ))}
            </div>
            {searchMeta && (
              <span className="font-mono text-xs text-slate-400">
                {searchMeta.total} active jobs · {searchMeta.latency}ms
              </span>
            )}
          </div>

          {syncNote && (
            <div className="mb-4 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 font-mono text-xs text-emerald-200">
              {syncNote}
            </div>
          )}

          <div className="grid gap-3 md:grid-cols-2">
            {results.map((r) => (
              <div key={r.job_id} className="rounded-lg border border-white/10 bg-[#0d1018] p-4">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="font-semibold text-white">{r.title}</div>
                    <div className="text-xs text-slate-400">
                      {r.company} · {r.location} {r.remote ? "· Remote" : ""}
                    </div>
                  </div>
                  <span className="rounded bg-indigo-500/20 px-2 py-0.5 font-mono text-xs text-indigo-200">
                    {r.scores.final_score.toFixed(3)}
                  </span>
                </div>
                <p className="mt-2 text-xs text-slate-300">{r.description_snippet}</p>
                <div className="mt-3 grid grid-cols-4 gap-2 font-mono text-[10px] text-slate-400">
                  <div>BM25: {r.scores.keyword_score.toFixed(2)}</div>
                  <div>Vec: {r.scores.vector_score.toFixed(2)}</div>
                  <div>RRF: {r.scores.rrf_score.toFixed(2)}</div>
                  <div>Pers: {r.scores.personalization_boost.toFixed(2)}</div>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {tab === "evals" && (
        <section className="rounded-xl border border-white/10 bg-[#12161f] p-5">
          {!evals ? (
            <div className="text-sm text-slate-400">
              No eval report loaded yet. Run <code>python evals/run_evals.py</code>.
            </div>
          ) : (
            <div className="space-y-6">
              <div className="flex flex-wrap justify-between gap-2 text-xs text-slate-400">
                <span>Corpus: {evals.corpus_size} jobs · Embedder: {evals.embedding_model}</span>
                <span>Mode: {evals.llm_mode} · {evals.generated_at_utc}</span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead>
                    <tr className="border-b border-white/10 text-xs uppercase text-slate-400">
                      <th className="py-2 pr-4">Mode</th>
                      <th className="py-2 pr-4">Recall@5</th>
                      <th className="py-2 pr-4">Recall@10</th>
                      <th className="py-2 pr-4">MRR</th>
                      <th className="py-2 pr-4">NDCG@10</th>
                      <th className="py-2">p95 Latency</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono">
                    {Object.entries(evals.retrieval).map(([m, s]) => (
                      <tr key={m} className="border-b border-white/5">
                        <td className="py-2 pr-4 text-indigo-300">{m}</td>
                        <td className="py-2 pr-4">{s.recall_at_5.toFixed(3)}</td>
                        <td className="py-2 pr-4">{s.recall_at_10.toFixed(3)}</td>
                        <td className="py-2 pr-4">{s.mrr.toFixed(3)}</td>
                        <td className="py-2 pr-4">{s.ndcg_at_10.toFixed(3)}</td>
                        <td className="py-2">{s.p95_latency_ms.toFixed(1)} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="grid gap-3 sm:grid-cols-4">
                {[
                  ["Tool-call accuracy", `${(evals.agent.tool_call_accuracy * 100).toFixed(1)}%`],
                  ["Structured JSON pass", `${(evals.agent.structured_output_pass_rate * 100).toFixed(1)}%`],
                  ["Citation groundedness", `${(evals.agent.citation_groundedness * 100).toFixed(1)}%`],
                  ["Memory persistence", `${(evals.agent.memory_persistence_rate * 100).toFixed(1)}%`],
                ].map(([label, value]) => (
                  <div key={label} className="rounded-lg border border-white/10 bg-[#0d1018] p-3">
                    <div className="text-xs text-slate-400">{label}</div>
                    <div className="mt-1 font-mono text-xl font-bold text-emerald-300">{value}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
