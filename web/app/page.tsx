"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ApprovalCheckpoint } from "../components/ApprovalCheckpoint";
import {
  BrandMark,
  IconArrowRight,
  IconBookOpen,
  IconChevronRight,
  IconDatabase,
  IconGitBranch,
  IconGrid,
  IconHistory,
  IconMessage,
  IconSearch,
  IconSidebarLeft,
  IconSparkle,
  IconTable,
  SourceKindGlyph,
} from "../components/Icons";
import { InvestigationRail } from "../components/InvestigationRail";
import { MessageStream } from "../components/MessageStream";
import { PromptComposer } from "../components/PromptComposer";
import { Sidebar } from "../components/Sidebar";
import { errorText, streamPost } from "../lib/sse";
import {
  detectSourceKind,
  formatSourceLabel,
  type Action,
  type Citation,
  type Msg,
  type SourceItem,
  type ThreadSummary,
  type TraceEvent,
} from "../lib/types";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const MAX_PDF_BYTES = 20 * 1_000_000;
const ORB_VIDEO =
  "https://d2ol7oe51mr4n9.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/e60fda56-4e48-4de7-aa00-67baf73d7fa1.mp4";

type Session = { user_id: string; token: string };
type ViewMode = "chat" | "overview";

const SESSION_KEY = "rp-session";
const THREADS_KEY = "rp-threads";
const SOURCES_KEY = "rp-sources";

/** Signed session saved by the backend; discarded when missing, malformed or expired. */
function readSession(): Session | null {
  try {
    const raw = localStorage.getItem(SESSION_KEY);
    if (!raw) return null;
    const s = JSON.parse(raw) as Partial<Session>;
    if (!s.user_id || !s.token) return null;
    const exp = Number(s.token.split(".")[1]);
    if (!Number.isFinite(exp) || exp * 1000 <= Date.now()) return null;
    return { user_id: s.user_id, token: s.token };
  } catch {
    return null;
  }
}

async function createSession(): Promise<Session> {
  const res = await fetch(`${API}/auth/session`, { method: "POST" });
  if (!res.ok) throw new Error(await errorText(res));
  const data = (await res.json()) as Partial<Session>;
  if (!data.user_id || !data.token) throw new Error("Invalid session response");
  return { user_id: data.user_id, token: data.token };
}

function readStored<T>(key: string): T | null {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : null;
  } catch {
    return null;
  }
}

function formatWhen(ts: number): string {
  const d = new Date(ts);
  const now = new Date();
  const time = d.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  if (d.toDateString() === now.toDateString()) return `Today, ${time}`;
  return `${d.toLocaleDateString(undefined, { month: "short", day: "numeric" })}, ${time}`;
}

const STARTERS = [
  {
    title: "Compare sources",
    hint: "Cross-document synthesis",
    prompt:
      "Compare the key claims and methods across my indexed sources, and cite the source for each point",
    tone: "ico-blue",
    icon: IconBookOpen,
  },
  {
    title: "Cited summary",
    hint: "Findings with quotes",
    prompt:
      "Summarize the main findings, trade-offs and open questions from my sources, with an exact citation for every claim",
    tone: "ico-violet",
    icon: IconSparkle,
  },
  {
    title: "Comparison table",
    hint: "Structured report",
    prompt:
      "Build a comparison table of the key points across my sources, with a citation for each row",
    tone: "ico-indigo",
    icon: IconTable,
  },
];

/** The four graph nodes in backend/app/graph; shown in the status pill tooltip. */
const AGENT_PIPELINE = "Supervisor → Researcher → Analyst → Writer";

export default function Home() {
  const [session, setSession] = useState<Session | null>(null);
  const [sessionError, setSessionError] = useState("");
  const [threadId, setThreadId] = useState("");
  const user = session?.user_id ?? "";
  const token = session?.token ?? "";
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [sources, setSources] = useState<SourceItem[]>([]);
  const [trail, setTrail] = useState<TraceEvent[]>([]);
  const [liveText, setLiveText] = useState("");
  const [pending, setPending] = useState<Action[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [input, setInput] = useState("");
  const [citation, setCitation] = useState<Citation | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [railOpen, setRailOpen] = useState(false);
  const [railTab, setRailTab] = useState<"evidence" | "trace">("evidence");
  const [mode, setMode] = useState<ViewMode>("chat");
  const [search, setSearch] = useState("");
  const [greeting, setGreeting] = useState("Hello");

  const abortRef = useRef<AbortController | null>(null);
  const scrollEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setThreadId(crypto.randomUUID());
    const h = new Date().getHours();
    setGreeting(h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening");

    let cancelled = false;
    const saved = readSession();
    async function boot() {
      if (saved) {
        if (cancelled) return;
        setSession(saved);
        const storedThreads = readStored<ThreadSummary[]>(THREADS_KEY);
        if (Array.isArray(storedThreads)) setThreads(storedThreads);
        const storedSources = readStored<SourceItem[]>(SOURCES_KEY);
        if (Array.isArray(storedSources)) setSources(storedSources);
        return;
      }
      // New session (first visit or expired token): old browser state belonged to the old user.
      localStorage.removeItem(THREADS_KEY);
      localStorage.removeItem(SOURCES_KEY);
      try {
        const fresh = await createSession();
        localStorage.setItem(SESSION_KEY, JSON.stringify(fresh));
        if (!cancelled) setSession(fresh);
      } catch (e) {
        if (!cancelled) setSessionError((e as Error).message);
      }
    }
    void boot();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!user) return;
    try {
      localStorage.setItem(THREADS_KEY, JSON.stringify(threads));
    } catch {
      /* storage full or unavailable: history stays in memory */
    }
  }, [threads, user]);

  useEffect(() => {
    if (!user) return;
    try {
      localStorage.setItem(SOURCES_KEY, JSON.stringify(sources));
    } catch {
      /* storage full or unavailable: source list stays in memory */
    }
  }, [sources, user]);

  // Hydrate the knowledge base from GET /documents: the server is the source of
  // truth for indexed chunks, so sources ingested in another tab or an older
  // browser state still appear. Fail silently when the document store is absent.
  useEffect(() => {
    if (!token) return;
    let cancelled = false;
    async function hydrateDocuments() {
      try {
        const res = await fetch(`${API}/documents`, {
          headers: { Authorization: `Bearer ${token}` },
        });
        if (!res.ok) return;
        const docs = (await res.json()) as Array<{
          doc_id: string;
          source: string;
          chunks: number;
        }>;
        if (!Array.isArray(docs) || cancelled) return;
        setSources((prev) => {
          const knownDocIds = new Set(
            prev.map((s) => s.docId).filter((x): x is string => Boolean(x))
          );
          const knownSources = new Set(prev.map((s) => s.source));
          const extras: SourceItem[] = docs
            .filter((d) => !knownDocIds.has(d.doc_id) && !knownSources.has(d.source))
            .map((d) => ({
              id: d.doc_id,
              docId: d.doc_id,
              source: d.source,
              label: formatSourceLabel(d.source),
              kind: detectSourceKind(d.source),
              chunks: d.chunks ?? 0,
              status: "ready" as const,
              addedAt: Date.now(),
            }));
          return extras.length ? [...prev, ...extras] : prev;
        });
      } catch {
        /* API offline or document store unavailable: local source list still works */
      }
    }
    void hydrateDocuments();
    return () => {
      cancelled = true;
    };
  }, [token]);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [msgs, trail.length, busy, pending]);

  const syncThread = useCallback((id: string, nextMsgs: Msg[]) => {
    if (nextMsgs.length === 0) return;
    const firstUser = nextMsgs.find((m) => m.role === "user")?.text ?? "Untitled inquiry";
    const title = firstUser.length > 44 ? `${firstUser.slice(0, 44)}…` : firstUser;
    setThreads((prev) => {
      const filtered = prev.filter((t) => t.id !== id);
      return [{ id, title, updatedAt: Date.now(), msgs: nextMsgs }, ...filtered].slice(0, 20);
    });
  }, []);

  const appendMsg = useCallback(
    (msg: Msg, targetThread: string) => {
      setMsgs((prev) => {
        const next = [...prev, msg];
        syncThread(targetThread, next);
        return next;
      });
    },
    [syncThread]
  );

  async function ingest(form: FormData, source: string) {
    if (!user || !token) return;
    const itemId = crypto.randomUUID();
    const label = formatSourceLabel(source);
    const kind = detectSourceKind(source);

    setSources((prev) => [
      {
        id: itemId,
        source,
        label,
        kind,
        chunks: null,
        status: "adding",
        addedAt: Date.now(),
      },
      ...prev,
    ]);

    try {
      const res = await fetch(`${API}/ingest`, {
        method: "POST",
        headers: { Authorization: `Bearer ${token}` },
        body: form,
      });
      if (!res.ok) throw new Error(await errorText(res));
      const data = await res.json();
      setSources((prev) =>
        prev.map((s) =>
          s.id === itemId
            ? {
                ...s,
                docId: data.doc_id,
                source: data.source ?? source,
                label: formatSourceLabel(data.source ?? source),
                chunks: data.chunks ?? 0,
                status: "ready",
              }
            : s
        )
      );
    } catch (e) {
      setSources((prev) =>
        prev.map((s) =>
          s.id === itemId ? { ...s, status: "error", error: (e as Error).message } : s
        )
      );
    }
  }

  function removeSource(id: string) {
    const target = sources.find((s) => s.id === id);
    setSources((prev) => prev.filter((s) => s.id !== id));
    if (target?.docId && token) {
      void fetch(`${API}/documents/${encodeURIComponent(target.docId)}`, {
        method: "DELETE",
        headers: { Authorization: `Bearer ${token}` },
      }).catch(() => {
        /* list stays in sync even if the delete request fails */
      });
    }
  }

  function handleIngestUrl(url: string) {
    if (!/^https?:\/\//i.test(url)) {
      const id = crypto.randomUUID();
      setSources((prev) => [
        {
          id,
          source: url,
          label: url,
          kind: "web",
          chunks: null,
          status: "error",
          error: "URL must start with http:// or https://",
          addedAt: Date.now(),
        },
        ...prev,
      ]);
      return;
    }
    const form = new FormData();
    form.append("url", url);
    void ingest(form, url);
  }

  function handleIngestFile(file: File) {
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      const id = crypto.randomUUID();
      setSources((prev) => [
        {
          id,
          source: file.name,
          label: file.name,
          kind: "pdf",
          chunks: null,
          status: "error",
          error: "Only PDF files are supported",
          addedAt: Date.now(),
        },
        ...prev,
      ]);
      return;
    }
    if (file.size > MAX_PDF_BYTES) {
      const id = crypto.randomUUID();
      setSources((prev) => [
        {
          id,
          source: file.name,
          label: file.name,
          kind: "pdf",
          chunks: null,
          status: "error",
          error: "PDF exceeds the 20 MB limit",
          addedAt: Date.now(),
        },
        ...prev,
      ]);
      return;
    }
    const form = new FormData();
    form.append("file", file);
    void ingest(form, file.name);
  }

  async function runStream(path: string, body: object, activeThread: string) {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setBusy(true);
    setLiveText("");
    const events: TraceEvent[] = [];
    setTrail([]);
    setRailTab("trace");
    if (window.innerWidth >= 1220) {
      setRailOpen(true);
    }

    let runId: string | undefined;
    try {
      const headers: Record<string, string> = token ? { Authorization: `Bearer ${token}` } : {};
      for await (const { event, data } of streamPost(
        API + path,
        body,
        controller.signal,
        headers
      )) {
        if (event === "run") {
          runId = data.run_id;
        } else if (event === "step") {
          events.push({ node: data.node, next: data.next });
          setTrail([...events]);
        } else if (event === "token") {
          setLiveText((prev) => (prev + data.text).slice(-600));
        } else if (event === "approval") {
          setPending(data.actions);
        } else if (event === "done") {
          appendMsg(
            {
              id: crypto.randomUUID(),
              role: "assistant",
              report: data.report ?? undefined,
              text: data.message,
              runId,
              steps: [...events],
              timestamp: Date.now(),
            },
            activeThread
          );
          if (data.report?.findings?.length) {
            setRailTab("evidence");
          }
        } else if (event === "error") {
          appendMsg(
            {
              id: crypto.randomUUID(),
              role: "assistant",
              text: `Something went wrong: ${data.detail}`,
              timestamp: Date.now(),
            },
            activeThread
          );
        }
      }
    } catch (e) {
      if ((e as Error).name === "AbortError") {
        appendMsg(
          {
            id: crypto.randomUUID(),
            role: "assistant",
            text: "Streaming stopped by user.",
            steps: [...events],
            timestamp: Date.now(),
          },
          activeThread
        );
      } else {
        appendMsg(
          {
            id: crypto.randomUUID(),
            role: "assistant",
            text: `Connection error: ${(e as Error).message}`,
            timestamp: Date.now(),
          },
          activeThread
        );
      }
    } finally {
      setBusy(false);
      setLiveText("");
      abortRef.current = null;
    }
  }

  function submitPrompt() {
    const q = input.trim();
    if (!q || busy || !user || !token) return;
    setInput("");
    setCitation(null);
    setMode("chat");
    const currentThread = threadId;
    appendMsg(
      { id: crypto.randomUUID(), role: "user", text: q, timestamp: Date.now() },
      currentThread
    );
    void runStream("/chat", { thread_id: currentThread, message: q }, currentThread);
  }

  function handleStop() {
    abortRef.current?.abort();
  }

  function handleDecide(decision: "approve" | "reject") {
    if (!pending) return;
    const actions = pending;
    setPending(null);
    void runStream(
      "/approve",
      {
        thread_id: threadId,
        decisions: actions.map(() => decision),
      },
      threadId
    );
  }

  function startNewThread() {
    abortRef.current?.abort();
    setThreadId(crypto.randomUUID());
    setMsgs([]);
    setTrail([]);
    setPending(null);
    setCitation(null);
    setLiveText("");
    setBusy(false);
    setMode("chat");
    if (window.innerWidth < 960) setSidebarOpen(false);
  }

  function selectThread(id: string) {
    const found = threads.find((t) => t.id === id);
    if (!found) return;
    abortRef.current?.abort();
    setThreadId(found.id);
    setMsgs(found.msgs);
    setTrail([]);
    setPending(null);
    setCitation(null);
    setBusy(false);
    setMode("chat");
    if (window.innerWidth < 960) setSidebarOpen(false);
  }

  function openCitation(c: Citation) {
    setCitation(c);
    setRailTab("evidence");
    setRailOpen(true);
  }

  function toggleRail(tab: "evidence" | "trace") {
    if (railOpen && railTab === tab) {
      setRailOpen(false);
    } else {
      setRailTab(tab);
      setRailOpen(true);
    }
  }

  const latestReport =
    [...msgs].reverse().find((m) => m.report)?.report ??
    [...threads]
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .flatMap((t) => [...t.msgs].reverse())
      .find((m) => m.report)?.report;
  const readySources = sources.filter((s) => s.status === "ready").length;
  const indexedChunks = sources.reduce((sum, s) => sum + (s.chunks ?? 0), 0);
  const query = search.trim().toLowerCase();
  const filteredThreads = query
    ? threads.filter(
        (t) =>
          t.title.toLowerCase().includes(query) ||
          t.msgs.some((m) => m.text?.toLowerCase().includes(query))
      )
    : threads;
  const recentThreads = filteredThreads.slice(0, 4);
  const showWelcome = mode === "chat" && msgs.length === 0 && !busy;
  const showThread = mode === "chat" && (msgs.length > 0 || busy);

  return (
    <div
      className={`app-shell ${sidebarOpen ? "has-sidebar" : "no-sidebar"} ${railOpen ? "has-rail" : "no-rail"}`}
    >
      <nav className="ref-rail" aria-label="Primary">
        <button
          type="button"
          className="rail-logo"
          onClick={() => {
            setMode("chat");
            setSidebarOpen(false);
          }}
          aria-label="ResearchPilot home"
          title="ResearchPilot"
        >
          <BrandMark size={20} />
        </button>
        <div className="rail-sep" aria-hidden="true" />
        <div className="rail-group">
          <button
            type="button"
            className={`rtile ${showWelcome && !sidebarOpen ? "is-active" : ""}`}
            onClick={() => {
              if (msgs.length > 0 || mode !== "chat") startNewThread();
              else setSidebarOpen(false);
            }}
            aria-label="New chat"
            title="New chat"
          >
            <IconMessage size={15} />
          </button>
          <button
            type="button"
            className={`rtile ${sidebarOpen ? "is-active" : ""}`}
            onClick={() => setSidebarOpen((v) => !v)}
            aria-label="Sources and conversation history"
            aria-expanded={sidebarOpen}
            title="Sources & history"
          >
            <IconDatabase size={15} />
          </button>
          <button
            type="button"
            className={`rtile ${mode === "overview" ? "is-active" : ""}`}
            onClick={() => {
              setMode("overview");
              setSidebarOpen(false);
            }}
            aria-label="Workspace overview"
            title="Workspace overview"
          >
            <IconGrid size={15} />
          </button>
        </div>
      </nav>

      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        user={user}
        sources={sources}
        onIngestUrl={handleIngestUrl}
        onIngestFile={handleIngestFile}
        onRemoveSource={removeSource}
        threads={threads}
        activeThreadId={threadId}
        onSelectThread={selectThread}
        onNewThread={startNewThread}
      />

      <div className="main-column">
        <div className="ref-glow" aria-hidden="true" />

        <header className="topbar ref-topbar">
          <div className="topbar-left crumbs">
            <button
              type="button"
              className="tile-btn"
              onClick={() => setSidebarOpen((v) => !v)}
              aria-label="Toggle sources and history panel"
              aria-expanded={sidebarOpen}
              title="Sources & history"
            >
              <IconSidebarLeft size={15} />
            </button>
            <span className="crumb">Home</span>
            <span className="crumb-sep" aria-hidden="true">
              <IconChevronRight size={9} />
            </span>
            <span className="crumb cur" aria-current="page">
              {mode === "overview"
                ? "Overview"
                : showThread
                  ? "Research Thread"
                  : "New Research"}
            </span>
            {sessionError && (
              <span className="crumb-error" role="alert">
                Session unavailable: {sessionError}
              </span>
            )}
          </div>

          <div className="topbar-right tools">
            <label className="ref-search glass">
              <IconSearch size={12} />
              <input
                type="search"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search conversations…"
                aria-label="Search conversation titles and messages"
              />
            </label>
            <button
              type="button"
              className={`glass-tool ${railOpen && railTab === "trace" ? "is-active" : ""}`}
              onClick={() => toggleRail("trace")}
              aria-label="Toggle agent trace"
              title="Agent trace"
            >
              <IconGitBranch size={14} />
              {busy && <span className="rail-live-dot" />}
            </button>
            <button
              type="button"
              className={`glass-tool ${railOpen && railTab === "evidence" ? "is-active" : ""}`}
              onClick={() => toggleRail("evidence")}
              aria-label="Toggle evidence inspector"
              title="Evidence & citations"
            >
              <IconBookOpen size={14} />
            </button>
            <span
              className="topbar-avatar"
              title={
                sessionError
                  ? "Session unavailable"
                  : user
                    ? `Session ${user.slice(0, 8)}`
                    : "Connecting…"
              }
              aria-label="Account session"
            >
              {user ? user.slice(0, 1).toUpperCase() : "•"}
            </span>
          </div>
        </header>

        <div className="subbar">
          <div className="modes" role="tablist" aria-label="View mode">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "chat"}
              className={`mode ${mode === "chat" ? "is-on" : ""}`}
              onClick={() => setMode("chat")}
            >
              Chat Mode
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "overview"}
              className={`mode ${mode === "overview" ? "is-on" : ""}`}
              onClick={() => setMode("overview")}
            >
              Overview
            </button>
          </div>
          <div
            className={`agents ${busy ? "is-live" : ""}`}
            role="status"
            aria-live="polite"
            title={
              busy
                ? `${AGENT_PIPELINE} — streaming live agent steps`
                : `Hybrid vector + BM25 retrieval · ${AGENT_PIPELINE}`
            }
          >
            <span className="dot" />
            <span className="agents-label">
              {busy
                ? "Research steps"
                : readySources > 0
                  ? "Sources indexed"
                  : "Knowledge base empty"}
            </span>
            <span className="count">{busy ? Math.max(trail.length, 1) : readySources}</span>
          </div>
        </div>

        <main className="canvas-scroll">
          {mode === "overview" ? (
            <section className="overview-stage" aria-label="Workspace overview">
              <div className="overview-inner">
                <p className="greet">Knowledge base overview</p>
                <h1 className="title">Your RAG workspace at a glance</h1>
                <p className="sub">
                  Indexed sources, research threads and the latest citation-verified report.
                  Retrieval runs over this session&apos;s working set only.
                </p>

                <div className="stat-grid">
                  <div className="stat-card">
                    <span>Indexed sources</span>
                    <strong>{readySources}</strong>
                    <small>
                      {sources.length} in working set · {indexedChunks.toLocaleString()} chunks (vector + BM25)
                    </small>
                  </div>
                  <div className="stat-card">
                    <span>Research threads</span>
                    <strong>{threads.length}</strong>
                    <small>saved on this device</small>
                  </div>
                  <div className="stat-card">
                    <span>Latest findings</span>
                    <strong>{latestReport?.findings.length ?? 0}</strong>
                    <small>
                      {latestReport
                        ? `in “${latestReport.title.slice(0, 28)}${latestReport.title.length > 28 ? "…" : ""}”`
                        : "no cited report yet"}
                    </small>
                  </div>
                </div>

                <div className="overview-cols">
                  <section className="panel">
                    <div className="panel-head">
                      <h2>Indexed sources</h2>
                      <button
                        type="button"
                        className="panel-link"
                        onClick={() => setSidebarOpen(true)}
                      >
                        Manage →
                      </button>
                    </div>
                    {sources.length > 0 ? (
                      <ul className="panel-list">
                        {sources.slice(0, 6).map((s) => (
                          <li key={s.id}>
                            <span className={`source-badge kind-${s.kind}`}>
                              <SourceKindGlyph kind={s.kind} size={13} />
                            </span>
                            <div className="source-meta">
                              <span className="source-title" title={s.source}>
                                {s.label}
                              </span>
                              <span className="source-sub">
                                {s.status === "ready" && `${s.chunks ?? 0} chunks indexed`}
                                {s.status === "adding" && "Indexing document…"}
                                {s.status === "error" && (s.error || "Could not ingest")}
                              </span>
                            </div>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="panel-empty">
                        No sources indexed yet. Add a PDF, web page, GitHub repo, or YouTube link
                        from the sources panel — answers will be grounded in cited chunks.
                      </p>
                    )}
                  </section>

                  <section className="panel">
                    <div className="panel-head">
                      <h2>Recent conversations</h2>
                      <span className="panel-count">{filteredThreads.length}</span>
                    </div>
                    {filteredThreads.length > 0 ? (
                      <ul className="panel-list panel-threads">
                        {filteredThreads.slice(0, 8).map((t) => (
                          <li key={t.id}>
                            <button
                              type="button"
                              className="panel-thread-btn"
                              onClick={() => selectThread(t.id)}
                            >
                              <span className="source-title">{t.title}</span>
                              <time>{formatWhen(t.updatedAt)}</time>
                            </button>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="panel-empty">
                        {query
                          ? `No conversations match “${search.trim()}”.`
                          : "No conversations yet. Switch to Chat Mode to ask your first question."}
                      </p>
                    )}
                  </section>
                </div>

                {latestReport && (
                  <section className="panel panel-report">
                    <div className="panel-head">
                      <h2>{latestReport.title}</h2>
                      <span className="panel-count">
                        {Math.round(latestReport.confidence * 100)}% confidence
                      </span>
                    </div>
                    <p className="panel-report-summary">{latestReport.summary}</p>
                    {latestReport.findings.length > 0 && (
                      <ol className="panel-findings">
                        {latestReport.findings.slice(0, 4).map((f, i) => (
                          <li key={i}>
                            <p>{f.claim}</p>
                            {f.citations.length > 0 && (
                              <div className="citation-chips">
                                {f.citations.slice(0, 3).map((c) => (
                                  <button
                                    key={c.chunk_id}
                                    type="button"
                                    className="citation-chip is-compact"
                                    onClick={() => openCitation(c)}
                                  >
                                    {formatSourceLabel(c.source)}
                                    {c.page ? ` p.${c.page}` : ""}
                                  </button>
                                ))}
                              </div>
                            )}
                          </li>
                        ))}
                      </ol>
                    )}
                  </section>
                )}
              </div>
            </section>
          ) : showWelcome ? (
            <section className="welcome-stage ref-hero">
              <div className="hero-inner">
                <div className="orb" aria-hidden="true">
                  <img src="/orb-poster.webp" alt="" />
                  <video
                    muted
                    playsInline
                    loop
                    autoPlay
                    preload="auto"
                    poster="/orb-poster.webp"
                    src={ORB_VIDEO}
                    onLoadedData={(e) => e.currentTarget.classList.add("is-on")}
                  />
                </div>
                <p className="greet">{greeting}</p>
                <h1 className="title">Ask your sources</h1>
                <p className="sub">
                  Hybrid vector + BM25 retrieval over your PDFs, web pages, GitHub repos and
                  YouTube transcripts — every finding is cited to its source chunk, and questions
                  the sources can&apos;t answer are refused.
                </p>

                <div className="hero-composer">
                  <PromptComposer
                    value={input}
                    onChange={setInput}
                    onSubmit={submitPrompt}
                    onStop={handleStop}
                    onAttachFile={handleIngestFile}
                    disabled={!user || !token}
                    busy={busy}
                    sourceCount={readySources}
                  />
                </div>

                <section className="cards" aria-label="Quick actions">
                  {STARTERS.map((s) => {
                    const StarterIcon = s.icon;
                    return (
                      <button
                        key={s.title}
                        type="button"
                        className="card"
                        onClick={() => setInput(s.prompt)}
                      >
                        <div className="card-head">
                          <span className={`card-ico ${s.tone}`}>
                            <StarterIcon size={17} />
                          </span>
                          <span className="card-title">{s.title}</span>
                        </div>
                        <div className="card-foot">
                          <span>{s.hint}</span>
                          <IconArrowRight size={12} />
                        </div>
                      </button>
                    );
                  })}
                </section>

                <section className="recent" aria-labelledby="recent-heading">
                  <div className="recent-h">
                    <IconHistory size={15} />
                    <h2 id="recent-heading">Recent Conversations</h2>
                  </div>
                  {recentThreads.length > 0 ? (
                    <>
                      <ul className="rlist">
                        {recentThreads.map((t) => (
                          <li key={t.id}>
                            <button
                              type="button"
                              className="rlist-item"
                              onClick={() => selectThread(t.id)}
                            >
                              <span>{t.title}</span>
                              <time>{formatWhen(t.updatedAt)}</time>
                            </button>
                          </li>
                        ))}
                      </ul>
                      {filteredThreads.length > recentThreads.length && (
                        <button
                          type="button"
                          className="more"
                          onClick={() => setSidebarOpen(true)}
                        >
                          See More <IconArrowRight size={11} />
                        </button>
                      )}
                    </>
                  ) : (
                    <p className="recent-empty">
                      {query
                        ? `No conversations match “${search.trim()}”.`
                        : "Your research threads will appear here after your first cited answer."}
                    </p>
                  )}
                </section>
              </div>
            </section>
          ) : (
            <div className="thread-container">
              <MessageStream
                msgs={msgs}
                busy={busy}
                trail={trail}
                liveText={liveText}
                activeCitationId={citation?.chunk_id}
                apiBase={API}
                authToken={token}
                errorText={errorText}
                onCitation={openCitation}
                onOpenEvidence={() => {
                  setRailTab("evidence");
                  setRailOpen(true);
                }}
              />
              <div ref={scrollEndRef} className="scroll-anchor" />
            </div>
          )}
        </main>

        {showThread && (
          <PromptComposer
            value={input}
            onChange={setInput}
            onSubmit={submitPrompt}
            onStop={handleStop}
            onAttachFile={handleIngestFile}
            disabled={!user || !token}
            busy={busy}
            sourceCount={readySources}
          />
        )}
      </div>

      <InvestigationRail
        open={railOpen}
        onClose={() => setRailOpen(false)}
        tab={railTab}
        onTabChange={setRailTab}
        busy={busy}
        trail={trail}
        latestReport={latestReport}
        activeCitation={citation}
        onSelectCitation={setCitation}
      />

      {pending && <ApprovalCheckpoint actions={pending} onDecide={handleDecide} />}
    </div>
  );
}
