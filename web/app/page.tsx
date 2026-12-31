"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AmbientBackdrop } from "../components/AmbientBackdrop";
import { ApprovalCheckpoint } from "../components/ApprovalCheckpoint";
import {
  BrandMark,
  IconArrowUpRight,
  IconBookOpen,
  IconGitBranch,
  IconPanelRight,
  IconSidebarLeft,
  IconSparkle,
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
  type ThemeMode,
  type ThreadSummary,
  type TraceEvent,
} from "../lib/types";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const MAX_PDF_BYTES = 20 * 1_000_000;

type Session = { user_id: string; token: string };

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

const STARTERS = [
  {
    title: "Compare sources",
    prompt: "Compare the key claims and methods across my uploaded sources",
  },
  {
    title: "Cited summary",
    prompt: "Summarize the main findings, trade-offs, and open questions with exact citations",
  },
  {
    title: "Research brief",
    prompt: "Draft a concise research brief highlighting the strongest evidence and open questions",
  },
  {
    title: "Plain English",
    prompt: "Explain the most important findings in these documents in plain language",
  },
];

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
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [railOpen, setRailOpen] = useState(false);
  const [railTab, setRailTab] = useState<"evidence" | "trace">("evidence");
  const [theme, setTheme] = useState<ThemeMode>("light");

  const abortRef = useRef<AbortController | null>(null);
  const scrollEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setThreadId(crypto.randomUUID());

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

    const savedTheme = localStorage.getItem("rp-theme");
    if (savedTheme === "dark" || savedTheme === "light") {
      setTheme(savedTheme);
      document.documentElement.setAttribute("data-theme", savedTheme);
    }

    if (window.innerWidth < 1024) {
      setSidebarOpen(false);
    }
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

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("rp-theme", theme);
  }, [theme]);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [msgs, trail.length, busy, pending]);

  const syncThread = useCallback(
    (id: string, nextMsgs: Msg[]) => {
      if (nextMsgs.length === 0) return;
      const firstUser = nextMsgs.find((m) => m.role === "user")?.text ?? "Untitled inquiry";
      const title = firstUser.length > 44 ? `${firstUser.slice(0, 44)}…` : firstUser;
      setThreads((prev) => {
        const filtered = prev.filter((t) => t.id !== id);
        return [{ id, title, updatedAt: Date.now(), msgs: nextMsgs }, ...filtered].slice(0, 20);
      });
    },
    []
  );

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
          s.id === itemId
            ? { ...s, status: "error", error: (e as Error).message }
            : s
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
    if (window.innerWidth < 1024) setSidebarOpen(false);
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
    if (window.innerWidth < 1024) setSidebarOpen(false);
  }

  function openCitation(c: Citation) {
    setCitation(c);
    setRailTab("evidence");
    setRailOpen(true);
  }

  const latestReport = [...msgs].reverse().find((m) => m.report)?.report;
  const readySources = sources.filter((s) => s.status === "ready").length;

  return (
    <div
      className={`app-shell ${sidebarOpen ? "has-sidebar" : "no-sidebar"} ${railOpen ? "has-rail" : "no-rail"}`}
    >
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
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
      />

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-left">
            {!sidebarOpen && (
              <button
                type="button"
                className="icon-btn"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open sidebar"
                title="Open sidebar"
              >
                <IconSidebarLeft size={16} />
              </button>
            )}
            {!sidebarOpen && (
              <div className="topbar-brand">
                <BrandMark size={16} />
                <span>ResearchPilot</span>
              </div>
            )}
            <span className="topbar-context">
              {sessionError
                ? `Session unavailable: ${sessionError}`
                : readySources > 0
                  ? `${readySources} indexed ${readySources === 1 ? "source" : "sources"}`
                  : "Research Workspace"}
            </span>
          </div>

          <div className="topbar-right">
            <button
              type="button"
              className={`topbar-pill-btn ${railOpen && railTab === "trace" ? "is-active" : ""}`}
              onClick={() => {
                if (railOpen && railTab === "trace") {
                  setRailOpen(false);
                } else {
                  setRailTab("trace");
                  setRailOpen(true);
                }
              }}
            >
              <IconGitBranch size={13} />
              <span>Trace</span>
              {busy && <span className="rail-live-dot" />}
            </button>
            <button
              type="button"
              className={`topbar-pill-btn ${railOpen && railTab === "evidence" ? "is-active" : ""}`}
              onClick={() => {
                if (railOpen && railTab === "evidence") {
                  setRailOpen(false);
                } else {
                  setRailTab("evidence");
                  setRailOpen(true);
                }
              }}
              aria-label="Toggle citation inspector"
            >
              <IconBookOpen size={13} />
              <span>Sources</span>
            </button>
            <button
              type="button"
              className="icon-btn topbar-rail-icon"
              onClick={() => setRailOpen((v) => !v)}
              aria-label="Toggle inspector panel"
              title="Toggle inspector panel"
            >
              <IconPanelRight size={16} />
            </button>
          </div>
        </header>

        <main className="canvas-scroll">
          {msgs.length === 0 && !busy ? (
            <section className="welcome-stage">
              <AmbientBackdrop />
              <div className="welcome-inner">
                <div className="welcome-badge">
                  <IconSparkle size={12} />
                  <span>Cited Research Workspace</span>
                </div>
                <h1 className="welcome-headline">
                  What are we
                  <br />
                  <em>investigating</em> today?
                </h1>
                <p className="welcome-subtitle">
                  Upload PDFs, papers, or URLs. Ask complex questions and follow every claim straight back to its source quote.
                </p>

                <div className="starter-grid">
                  {STARTERS.map((s) => (
                    <button
                      key={s.title}
                      type="button"
                      className="starter-card"
                      onClick={() => setInput(s.prompt)}
                    >
                      <div className="starter-card-head">
                        <strong>{s.title}</strong>
                        <IconArrowUpRight size={14} className="starter-arrow" />
                      </div>
                      <span>{s.prompt}</span>
                    </button>
                  ))}
                </div>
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
