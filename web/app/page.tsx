"use client";

import { useEffect, useRef, useState } from "react";
import { errorText, streamPost } from "../lib/sse";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type Citation = { source: string; page: number | null; chunk_id: string; quote: string };
type Report = {
  title: string;
  summary: string;
  findings: { claim: string; citations: Citation[] }[];
  comparison_table_markdown: string | null;
  answerable: boolean;
  confidence: number;
};
type Action = { name: string; args: Record<string, unknown>; description?: string };
type Msg = {
  role: "user" | "assistant";
  text?: string;
  report?: Report;
  runId?: string;
  steps?: string[];
};

// shortcut: no login; the browser keeps a random user id (its documents stay private to it).
// Matches the backend's no-auth shortcut; replace both with real auth before a public launch.
function userId(): string {
  let id = localStorage.getItem("rp-user");
  if (!id) localStorage.setItem("rp-user", (id = `web-${crypto.randomUUID()}`));
  return id;
}

export default function Home() {
  const [user, setUser] = useState("");
  const [thread, setThread] = useState("");
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [steps, setSteps] = useState<string[]>([]);
  const [live, setLive] = useState("");
  const [pending, setPending] = useState<Action[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [input, setInput] = useState("");
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setUser(userId()); // localStorage exists only in the browser, not during prerender
    setThread(crypto.randomUUID());
  }, []);
  useEffect(() => end.current?.scrollIntoView({ behavior: "smooth" }), [msgs, steps, pending]);

  const add = (m: Msg) => setMsgs((all) => [...all, m]);

  async function run(path: string, body: object) {
    setBusy(true);
    setLive("");
    const trace: string[] = [];
    setSteps(trace);
    let runId: string | undefined;
    try {
      for await (const { event, data } of streamPost(API + path, body)) {
        if (event === "run") runId = data.run_id;
        else if (event === "step") {
          trace.push(data.node === "supervisor" ? `supervisor → ${data.next}` : `${data.node} done`);
          setSteps([...trace]);
        } else if (event === "token") setLive((t) => (t + data.text).slice(-500));
        else if (event === "approval") setPending(data.actions);
        else if (event === "done")
          add({ role: "assistant", report: data.report ?? undefined, text: data.message, runId, steps: trace });
        else if (event === "error") add({ role: "assistant", text: `Something went wrong: ${data.detail}` });
      }
    } catch (e) {
      add({ role: "assistant", text: `Something went wrong: ${(e as Error).message}` });
    } finally {
      setBusy(false);
      setSteps([]);
      setLive("");
    }
  }

  function ask(e: React.FormEvent) {
    e.preventDefault();
    const q = input.trim();
    if (!q || busy) return;
    setInput("");
    add({ role: "user", text: q });
    run("/chat", { user_id: user, thread_id: thread, message: q });
  }

  function decide(decision: "approve" | "reject") {
    const actions = pending!;
    setPending(null);
    run("/approve", { user_id: user, thread_id: thread, decisions: actions.map(() => decision) });
  }

  return (
    <div className="shell">
      <Sources user={user} onNew={() => { setThread(crypto.randomUUID()); setMsgs([]); setPending(null); }} />
      <main>
        <h1>🔎 ResearchPilot</h1>
        {msgs.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>
            {m.report ? <ReportView r={m.report} /> : <p className="text">{m.text}</p>}
            {m.steps && m.steps.length > 0 && (
              <details>
                <summary>{m.steps.length} steps</summary>
                <ol>{m.steps.map((s, j) => <li key={j}>{s}</li>)}</ol>
              </details>
            )}
            {m.runId && <Feedback runId={m.runId} />}
          </div>
        ))}
        {busy && (
          <div className="msg assistant live" aria-live="polite">
            <ol>{steps.map((s, j) => <li key={j}>{s}</li>)}<li>working…</li></ol>
            {live && <p className="stream">{live}</p>}
          </div>
        )}
        <div ref={end} />
        <form className="ask" onSubmit={ask}>
          <input
            aria-label="Question"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about your sources…"
            maxLength={4000}
            disabled={!user}
          />
          <button disabled={busy || !input.trim()}>Ask</button>
        </form>
      </main>
      {pending && <ApprovalModal actions={pending} onDecide={decide} />}
    </div>
  );
}

function Sources({ user, onNew }: { user: string; onNew: () => void }) {
  const [url, setUrl] = useState("");
  const [items, setItems] = useState<string[]>([]);
  const [status, setStatus] = useState("");

  async function ingest(form: FormData, label: string) {
    form.append("user_id", user);
    setStatus(`Ingesting ${label}…`);
    try {
      const res = await fetch(`${API}/ingest`, { method: "POST", body: form });
      if (!res.ok) throw new Error(await errorText(res));
      const r = await res.json();
      setItems((all) => [...all, `${r.source} (${r.chunks} chunks)`]);
      setStatus("");
    } catch (e) {
      setStatus(`Could not ingest ${label}: ${(e as Error).message}`);
    }
  }

  return (
    <aside>
      <h2>Sources</h2>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const f = new FormData();
          f.append("url", url.trim());
          ingest(f, url.trim());
          setUrl("");
        }}
      >
        <input
          aria-label="Source URL"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          placeholder="PDF, web page, GitHub or YouTube URL"
        />
        <button disabled={!url.trim() || !user}>Add URL</button>
      </form>
      <label className="upload">
        …or upload a PDF (max 20 MB)
        <input
          type="file"
          accept="application/pdf"
          disabled={!user}
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (!file) return;
            const f = new FormData();
            f.append("file", file);
            ingest(f, file.name);
          }}
        />
      </label>
      {status && <p role="status">{status}</p>}
      <ul>{items.map((s, i) => <li key={i}>{s}</li>)}</ul>
      <button onClick={onNew}>New conversation</button>
    </aside>
  );
}

function ReportView({ r }: { r: Report }) {
  return (
    <div>
      <h3>{r.title}</h3>
      <p>{r.summary}</p>
      <ul>
        {r.findings.map((f, i) => (
          <li key={i}>
            {f.claim}
            {f.citations.map((c) => (
              <blockquote key={c.chunk_id + c.quote}>
                “{c.quote}” —{" "}
                {c.source.startsWith("http") ? (
                  <a href={c.source} target="_blank" rel="noreferrer">{c.source}</a>
                ) : (
                  c.source.split(/[\\/]/).pop() // uploaded PDFs: a server path, show the name
                )}
                {c.page ? `, p. ${c.page}` : ""}
              </blockquote>
            ))}
          </li>
        ))}
      </ul>
      {r.comparison_table_markdown && <Table md={r.comparison_table_markdown} />}
      <p className="meta">
        confidence {Math.round(r.confidence * 100)}%{r.answerable ? "" : " · not answerable from your sources"}
      </p>
    </div>
  );
}

/** A GitHub-style pipe table; the writer emits nothing fancier. */
function Table({ md }: { md: string }) {
  const rows = md
    .trim()
    .split("\n")
    .filter((l) => !/^[\s|:-]+$/.test(l)) // the |---|---| separator
    .map((l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  const [head, ...body] = rows;
  return (
    <table>
      <thead><tr>{head?.map((c, i) => <th key={i}>{c}</th>)}</tr></thead>
      <tbody>{body.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{c}</td>)}</tr>)}</tbody>
    </table>
  );
}

function Feedback({ runId }: { runId: string }) {
  const [score, setScore] = useState<0 | 1 | null>(null);
  const [comment, setComment] = useState("");
  const [state, setState] = useState<"" | "sent" | string>("");

  if (state === "sent") return <p className="meta">Thanks for the feedback</p>;
  async function send() {
    const res = await fetch(`${API}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: runId, score, comment: comment || null }),
    }).catch((e) => e as Error);
    setState(res instanceof Response && res.ok ? "sent" : `Feedback not saved: ${res instanceof Response ? await errorText(res) : res.message}`);
  }
  return (
    <div className="feedback">
      <button aria-label="Good answer" aria-pressed={score === 1} onClick={() => setScore(1)}>👍</button>
      <button aria-label="Bad answer" aria-pressed={score === 0} onClick={() => setScore(0)}>👎</button>
      {score !== null && (
        <>
          <input
            aria-label="Feedback comment"
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            placeholder="What was right or wrong? (optional)"
            maxLength={2000}
          />
          <button onClick={send}>Send</button>
        </>
      )}
      {state && <span className="meta">{state}</span>}
    </div>
  );
}

function ApprovalModal({ actions, onDecide }: { actions: Action[]; onDecide: (d: "approve" | "reject") => void }) {
  return (
    <div className="overlay">
      <div role="dialog" aria-modal="true" aria-labelledby="approve-title" className="modal">
        <h2 id="approve-title">The assistant wants to run {actions.length > 1 ? "these tools" : "this tool"}</h2>
        {actions.map((a, i) => (
          <div key={i}>
            <strong>{a.name}</strong>
            <pre>{JSON.stringify(a.args, null, 2)}</pre>
          </div>
        ))}
        <div className="row">
          <button autoFocus onClick={() => onDecide("reject")}>Reject</button>
          <button className="primary" onClick={() => onDecide("approve")}>Approve</button>
        </div>
      </div>
    </div>
  );
}
