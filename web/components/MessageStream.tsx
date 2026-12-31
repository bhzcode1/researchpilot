"use client";

import { useState } from "react";
import type { Citation, Msg, TraceEvent } from "../lib/types";
import {
  BrandMark,
  IconCheck,
  IconChevronDown,
  IconCopy,
  IconThumbsDown,
  IconThumbsUp,
} from "./Icons";
import { ReportView } from "./ReportView";

type MessageStreamProps = {
  msgs: Msg[];
  busy: boolean;
  trail: TraceEvent[];
  liveText: string;
  activeCitationId?: string;
  apiBase: string;
  authToken: string;
  errorText: (res: Response) => Promise<string>;
  onCitation: (c: Citation) => void;
  onOpenEvidence: () => void;
};

const ROUTE_ORDER = ["supervisor", "researcher", "analyst", "writer"];
const ROUTE_NAMES: Record<string, string> = {
  supervisor: "Supervisor",
  researcher: "Researcher",
  analyst: "Analyst",
  writer: "Writer",
};

export function MessageStream({
  msgs,
  busy,
  trail,
  liveText,
  activeCitationId,
  apiBase,
  authToken,
  errorText,
  onCitation,
  onOpenEvidence,
}: MessageStreamProps) {
  return (
    <div className="message-thread" role="log" aria-label="Research conversation">
      {msgs.map((msg) => (
        <article
          key={msg.id}
          className={`msg-row ${msg.role === "user" ? "is-user" : "is-assistant"}`}
        >
          {msg.role === "user" ? (
            <div className="user-bubble">
              <p>{msg.text}</p>
            </div>
          ) : (
            <div className="assistant-block">
              <div className="assistant-avatar" aria-hidden="true">
                <BrandMark size={15} />
              </div>
              <div className="assistant-content">
                {msg.report ? (
                  <ReportView
                    report={msg.report}
                    activeCitationId={activeCitationId}
                    onCitation={onCitation}
                    onOpenEvidence={onOpenEvidence}
                  />
                ) : (
                  <PlainAnswer text={msg.text ?? ""} />
                )}

                {msg.steps && msg.steps.length > 0 && <TraceSummary steps={msg.steps} />}
                {msg.runId && (
                  <FeedbackBar
                    runId={msg.runId}
                    apiBase={apiBase}
                    authToken={authToken}
                    errorText={errorText}
                  />
                )}
              </div>
            </div>
          )}
        </article>
      ))}

      {busy && <LiveStreamCard trail={trail} liveText={liveText} />}
    </div>
  );
}

function PlainAnswer({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div className="plain-answer-card">
      <div className="plain-answer-text">{text}</div>
      {text && (
        <button type="button" className="plain-copy-btn" onClick={copy}>
          {copied ? <IconCheck size={12} /> : <IconCopy size={12} />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
      )}
    </div>
  );
}

function LiveStreamCard({ trail, liveText }: { trail: TraceEvent[]; liveText: string }) {
  const completed = new Set(
    trail.filter((e) => e.node !== "supervisor").map((e) => e.node)
  );
  const last = trail[trail.length - 1];
  const active = last?.node === "supervisor" ? last.next : "supervisor";

  return (
    <div className="msg-row is-assistant" aria-live="polite">
      <div className="assistant-block">
        <div className="assistant-avatar is-pulsing" aria-hidden="true">
          <BrandMark size={15} />
        </div>
        <div className="assistant-content">
          <div className="live-card">
            <div className="live-header">
              <div className="live-title-group">
                <span className="live-dot" />
                <strong>Researching your knowledge base</strong>
              </div>
              <span className="live-stage-label">
                {ROUTE_NAMES[active ?? "supervisor"] ?? "Working"}
              </span>
            </div>

            <ol className="live-stepper">
              {ROUTE_ORDER.map((node, i) => {
                const done = completed.has(node);
                const current = active === node && !done;
                return (
                  <li
                    key={node}
                    className={`live-step ${done ? "is-done" : ""} ${current ? "is-current" : ""}`}
                  >
                    <span className="live-step-dot">
                      {done ? <IconCheck size={10} /> : i + 1}
                    </span>
                    <span className="live-step-name">{ROUTE_NAMES[node]}</span>
                  </li>
                );
              })}
            </ol>

            <div className="live-excerpt">
              {liveText ? (
                <>
                  <span>{liveText}</span>
                  <span className="stream-caret" aria-hidden="true" />
                </>
              ) : (
                <div className="thinking-skeleton">
                  <span className="live-placeholder">
                    Retrieving relevant chunks
                    <span className="typing-dots" aria-hidden="true">
                      <i />
                      <i />
                      <i />
                    </span>
                  </span>
                  <div className="skeleton-lines" aria-hidden="true">
                    <span className="skeleton-line is-long" />
                    <span className="skeleton-line is-mid" />
                    <span className="skeleton-line is-short" />
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function TraceSummary({ steps }: { steps: TraceEvent[] }) {
  const specialists = steps.filter((s) => s.node !== "supervisor");
  if (!specialists.length) return null;

  return (
    <details className="trace-disclosure">
      <summary>
        <IconChevronDown size={13} className="disclosure-chevron" />
        <span>
          {specialists.length} research {specialists.length === 1 ? "step" : "steps"} completed
        </span>
      </summary>
      <ol className="disclosure-list">
        {steps.map((s, i) => (
          <li key={`${s.node}-${i}`}>
            <strong>{s.node}</strong>
            <span>
              {s.node === "supervisor"
                ? `routed to ${s.next ?? "next step"}`
                : "completed"}
            </span>
          </li>
        ))}
      </ol>
    </details>
  );
}

function FeedbackBar({
  runId,
  apiBase,
  authToken,
  errorText,
}: {
  runId: string;
  apiBase: string;
  authToken: string;
  errorText: (res: Response) => Promise<string>;
}) {
  const [score, setScore] = useState<0 | 1 | null>(null);
  const [comment, setComment] = useState("");
  const [status, setStatus] = useState("");
  const [sending, setSending] = useState(false);

  async function send() {
    if (score === null) return;
    setSending(true);
    try {
      const res = await fetch(`${apiBase}/feedback`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${authToken}`,
        },
        body: JSON.stringify({ run_id: runId, score, comment: comment.trim() || null }),
      });
      setStatus(res.ok ? "Saved" : `Error: ${await errorText(res)}`);
    } catch (e) {
      setStatus(`Error: ${(e as Error).message}`);
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="feedback-bar">
      <div className="feedback-buttons">
        <button
          type="button"
          className={`feedback-btn ${score === 1 ? "is-active" : ""}`}
          aria-label="Helpful answer"
          aria-pressed={score === 1}
          onClick={() => setScore(1)}
        >
          <IconThumbsUp size={13} />
        </button>
        <button
          type="button"
          className={`feedback-btn ${score === 0 ? "is-active" : ""}`}
          aria-label="Unhelpful answer"
          aria-pressed={score === 0}
          onClick={() => setScore(0)}
        >
          <IconThumbsDown size={13} />
        </button>
      </div>

      {score !== null && status !== "Saved" && (
        <div className="feedback-note-wrap">
          <input
            type="text"
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            placeholder="Optional note on accuracy or citations…"
            maxLength={2000}
            aria-label="Feedback note"
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                e.preventDefault();
                void send();
              }
            }}
          />
          <button
            type="button"
            className="feedback-send-btn"
            onClick={send}
            disabled={sending}
          >
            {sending ? "…" : "Send"}
          </button>
        </div>
      )}

      {status && (
        <span className={`feedback-status ${status === "Saved" ? "is-ok" : "is-err"}`}>
          {status === "Saved" ? "Thanks for the feedback" : status}
        </span>
      )}
    </div>
  );
}
