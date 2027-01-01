"use client";

import { useEffect, useState } from "react";
import { formatSourceLabel, type Citation, type Report, type TraceEvent } from "../lib/types";
import {
  IconArrowUpRight,
  IconBookOpen,
  IconCheck,
  IconCopy,
  IconFileText,
  IconGitBranch,
  IconGlobe,
  IconX,
} from "./Icons";

type RailTab = "evidence" | "trace";

type InvestigationRailProps = {
  open: boolean;
  onClose: () => void;
  tab: RailTab;
  onTabChange: (tab: RailTab) => void;
  busy: boolean;
  trail: TraceEvent[];
  latestReport?: Report;
  activeCitation: Citation | null;
  onSelectCitation: (c: Citation | null) => void;
};

export function InvestigationRail({
  open,
  onClose,
  tab,
  onTabChange,
  busy,
  trail,
  latestReport,
  activeCitation,
  onSelectCitation,
}: InvestigationRailProps) {
  useEffect(() => {
    if (!open) return;
    function closeOnEscape(e: KeyboardEvent) {
      // isComposing: Escape is cancelling an IME suggestion, not the panel
      if (e.key === "Escape" && !e.isComposing) onClose();
    }
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [open, onClose]);

  return (
    <>
      {open && <div className="rail-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside
        className={`inspector-rail ${open ? "is-open" : "is-collapsed"}`}
        aria-label="Investigation and citation inspector"
      >
        <div className="rail-header">
          <div className="rail-tabs" role="tablist" aria-label="Inspector views">
            <span
              className={`rail-tab-indicator ${tab === "trace" ? "is-right" : ""}`}
              aria-hidden="true"
            />
            <button
              type="button"
              role="tab"
              aria-selected={tab === "evidence"}
              className={`rail-tab ${tab === "evidence" ? "is-active" : ""}`}
              onClick={() => onTabChange("evidence")}
            >
              <IconBookOpen size={13} />
              <span>Evidence</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "trace"}
              className={`rail-tab ${tab === "trace" ? "is-active" : ""}`}
              onClick={() => onTabChange("trace")}
            >
              <IconGitBranch size={13} />
              <span>Trace</span>
              {busy && <span className="rail-live-dot" />}
            </button>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close inspector"
            title="Close inspector"
          >
            <IconX size={15} />
          </button>
        </div>

        <div className="rail-scroll">
          {tab === "trace" ? (
            <RouteTraceView events={trail} busy={busy} />
          ) : (
            <div className="evidence-panel">
              {activeCitation && (
                <CitationDrawer
                  citation={activeCitation}
                  onClose={() => onSelectCitation(null)}
                />
              )}
              {latestReport ? (
                <EvidenceMap
                  report={latestReport}
                  activeCitationId={activeCitation?.chunk_id}
                  onSelect={onSelectCitation}
                />
              ) : (
                <div className="rail-empty">
                  <div className="rail-empty-icon">
                    <IconBookOpen size={18} />
                  </div>
                  <h3>No citations yet</h3>
                  <p>
                    Ask a question about your uploaded documents. Every claim and its exact quote will appear here.
                  </p>
                </div>
              )}
            </div>
          )}
        </div>
      </aside>
    </>
  );
}

const ROUTE_NODES = [
  { key: "supervisor", label: "Supervisor", detail: "Plans and routes tasks" },
  { key: "researcher", label: "Researcher", detail: "Retrieves cited passages" },
  { key: "analyst", label: "Analyst", detail: "Compares figures & claims" },
  { key: "writer", label: "Writer", detail: "Drafts structured report" },
];

export function RouteTraceView({ events, busy }: { events: TraceEvent[]; busy: boolean }) {
  const completed = new Set(
    events.filter((e) => e.node !== "supervisor").map((e) => e.node)
  );
  const last = events[events.length - 1];
  const active = last?.node === "supervisor" ? last.next : busy ? "supervisor" : undefined;

  return (
    <div className="trace-view">
      <div className="trace-head-row">
        <span>Agent route</span>
        <span className={`trace-status ${busy ? "is-live" : ""}`}>
          {busy ? "● Running" : events.length ? "Completed" : "Idle"}
        </span>
      </div>

      <ol className="route-timeline">
        {ROUTE_NODES.map((node, i) => {
          const isDone = completed.has(node.key);
          const isCurrent = busy && active === node.key && !isDone;
          const isVisited = events.some((e) => e.node === node.key);

          return (
            <li
              key={node.key}
              className={`route-step ${isDone ? "is-done" : ""} ${isCurrent ? "is-current" : ""} ${isVisited ? "is-visited" : ""}`}
            >
              <span className="route-marker">
                {isDone ? <IconCheck size={11} /> : <span>{i + 1}</span>}
              </span>
              <div className="route-copy">
                <strong>{node.label}</strong>
                <small>
                  {isDone ? "Step completed" : isCurrent ? "Working now…" : node.detail}
                </small>
              </div>
              {i < ROUTE_NODES.length - 1 && <span className="route-connector" aria-hidden="true" />}
            </li>
          );
        })}
      </ol>

      {events.length > 0 && (
        <div className="trace-log">
          <div className="trace-log-title">Event log</div>
          <ol>
            {events.map((ev, i) => (
              <li key={`${ev.node}-${i}`}>
                <span className="log-node">{ev.node}</span>
                <span className="log-desc">
                  {ev.node === "supervisor"
                    ? `→ routed to ${ev.next ?? "next"}`
                    : "finished step"}
                </span>
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  );
}

function EvidenceMap({
  report,
  activeCitationId,
  onSelect,
}: {
  report: Report;
  activeCitationId?: string;
  onSelect: (c: Citation) => void;
}) {
  if (!report.findings.length) {
    return (
      <div className="rail-empty">
        <h3>No linked findings</h3>
        <p>This response did not include finding-level citations.</p>
      </div>
    );
  }

  return (
    <div className="evidence-map">
      <div className="trace-head-row">
        <span>Evidence links</span>
        <span className="trace-status">{report.findings.length} findings</span>
      </div>
      <ul className="evidence-map-list">
        {report.findings.map((f, i) => (
          <li key={`${f.claim}-${i}`} className="evidence-map-item">
            <span className="evidence-pin">{String(i + 1).padStart(2, "0")}</span>
            <div className="evidence-map-body">
              <p>{f.claim}</p>
              <div className="citation-chips">
                {f.citations.map((c, j) => (
                  <button
                    key={`${c.chunk_id}-${j}`}
                    type="button"
                    className={`citation-chip is-compact ${activeCitationId === c.chunk_id ? "is-active" : ""}`}
                    onClick={() => onSelect(c)}
                  >
                    <span className="citation-chip-label">{formatSourceLabel(c.source)}</span>
                    {c.page != null && <span className="citation-chip-page">p.{c.page}</span>}
                  </button>
                ))}
              </div>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

function CitationDrawer({
  citation,
  onClose,
}: {
  citation: Citation;
  onClose: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const label = formatSourceLabel(citation.source);
  const isHttp = citation.source.startsWith("http://") || citation.source.startsWith("https://");

  async function copy() {
    const formatted = `"${citation.quote}" — ${label}${citation.page != null ? `, p. ${citation.page}` : ""}`;
    try {
      await navigator.clipboard.writeText(formatted);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  }

  return (
    <section className="citation-drawer" aria-label="Selected citation">
      <div className="citation-drawer-head">
        <span>Source excerpt</span>
        <button type="button" className="icon-btn-sm" onClick={onClose} aria-label="Close excerpt">
          <IconX size={13} />
        </button>
      </div>
      <blockquote className="citation-quote">“{citation.quote}”</blockquote>
      <div className="citation-source-row">
        <span className="source-badge kind-pdf">
          {isHttp ? <IconGlobe size={13} /> : <IconFileText size={13} />}
        </span>
        <div className="source-meta">
          <span className="source-title" title={citation.source}>
            {label}
          </span>
          <span className="source-sub">
            {citation.page != null ? `Page ${citation.page} · ` : ""}
            {citation.chunk_id}
          </span>
        </div>
      </div>
      <div className="citation-drawer-actions">
        <button type="button" className="report-action-btn" onClick={copy}>
          {copied ? <IconCheck size={12} /> : <IconCopy size={12} />}
          <span>{copied ? "Copied" : "Copy quote"}</span>
        </button>
        {isHttp && (
          <a
            href={citation.source}
            target="_blank"
            rel="noreferrer"
            className="report-action-btn is-accent"
          >
            <span>Open source</span>
            <IconArrowUpRight size={12} />
          </a>
        )}
      </div>
    </section>
  );
}
