"use client";

import { useState } from "react";
import {
  formatSourceLabel,
  reportToMarkdown,
  type Citation,
  type Report,
} from "../lib/types";
import {
  IconAlert,
  IconArrowUpRight,
  IconBookOpen,
  IconCheck,
  IconCopy,
  IconDownload,
} from "./Icons";

type ReportViewProps = {
  report: Report;
  activeCitationId?: string;
  onCitation: (c: Citation) => void;
  onOpenEvidence: () => void;
};

export function ReportView({
  report,
  activeCitationId,
  onCitation,
  onOpenEvidence,
}: ReportViewProps) {
  const [copied, setCopied] = useState(false);
  const confidencePct = Math.round(report.confidence * 100);
  const totalCitations = report.findings.reduce((sum, f) => sum + f.citations.length, 0);

  async function copyMarkdown() {
    try {
      await navigator.clipboard.writeText(reportToMarkdown(report));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  }

  function downloadMarkdown() {
    const md = reportToMarkdown(report);
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const slug = report.title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "")
      .slice(0, 48);
    a.href = url;
    a.download = `${slug || "research-report"}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="report-card">
      <div className="report-header">
        <div className="report-meta-row">
          <span className={`answer-badge ${report.answerable ? "is-grounded" : "is-limited"}`}>
            {report.answerable ? <IconCheck size={12} /> : <IconAlert size={12} />}
            {report.answerable ? "Grounded report" : "Limited evidence"}
          </span>

          <div className="confidence-meter" title={`Model confidence: ${confidencePct}%`}>
            <span>Confidence</span>
            <div className="confidence-track">
              <div className="confidence-fill" style={{ width: `${Math.max(4, Math.min(100, confidencePct))}%` }} />
            </div>
            <strong>{confidencePct}%</strong>
          </div>
        </div>

        <h2 className="report-title">{report.title}</h2>
        <p className="report-summary">{report.summary}</p>
      </div>

      {report.findings.length > 0 && (
        <div className="findings-section">
          <div className="findings-head">
            <span>Key findings</span>
            <span>
              {report.findings.length} {report.findings.length === 1 ? "claim" : "claims"} ·{" "}
              {totalCitations} {totalCitations === 1 ? "citation" : "citations"}
            </span>
          </div>
          <ol className="findings-list">
            {report.findings.map((finding, idx) => (
              <li key={`${finding.claim}-${idx}`} className="finding-item">
                <span className="finding-num">{String(idx + 1).padStart(2, "0")}</span>
                <div className="finding-body">
                  <p className="finding-claim">{finding.claim}</p>
                  {finding.citations.length > 0 && (
                    <div className="citation-chips">
                      {finding.citations.map((c, j) => {
                        const isActive = activeCitationId === c.chunk_id;
                        return (
                          <button
                            key={`${c.chunk_id}-${j}`}
                            type="button"
                            className={`citation-chip ${isActive ? "is-active" : ""}`}
                            onClick={() => onCitation(c)}
                            title={c.quote}
                          >
                            <span className="citation-chip-label">{formatSourceLabel(c.source)}</span>
                            {c.page != null && <span className="citation-chip-page">p.{c.page}</span>}
                            <IconArrowUpRight size={11} className="citation-chip-arrow" />
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              </li>
            ))}
          </ol>
        </div>
      )}

      {report.comparison_table_markdown && (
        <ComparisonTable md={report.comparison_table_markdown} />
      )}

      <div className="report-actions">
        <button type="button" className="report-action-btn" onClick={copyMarkdown}>
          {copied ? <IconCheck size={13} /> : <IconCopy size={13} />}
          <span>{copied ? "Copied Markdown" : "Copy memo"}</span>
        </button>
        <button type="button" className="report-action-btn" onClick={downloadMarkdown}>
          <IconDownload size={13} />
          <span>Export .md</span>
        </button>
        {totalCitations > 0 && (
          <button type="button" className="report-action-btn is-accent" onClick={onOpenEvidence}>
            <IconBookOpen size={13} />
            <span>Inspect sources</span>
          </button>
        )}
      </div>
    </div>
  );
}

function ComparisonTable({ md }: { md: string }) {
  const rows = md
    .trim()
    .split("\n")
    .filter((l) => l.trim() && !/^[\s|:-]+$/.test(l))
    .map((l) =>
      l
        .trim()
        .replace(/^\||\|$/g, "")
        .split("|")
        .map((c) => c.trim())
    );
  const [head, ...body] = rows;
  if (!head || head.length === 0) return null;

  return (
    <div className="comparison-block">
      <div className="comparison-head">
        <span>Comparison matrix</span>
      </div>
      <div className="comparison-scroll">
        <table className="comparison-table">
          <thead>
            <tr>
              {head.map((cell, i) => (
                <th key={i}>{cell}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {body.map((row, i) => (
              <tr key={i}>
                {row.map((cell, j) => (
                  <td key={j}>{cell}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
