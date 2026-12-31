export type Citation = {
  source: string;
  page: number | null;
  chunk_id: string;
  quote: string;
};

export type Finding = {
  claim: string;
  citations: Citation[];
};

export type Report = {
  title: string;
  summary: string;
  findings: Finding[];
  comparison_table_markdown: string | null;
  answerable: boolean;
  confidence: number;
};

export type Action = {
  name: string;
  args: Record<string, unknown>;
  description?: string;
};

export type TraceEvent = {
  node: string;
  next?: string;
};

export type Msg = {
  id: string;
  role: "user" | "assistant";
  text?: string;
  report?: Report;
  runId?: string;
  steps?: TraceEvent[];
  timestamp: number;
};

export type SourceKind = "pdf" | "web" | "youtube" | "github";

export type SourceItem = {
  id: string;
  docId?: string;
  source: string;
  label: string;
  kind: SourceKind;
  chunks: number | null;
  status: "adding" | "ready" | "error";
  error?: string;
  addedAt: number;
};

export type ThreadSummary = {
  id: string;
  title: string;
  updatedAt: number;
  msgs: Msg[];
};

export type ThemeMode = "light" | "dark";

export function detectSourceKind(source: string): SourceKind {
  const lower = source.toLowerCase();
  if (lower.includes("youtube.com") || lower.includes("youtu.be")) return "youtube";
  if (lower.includes("github.com")) return "github";
  if (lower.startsWith("http://") || lower.startsWith("https://")) {
    if (lower.endsWith(".pdf")) return "pdf";
    return "web";
  }
  return "pdf";
}

export function formatSourceLabel(source: string): string {
  if (source.startsWith("http://") || source.startsWith("https://")) {
    try {
      const u = new URL(source);
      const path = u.pathname === "/" ? "" : u.pathname.replace(/\/$/, "");
      return `${u.hostname.replace(/^www\./, "")}${path}`;
    } catch {
      return source.replace(/^https?:\/\//, "").replace(/\/$/, "");
    }
  }
  return source.split(/[\\/]/).pop() ?? source;
}

export function reportToMarkdown(report: Report): string {
  const lines: string[] = [];
  lines.push(`# ${report.title}`);
  lines.push("");
  lines.push(report.summary);
  lines.push("");
  if (report.findings.length > 0) {
    lines.push("## Key Findings");
    lines.push("");
    report.findings.forEach((f, idx) => {
      const cites = f.citations
        .map((c) => `${formatSourceLabel(c.source)}${c.page ? ` p.${c.page}` : ""}`)
        .join("; ");
      lines.push(`${idx + 1}. ${f.claim}${cites ? ` _(${cites})_` : ""}`);
    });
    lines.push("");
  }
  if (report.comparison_table_markdown) {
    lines.push("## Comparison");
    lines.push("");
    lines.push(report.comparison_table_markdown.trim());
    lines.push("");
  }
  lines.push(
    `> Status: ${report.answerable ? "Answered from working set" : "Insufficient evidence in working set"} · Confidence: ${Math.round(report.confidence * 100)}%`
  );
  return lines.join("\n");
}
