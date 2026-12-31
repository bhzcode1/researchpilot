"use client";

import { useRef, useState } from "react";
import type { SourceItem, ThemeMode, ThreadSummary } from "../lib/types";
import {
  BrandMark,
  IconAlert,
  IconCheck,
  IconFileText,
  IconGlobe,
  IconLink,
  IconLoader,
  IconMessage,
  IconMoon,
  IconPlus,
  IconSidebarLeft,
  IconSun,
  IconUpload,
  IconX,
} from "./Icons";

type SidebarProps = {
  open: boolean;
  onClose: () => void;
  user: string;
  sources: SourceItem[];
  onIngestUrl: (url: string) => void;
  onIngestFile: (file: File) => void;
  onRemoveSource: (id: string) => void;
  threads: ThreadSummary[];
  activeThreadId: string;
  onSelectThread: (id: string) => void;
  onNewThread: () => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
};

export function Sidebar({
  open,
  onClose,
  user,
  sources,
  onIngestUrl,
  onIngestFile,
  onRemoveSource,
  threads,
  activeThreadId,
  onSelectThread,
  onNewThread,
  theme,
  onToggleTheme,
}: SidebarProps) {
  const [url, setUrl] = useState("");
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  function submitUrl(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = url.trim();
    if (!cleaned || !user) return;
    onIngestUrl(cleaned);
    setUrl("");
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragging(false);
    if (!user) return;
    const file = e.dataTransfer.files?.[0];
    if (file) onIngestFile(file);
  }

  const readyCount = sources.filter((s) => s.status === "ready").length;

  return (
    <>
      {open && <div className="sidebar-backdrop" onClick={onClose} aria-hidden="true" />}
      <aside className={`sidebar ${open ? "is-open" : "is-collapsed"}`} aria-label="Workspace sidebar">
        <div className="sidebar-header">
          <div className="brand-lockup">
            <span className="brand-icon-wrap">
              <BrandMark size={18} />
            </span>
            <div className="brand-text">
              <span className="brand-name">ResearchPilot</span>
              <span className="brand-sub">Research Desk</span>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn sidebar-collapse-btn"
            onClick={onClose}
            aria-label="Collapse sidebar"
            title="Collapse sidebar"
          >
            <IconSidebarLeft size={16} />
          </button>
        </div>

        <div className="sidebar-primary-action">
          <button type="button" className="new-thread-btn" onClick={onNewThread}>
            <IconPlus size={15} />
            <span>New research</span>
          </button>
        </div>

        <div className="sidebar-scroll">
          <section className="sidebar-section">
            <div className="section-head">
              <span className="section-label">Working set</span>
              <span className="section-count" title={`${readyCount} ready sources`}>
                {readyCount}/{sources.length}
              </span>
            </div>

            <form className="url-form" onSubmit={submitUrl}>
              <div className="url-input-wrap">
                <IconLink size={13} className="url-icon" />
                <input
                  id="source-url-input"
                  type="url"
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="Paste PDF or web URL…"
                  disabled={!user}
                  aria-label="Source URL"
                />
                <button
                  type="submit"
                  className="url-add-btn"
                  disabled={!url.trim() || !user}
                  aria-label="Add source URL"
                >
                  <IconPlus size={14} />
                </button>
              </div>
            </form>

            <div
              className={`dropzone ${dragging ? "is-dragging" : ""} ${!user ? "is-disabled" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                if (user) setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              onClick={() => user && fileRef.current?.click()}
              role="button"
              tabIndex={0}
              aria-label="Upload PDF document"
              onKeyDown={(e) => {
                if ((e.key === "Enter" || e.key === " ") && user) {
                  e.preventDefault();
                  fileRef.current?.click();
                }
              }}
            >
              <input
                ref={fileRef}
                type="file"
                accept="application/pdf,.pdf"
                disabled={!user}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (file) onIngestFile(file);
                }}
                hidden
              />
              <span className="dropzone-icon">
                <IconUpload size={15} />
              </span>
              <span className="dropzone-copy">
                <strong>{dragging ? "Release to upload PDF" : "Upload filings & PDFs"}</strong>
                <small>Drop or browse · up to 20 MB</small>
              </span>
            </div>

            {sources.length > 0 ? (
              <ul className="source-list">
                {sources.map((item) => (
                  <li key={item.id} className={`source-item is-${item.status}`}>
                    <span className={`source-badge kind-${item.kind}`}>
                      {item.kind === "pdf" ? (
                        <IconFileText size={13} />
                      ) : (
                        <IconGlobe size={13} />
                      )}
                    </span>
                    <div className="source-meta">
                      <span className="source-title" title={item.source}>
                        {item.label}
                      </span>
                      <span className="source-sub">
                        {item.status === "adding" && "Indexing document…"}
                        {item.status === "ready" && `${item.chunks ?? 0} chunks indexed`}
                        {item.status === "error" && (item.error || "Could not ingest")}
                      </span>
                    </div>
                    <span className="source-state">
                      {item.status === "adding" && <IconLoader size={13} />}
                      {item.status === "ready" && <IconCheck size={13} className="ok-icon" />}
                      {item.status === "error" && <IconAlert size={13} className="err-icon" />}
                    </span>
                    {item.status !== "adding" && (
                      <button
                        type="button"
                        className="source-remove"
                        onClick={() => onRemoveSource(item.id)}
                        aria-label={`Remove ${item.label}`}
                        title="Remove source and its indexed chunks"
                      >
                        <IconX size={12} />
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="sidebar-empty">
                Add 10-Ks, earnings PDFs, or research links to ground every answer in citations.
              </p>
            )}
          </section>

          {threads.length > 0 && (
            <section className="sidebar-section">
              <div className="section-head">
                <span className="section-label">Recent inquiries</span>
              </div>
              <ul className="thread-list">
                {threads.map((t) => (
                  <li key={t.id}>
                    <button
                      type="button"
                      className={`thread-item ${t.id === activeThreadId ? "is-active" : ""}`}
                      onClick={() => onSelectThread(t.id)}
                    >
                      <IconMessage size={13} className="thread-icon" />
                      <span className="thread-title">{t.title}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>

        <div className="sidebar-footer">
          <div className="workspace-pill">
            <span className="status-pulse" />
            <span>Local session</span>
          </div>
          <button
            type="button"
            className="theme-toggle"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
            title={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
          >
            {theme === "light" ? <IconMoon size={14} /> : <IconSun size={14} />}
          </button>
        </div>
      </aside>
    </>
  );
}
