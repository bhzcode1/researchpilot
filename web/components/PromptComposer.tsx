"use client";

import { useEffect, useRef, useState } from "react";
import { IconArrowUp, IconPaperclip, IconStop } from "./Icons";
import { PromptMascot } from "./PromptMascot";

type PromptComposerProps = {
  value: string;
  onChange: (v: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  onAttachFile: (file: File) => void;
  disabled: boolean;
  busy: boolean;
  sourceCount: number;
};

export function PromptComposer({
  value,
  onChange,
  onSubmit,
  onStop,
  onAttachFile,
  disabled,
  busy,
  sourceCount,
}: PromptComposerProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [focused, setFocused] = useState(false);

  const mascotState = busy ? "thinking" : focused || value.length > 0 ? "typing" : "idle";

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [value]);

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!busy && value.trim() && !disabled) onSubmit();
    }
  }

  const nearLimit = value.length > 3400;

  return (
    <div className="composer-dock">
      <form
        className={`composer-shell ${busy ? "is-busy" : ""}`}
        onSubmit={(e) => {
          e.preventDefault();
          if (!busy && value.trim() && !disabled) onSubmit();
        }}
      >
        <PromptMascot state={mascotState} textLength={value.length} />
        <textarea
          ref={textareaRef}
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
          onKeyDown={handleKeyDown}
          placeholder="Ask about filings, compare theses, or request a cited memo…"
          maxLength={4000}
          disabled={disabled || busy}
          aria-label="Research prompt"
          className="composer-textarea"
        />

        <div className="composer-toolbar">
          <div className="composer-tools-left">
            <input
              ref={fileRef}
              type="file"
              accept="application/pdf,.pdf"
              hidden
              disabled={disabled}
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = "";
                if (file) onAttachFile(file);
              }}
            />
            <button
              type="button"
              className="composer-attach-btn"
              onClick={() => fileRef.current?.click()}
              disabled={disabled}
              title="Attach PDF to working set"
              aria-label="Attach PDF"
            >
              <IconPaperclip size={15} />
              <span>Attach PDF</span>
            </button>
            {sourceCount > 0 && (
              <span className="composer-source-pill">
                {sourceCount} {sourceCount === 1 ? "source" : "sources"} ready
              </span>
            )}
          </div>

          <div className="composer-tools-right">
            {nearLimit && (
              <span className="composer-count">{value.length}/4000</span>
            )}
            {busy ? (
              <button
                type="button"
                className="composer-send-btn is-stop"
                onClick={onStop}
                aria-label="Stop streaming"
                title="Stop generating"
              >
                <IconStop size={15} />
              </button>
            ) : (
              <button
                type="submit"
                className="composer-send-btn"
                disabled={disabled || !value.trim()}
                aria-label="Send research question"
                title="Send (Enter)"
              >
                <IconArrowUp size={16} />
              </button>
            )}
          </div>
        </div>
      </form>
      <p className="composer-disclaimer">
        Grounded in your uploaded sources · Verify citations before acting on research.
      </p>
    </div>
  );
}
