"use client";

import { useState } from "react";

type MascotState = "idle" | "typing" | "thinking";

type PromptMascotProps = {
  state: MascotState;
  textLength: number;
};

/**
 * Lightweight SVG cartoon pilot mascot perched on the prompt bar rim.
 * Pure CSS transform/opacity animations (GPU-accelerated) and respects reduced motion.
 */
export function PromptMascot({ state, textLength }: PromptMascotProps) {
  const [hopping, setHopping] = useState(false);

  // Subtle horizontal pupil glance as the user types along the prompt bar
  const lookX =
    state === "typing"
      ? Math.min(2.2, Math.max(-2.2, (textLength % 28) / 7 - 2))
      : state === "thinking"
        ? 0
        : 0;
  const lookY = state === "typing" ? 1.1 : state === "thinking" ? -0.9 : 0;

  function triggerHop() {
    setHopping(false);
    requestAnimationFrame(() => setHopping(true));
  }

  return (
    <button
      type="button"
      className={`prompt-mascot is-${state} ${hopping ? "is-hopping" : ""}`}
      onClick={triggerHop}
      onAnimationEnd={() => setHopping(false)}
      title={
        state === "thinking"
          ? "ResearchPilot is scanning your sources…"
          : state === "typing"
            ? "Reading your question…"
            : "Hi! Ask me anything about your documents"
      }
      aria-label="ResearchPilot mascot"
    >
      <svg
        viewBox="0 0 64 56"
        width="56"
        height="49"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className="mascot-svg"
        aria-hidden="true"
      >
        {/* Floating sparks while thinking */}
        <g className="mascot-sparks">
          <circle cx="10" cy="14" r="2.2" fill="var(--accent)" />
          <circle cx="55" cy="12" r="1.8" fill="var(--ok)" />
          <path
            d="M50 22l1.4-3.2L52.8 22 56 23.4l-3.2 1.4-1.4 3.2-1.4-3.2L46.8 23.4 50 22z"
            fill="var(--accent)"
          />
        </g>

        {/* Bouncy antenna */}
        <g className="mascot-antenna">
          <path
            d="M32 14V7"
            stroke="var(--ink-secondary)"
            strokeWidth="2.4"
            strokeLinecap="round"
          />
          <circle
            cx="32"
            cy="5.5"
            r="3.2"
            fill={state === "thinking" ? "var(--ok)" : "var(--accent)"}
            className="mascot-orb"
          />
        </g>

        {/* Cute body/head group */}
        <g className="mascot-head">
          {/* Aviator ear puffs */}
          <rect
            x="8"
            y="24"
            width="6"
            height="12"
            rx="3"
            fill="var(--accent)"
          />
          <rect
            x="50"
            y="24"
            width="6"
            height="12"
            rx="3"
            fill="var(--accent)"
          />

          {/* Main rounded head */}
          <rect
            x="12"
            y="14"
            width="40"
            height="32"
            rx="15"
            fill="var(--surface)"
            stroke="var(--border-strong)"
            strokeWidth="2.2"
          />

          {/* Soft visor screen */}
          <rect
            x="17"
            y="20"
            width="30"
            height="18"
            rx="9"
            fill="var(--mascot-visor)"
          />

          {/* Rosy cheeks */}
          <ellipse cx="21" cy="34" rx="2.6" ry="1.4" fill="var(--accent)" opacity="0.38" />
          <ellipse cx="43" cy="34" rx="2.6" ry="1.4" fill="var(--accent)" opacity="0.38" />

          {/* Eyes */}
          <g
            className="mascot-eyes"
            style={{
              transform: `translate(${lookX.toFixed(2)}px, ${lookY.toFixed(2)}px)`,
            }}
          >
            <g className="mascot-eye-blink">
              <ellipse cx="25.5" cy="28.5" rx="3" ry="3.6" fill="var(--mascot-eye)" />
              <circle cx="24.5" cy="27.2" r="1.1" fill="#ffffff" />

              <ellipse cx="38.5" cy="28.5" rx="3" ry="3.6" fill="var(--mascot-eye)" />
              <circle cx="37.5" cy="27.2" r="1.1" fill="#ffffff" />
            </g>
          </g>

          {/* Expression mouth */}
          {state === "thinking" ? (
            <circle cx="32" cy="34.2" r="1.9" fill="var(--accent)" className="mascot-mouth-pulse" />
          ) : state === "typing" ? (
            <path
              d="M28.5 34.2c1.1 1.4 2.3 2 3.5 2s2.4-.6 3.5-2"
              stroke="var(--mascot-eye)"
              strokeWidth="1.9"
              strokeLinecap="round"
            />
          ) : (
            <path
              d="M29 33.8c1 .9 2 1.3 3 1.3s2-.4 3-1.3"
              stroke="var(--mascot-eye)"
              strokeWidth="1.8"
              strokeLinecap="round"
            />
          )}
        </g>

        {/* Tiny paws gripping the top edge of the prompt bar */}
        <g className="mascot-paws">
          <rect
            x="17"
            y="43"
            width="10"
            height="7"
            rx="3.5"
            fill="var(--surface)"
            stroke="var(--border-strong)"
            strokeWidth="2"
          />
          <rect
            x="37"
            y="43"
            width="10"
            height="7"
            rx="3.5"
            fill="var(--surface)"
            stroke="var(--border-strong)"
            strokeWidth="2"
          />
        </g>
      </svg>

      {state === "thinking" && (
        <span className="mascot-bubble" aria-hidden="true">
          Thinking…
        </span>
      )}
    </button>
  );
}
