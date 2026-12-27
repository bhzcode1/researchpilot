"use client";

import { useEffect, useRef } from "react";

/**
 * Lightweight CSS-3D layered geometric desk visual.
 * Uses CSS custom properties updated via rAF (no React re-renders, no WebGL)
 * and respects prefers-reduced-motion automatically in CSS.
 */
export function AmbientBackdrop() {
  const stageRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    let targetX = 0;
    let targetY = 0;
    let currentX = 0;
    let currentY = 0;
    let rafId = 0;

    function tick() {
      currentX += (targetX - currentX) * 0.08;
      currentY += (targetY - currentY) * 0.08;
      if (el) {
        el.style.setProperty("--rx", `${currentY.toFixed(3)}deg`);
        el.style.setProperty("--ry", `${currentX.toFixed(3)}deg`);
      }
      if (Math.abs(targetX - currentX) > 0.01 || Math.abs(targetY - currentY) > 0.01) {
        rafId = requestAnimationFrame(tick);
      } else {
        rafId = 0;
      }
    }

    function onMove(e: PointerEvent) {
      if (e.pointerType !== "mouse") return;
      const nx = e.clientX / window.innerWidth - 0.5;
      const ny = e.clientY / window.innerHeight - 0.5;
      targetX = nx * 10;
      targetY = -ny * 8;
      if (!rafId) rafId = requestAnimationFrame(tick);
    }

    function onLeave() {
      targetX = 0;
      targetY = 0;
      if (!rafId) rafId = requestAnimationFrame(tick);
    }

    window.addEventListener("pointermove", onMove, { passive: true });
    window.addEventListener("pointerleave", onLeave);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerleave", onLeave);
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, []);

  return (
    <div ref={stageRef} className="ambient-stage" aria-hidden="true">
      <div className="ambient-glow ambient-glow-a" />
      <div className="ambient-glow ambient-glow-b" />
      <div className="depth-rig">
        <div className="depth-plane depth-plane-back">
          <div className="plane-grid" />
        </div>
        <div className="depth-plane depth-plane-mid">
          <span className="plane-bar bar-1" />
          <span className="plane-bar bar-2" />
          <span className="plane-bar bar-3" />
          <span className="plane-line" />
        </div>
        <div className="depth-plane depth-plane-front">
          <span className="plane-dot dot-a" />
          <span className="plane-dot dot-b" />
          <span className="plane-pill" />
        </div>
      </div>
    </div>
  );
}
