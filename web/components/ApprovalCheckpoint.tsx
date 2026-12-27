"use client";

import type { Action } from "../lib/types";
import { IconAlert, IconCheck, IconCode, IconMail, IconX } from "./Icons";

type ApprovalCheckpointProps = {
  actions: Action[];
  onDecide: (decision: "approve" | "reject") => void;
};

export function ApprovalCheckpoint({ actions, onDecide }: ApprovalCheckpointProps) {
  return (
    <div className="approval-overlay" role="dialog" aria-modal="true" aria-labelledby="approval-heading">
      <div className="approval-modal">
        <div className="approval-header">
          <span className="approval-icon">
            <IconAlert size={18} />
          </span>
          <div>
            <span className="approval-kicker">Permission checkpoint</span>
            <h2 id="approval-heading">Review requested action</h2>
            <p>
              The research agent is paused until you approve or reject each tool call below.
            </p>
          </div>
        </div>

        <div className="approval-list">
          {actions.map((action, idx) => {
            const isPython = action.name === "run_python";
            const isEmail = action.name === "draft_email";

            return (
              <div key={`${action.name}-${idx}`} className="approval-item">
                <div className="approval-item-head">
                  <span className="approval-type-badge">
                    {isPython ? (
                      <>
                        <IconCode size={12} /> Code execution
                      </>
                    ) : isEmail ? (
                      <>
                        <IconMail size={12} /> Email draft
                      </>
                    ) : (
                      "Tool call"
                    )}
                  </span>
                  <code>{action.name}</code>
                </div>

                {isPython ? (
                  <pre className="approval-code">{String(action.args.code ?? "")}</pre>
                ) : isEmail ? (
                  <div className="approval-email">
                    <div className="email-field">
                      <span>To</span>
                      <strong>{String(action.args.to ?? "")}</strong>
                    </div>
                    <div className="email-field">
                      <span>Subject</span>
                      <strong>{String(action.args.subject ?? "")}</strong>
                    </div>
                    <div className="email-body">{String(action.args.body ?? "")}</div>
                    <small>Creates a draft only — does not send an email.</small>
                  </div>
                ) : (
                  <pre className="approval-code">{JSON.stringify(action.args, null, 2)}</pre>
                )}
              </div>
            );
          })}
        </div>

        <div className="approval-footer">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => onDecide("reject")}
          >
            <IconX size={14} />
            <span>Reject</span>
          </button>
          <button
            type="button"
            className="btn-primary"
            onClick={() => onDecide("approve")}
          >
            <IconCheck size={14} />
            <span>Approve & continue</span>
          </button>
        </div>
      </div>
    </div>
  );
}
