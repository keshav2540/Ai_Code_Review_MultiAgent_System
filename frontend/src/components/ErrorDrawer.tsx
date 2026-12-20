import { AlertTriangle, Check, Copy, RefreshCw, X } from "lucide-react";
import { useState } from "react";
import type { ReviewError } from "../types";

interface ErrorDrawerProps {
  open: boolean;
  errors: ReviewError[];
  onClose: () => void;
  onRetry?: () => void;
}

export function ErrorDrawer({ open, errors, onClose, onRetry }: ErrorDrawerProps) {
  const [copiedCode, setCopiedCode] = useState<string | null>(null);

  if (!open) return null;

  const copyFix = async (code: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedCode(code);
      setTimeout(() => setCopiedCode(null), 1500);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div className="drawer-backdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="drawer" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <AlertTriangle size={18} color="var(--warning)" />
            <h2 style={{ margin: 0, fontSize: "1.05rem" }}>Troubleshooting & Error Diagnostics</h2>
          </div>
          <button className="secondary-btn" onClick={onClose} aria-label="Close drawer">
            <X size={15} /> Close
          </button>
        </div>

        {errors.length === 0 ? (
          <div className="panel" style={{ background: "var(--surface-2)" }}>
            <p style={{ margin: 0, color: "var(--muted)", fontSize: "0.86rem" }}>
              No errors or warnings recorded for the current session.
            </p>
          </div>
        ) : (
          errors.map((err, idx) => (
            <div key={`${err.code}-${idx}`} className="panel" style={{ background: "var(--surface-2)" }}>
              <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                <span className={`badge ${err.severity === "error" ? "critical" : "medium"}`}>
                  {err.code}
                </span>
                <span className="step-sub mono">
                  stage: {err.stage} •{" "}
                  {err.retryable
                    ? "retryable"
                    : err.severity === "error"
                    ? "action required"
                    : "warning"}
                </span>
              </div>

              <h3 style={{ margin: "10px 0 6px", fontSize: "0.94rem" }}>{err.summary}</h3>

              <div className="field" style={{ marginBottom: 10 }}>
                <label>Root Cause</label>
                <div className="fix-box" style={{ marginTop: 0 }}>
                  {err.root_cause}
                </div>
              </div>

              <div className="field">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <label>Suggested Fix</label>
                  <button
                    className="secondary-btn"
                    style={{ padding: "3px 8px", fontSize: "0.72rem" }}
                    onClick={() => copyFix(`${err.code}-${idx}`, err.suggested_fix)}
                  >
                    {copiedCode === `${err.code}-${idx}` ? <Check size={12} /> : <Copy size={12} />}
                    {copiedCode === `${err.code}-${idx}` ? "Copied" : "Copy Fix"}
                  </button>
                </div>
                <div className="fix-box" style={{ marginTop: 0 }}>
                  {err.suggested_fix}
                </div>
              </div>

              {err.retryable && onRetry && (
                <div style={{ marginTop: 10 }}>
                  <button className="secondary-btn" onClick={onRetry}>
                    <RefreshCw size={13} /> Retry Review Run
                  </button>
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
