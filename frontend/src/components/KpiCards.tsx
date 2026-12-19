import type { ReviewRecord, Severity } from "../types";

interface KpiCardsProps {
  record: ReviewRecord | null;
  liveTokenEstimate: number;
  configuredBudget: number;
}

export function KpiCards({ record, liveTokenEstimate, configuredBudget }: KpiCardsProps) {
  const findings = record?.findings ?? [];
  const counts: Record<Severity, number> = {
    critical: 0,
    high: 0,
    medium: 0,
    low: 0,
  };
  for (const f of findings) {
    if (f.severity in counts) counts[f.severity] += 1;
  }

  const budget = record?.token_budget || configuredBudget;
  const estimate = record?.token_estimate ?? liveTokenEstimate;
  const pct = budget > 0 ? Math.min(100, Math.round((estimate / budget) * 100)) : 0;
  const batchCount = record?.batch_count ?? (estimate > budget ? Math.ceil(estimate / budget) : 1);

  const inlineCount = record?.inline_comment_count ?? 0;
  const summaryOnlyCount = record?.summary_only_count ?? 0;

  return (
    <div className="kpi-grid">
      <div className="kpi-card">
        <div className="kpi-label">Review Decision</div>
        <div className="kpi-value">
          {record ? (
            <span className={`badge ${record.decision === "REQUEST_CHANGES" ? "critical" : "ok"}`}>
              {record.decision}
            </span>
          ) : (
            <span style={{ color: "var(--muted)", fontSize: "0.95rem" }}>Awaiting run</span>
          )}
        </div>
        <div className="step-sub">
          {record
            ? record.posted_to_github
              ? "Posted to GitHub PR"
              : "Dry Run (No GitHub write)"
            : "Default dry_run=true protection"}
        </div>
      </div>

      <div className="kpi-card">
        <div className="kpi-label">Severity Counts ({findings.length})</div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <span className="badge critical">C: {counts.critical}</span>
          <span className="badge high">H: {counts.high}</span>
          <span className="badge medium">M: {counts.medium}</span>
          <span className="badge low">L: {counts.low}</span>
        </div>
        <div className="step-sub">
          {record ? `Files scanned: ${record.files_scanned}` : "5 parallel specialists"}
        </div>
      </div>

      <div className="kpi-card">
        <div className="kpi-label">Token Budget / Batching</div>
        <div className="kpi-value" style={{ fontSize: "1rem" }}>
          {estimate.toLocaleString()} / {budget.toLocaleString()} tok
        </div>
        <div className="meter-track">
          <div
            className={`meter-fill ${batchCount > 1 ? "warn" : ""}`}
            style={{ width: `${pct}%` }}
          />
        </div>
        <div className="step-sub">
          {batchCount > 1
            ? `Auto-split into ${batchCount} batches (0 files skipped)`
            : `${pct}% of single-batch budget`}
        </div>
      </div>

      <div className="kpi-card">
        <div className="kpi-label">GitHub Comment Mapping</div>
        <div className="kpi-value" style={{ fontSize: "1rem" }}>
          {inlineCount} / 25 inline
        </div>
        <div className="step-sub">
          Summary-only / overflow: <strong>{summaryOnlyCount}</strong>
        </div>
      </div>
    </div>
  );
}
