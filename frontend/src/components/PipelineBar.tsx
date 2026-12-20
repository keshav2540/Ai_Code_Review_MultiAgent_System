import { CheckCircle2, CircleDashed, AlertTriangle, Loader2, MinusCircle, XCircle } from "lucide-react";
import { ALL_AGENTS, type AgentStatuses, type PipelineSteps, type ReviewMode, type StepStatus } from "../types";

interface PipelineBarProps {
  mode: ReviewMode;
  steps: PipelineSteps;
  agentStatuses: AgentStatuses;
}

function StatusIcon({ status }: { status: StepStatus }) {
  switch (status) {
    case "completed":
      return <CheckCircle2 size={14} color="var(--success)" />;
    case "running":
      return <Loader2 size={14} color="var(--accent)" className="spin" />;
    case "warning":
    case "partial":
      return <AlertTriangle size={14} color="var(--warning)" />;
    case "failed":
      return <XCircle size={14} color="var(--danger)" />;
    case "skipped":
      return <MinusCircle size={14} color="var(--muted)" />;
    default:
      return <CircleDashed size={14} color="var(--muted)" />;
  }
}

export function PipelineBar({ mode, steps, agentStatuses }: PipelineBarProps) {
  const nodes: { key: keyof PipelineSteps; label: string; sub: string }[] = [
    { key: "fastapi", label: "[1] FastAPI", sub: "Auth & Guardrails" },
    {
      key: "fetch",
      label: mode === "pr_review" ? "[2] fetch_diff" : "[2] fetch_repo_files",
      sub: mode === "pr_review" ? "PR Hunks & Context" : "Scoped Tree & Globs",
    },
    { key: "agents", label: "5 Specialist Agents", sub: "Sequential (TPM-Safe)" },
    { key: "aggregate", label: "[3] aggregate", sub: "Recheck, Merge & Verify" },
    { key: "summarize", label: "[4] summarize", sub: "LLM + Fallback" },
    {
      key: "post_review",
      label: "[5] post_review",
      sub: mode === "full_code" ? "Disabled (Full Code)" : "Max 25 Inline",
    },
  ];

  return (
    <div className="panel">
      <div className="section-title" style={{ marginBottom: 10 }}>
        Live LangGraph Pipeline
      </div>
      <div className="pipeline-steps">
        {nodes.map((node) => {
          const st = steps[node.key];
          return (
            <div key={node.key} className={`step-card ${st}`}>
              <span className="step-status-icon" aria-label={st}>
                <StatusIcon status={st} />
              </span>
              <div className="step-header">
                <span>{node.label}</span>
              </div>
              <div className="step-sub">{node.sub}</div>
            </div>
          );
        })}
      </div>

      <div className="agent-pills-row">
        {ALL_AGENTS.map((agent) => {
          const st = agentStatuses[agent.id] || "pending";
          return (
            <span key={agent.id} className={`agent-pill ${st}`}>
              {agent.label}: <strong>{st}</strong>
            </span>
          );
        })}
      </div>
    </div>
  );
}
