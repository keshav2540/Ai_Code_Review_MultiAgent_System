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
  const execMode = steps.execution_mode;
  const activeKeys = steps.active_keys ?? 1;
  const modeBadgeLabel =
    execMode === "parallel"
      ? `Parallel · ${activeKeys} keys`
      : execMode === "sequential"
      ? `Sequential · ${activeKeys} key`
      : null;

  const nodes: { key: Exclude<keyof PipelineSteps, "agents_progress" | "execution_mode" | "active_keys" | "max_concurrency">; label: string; sub: string }[] = [
    { key: "fastapi", label: "[1] FastAPI", sub: "Auth & Guardrails" },
    {
      key: "fetch",
      label: mode === "pr_review" ? "[2] fetch_diff" : "[2] fetch_repo_files",
      sub: mode === "pr_review" ? "PR Hunks & Context" : "Scoped Tree & Globs",
    },
    {
      key: "agents",
      label: execMode === "parallel" ? "5 Parallel Agents" : "5 Specialist Agents",
      sub: steps.agents_progress
        ? modeBadgeLabel
          ? `${steps.agents_progress} · ${modeBadgeLabel}`
          : steps.agents_progress
        : modeBadgeLabel || "TPM-Safe Routing",
    },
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
      <div
        className="section-title"
        style={{
          marginBottom: 10,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 8,
          flexWrap: "wrap",
        }}
      >
        <span>Live LangGraph Pipeline</span>
        {modeBadgeLabel && (
          <span
            className={`badge ${execMode === "parallel" ? "ok" : "medium"}`}
            style={{ textTransform: "none", fontWeight: 600 }}
            title={
              execMode === "parallel"
                ? `Running agents concurrently across ${activeKeys} active Groq API keys (max concurrency: ${steps.max_concurrency ?? activeKeys}).`
                : "Running safely in sequential/merged mode on 1 active Groq API key. Add 2+ keys in Settings -> Groq Key Pool for parallel execution."
            }
          >
            {execMode === "parallel" ? "⚡ " : "→ "}
            {modeBadgeLabel}
          </span>
        )}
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
