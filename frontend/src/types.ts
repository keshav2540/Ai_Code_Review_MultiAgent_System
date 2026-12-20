export type ReviewMode = "pr_review" | "full_code";

export type AgentName =
  | "security"
  | "bug_logic"
  | "performance"
  | "style"
  | "tests";

export type Severity = "critical" | "high" | "medium" | "low";

export type Category =
  | "security"
  | "bug"
  | "performance"
  | "style"
  | "tests"
  | "error-handling";

export const ALL_CATEGORIES: { id: Category; label: string }[] = [
  { id: "security", label: "Security" },
  { id: "bug", label: "Bug" },
  { id: "error-handling", label: "Error Handling" },
  { id: "performance", label: "Performance" },
  { id: "style", label: "Style" },
  { id: "tests", label: "Tests" },
];

export type StepStatus = "pending" | "running" | "completed" | "partial" | "warning" | "skipped" | "failed";

export interface ReviewError {
  code: string;
  stage: string;
  severity: "error" | "warning";
  summary: string;
  root_cause: string;
  suggested_fix: string;
  retryable: boolean;
}

export interface Finding {
  agent: AgentName | string;
  file: string;
  line: number;
  severity: Severity;
  category?: Category;
  message: string;
  suggestion: string;
  code_fix?: string;
  line_unverified?: boolean;
  fix_needs_review?: boolean;
  merged_agents?: string[];
}

export interface CoverageReport {
  status?: "ok" | "n/a";
  files_reviewed: number;
  files_skipped: number;
  files_truncated: number;
  batches_used: number;
  total_functions: number;
  reviewed_functions: number;
  uncovered_functions: { file: string; name: string; start_line: number; end_line: number }[];
  per_file: {
    file: string;
    supported?: boolean;
    status?: "ok" | "n/a";
    total_functions: number;
    reviewed_functions: number;
    covered_names: string[];
    uncovered_names: string[];
  }[];
}

export interface PipelineSteps {
  fastapi: StepStatus;
  fetch: StepStatus;
  agents: StepStatus;
  aggregate: StepStatus;
  summarize: StepStatus;
  post_review: StepStatus;
}

export type AgentStatuses = Record<AgentName, StepStatus>;

export interface ReviewRecord {
  id: string;
  mode: ReviewMode;
  repo: string;
  pr_number: number | null;
  branch: string | null;
  target_path: string;
  pr_title: string;
  decision: "COMMENT" | "REQUEST_CHANGES";
  summary: string;
  findings: Finding[];
  coverage?: CoverageReport | null;
  errors: ReviewError[];
  token_estimate: number;
  token_budget: number;
  batch_count?: number;
  trimmed_files: string[];
  files_scanned: number;
  files_skipped: number;
  inline_comment_count: number;
  summary_only_count: number;
  pipeline_steps: PipelineSteps;
  agent_statuses: AgentStatuses;
  posted_to_github: boolean;
  created_at: string;
}

export interface StreamStepEvent {
  step: string;
  pipeline_steps: PipelineSteps;
  agent_statuses: AgentStatuses;
  token_estimate: number;
}

export interface PreviewFileItem {
  path: string;
  status: string;
  size_bytes: number;
  estimated_tokens: number;
  skipped: boolean;
  skip_reason: string | null;
  within_budget: boolean;
}

export interface FilePreviewResponse {
  repo: string;
  mode: ReviewMode;
  branch: string | null;
  pr_number: number | null;
  total_files: number;
  reviewable_files: number;
  total_estimated_tokens: number;
  token_budget: number;
  effective_file_budget: number;
  truncated: boolean;
  directory_paths?: string[];
  files: PreviewFileItem[];
}

export interface ReviewConfig {
  mode: ReviewMode;
  repo: string;
  prNumber: string;
  dryRun: boolean;
  branch: string;
  targetPath: string;
  ignoreGlobs: string;
  maxFiles: string;
  includeReviewbotYml: boolean;
  includeContributingMd: boolean;
  tokenBudget: number;
  enabledAgents: AgentName[];
  selectedFiles: string[] | null;
}

export const ALL_AGENTS: { id: AgentName; label: string; description: string }[] = [
  { id: "security", label: "Security", description: "Injections, secrets, XSS, auth, crypto" },
  { id: "bug_logic", label: "Bug / Logic", description: "Null derefs, off-by-one, race conditions" },
  { id: "performance", label: "Performance", description: "N+1 queries, nested loops, blocking async" },
  { id: "style", label: "Style", description: "Naming, dead code, duplication, SOLID" },
  { id: "tests", label: "Tests", description: "Missing coverage & edge-case tests" },
];
