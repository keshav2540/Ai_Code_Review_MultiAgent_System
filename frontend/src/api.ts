import type {
  FilePreviewResponse,
  ReviewConfig,
  ReviewError,
  ReviewRecord,
  StreamStepEvent,
} from "./types";

export const DEFAULT_API_BASE =
  import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export function makeBackendUnreachableError(baseUrl: string, detail?: string): ReviewError {
  return {
    code: "CORS_OR_BACKEND_UNREACHABLE",
    stage: "network",
    severity: "error",
    summary: `Cannot reach ReviewBot backend at ${baseUrl}.`,
    root_cause:
      detail ||
      "The FastAPI server is not running, the URL is wrong, or CORS_ALLOWED_ORIGINS blocked the browser origin.",
    suggested_fix:
      "1) Start FastAPI from the backend folder:\n   cd backend && .\\.venv\\Scripts\\uvicorn.exe app.main:app --reload --port 8000\n" +
      "2) Verify backend/.env includes:\n   CORS_ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://[::1]:5173\n" +
      "3) If REVIEW_API_KEY is set on the backend, enter it in the optional API Key field.",
    retryable: true,
  };
}

function buildHeaders(apiKey: string, jsonBody = true): Record<string, string> {
  const headers: Record<string, string> = {};
  if (jsonBody) {
    headers["Content-Type"] = "application/json";
  }
  if (apiKey.trim()) {
    headers["X-API-Key"] = apiKey.trim();
  }
  return headers;
}

async function parseErrorResponse(res: Response, baseUrl: string): Promise<ReviewError> {
  try {
    const data = await res.json();
    if (data?.error?.code) {
      return data.error as ReviewError;
    }
    if (data?.detail) {
      const isRouteMissing = res.status === 404 && data.detail === "Not Found";
      return {
        code: res.status === 422 ? "INVALID_REQUEST_PAYLOAD" : "INTERNAL_REVIEW_ERROR",
        stage: "request",
        severity: "error",
        summary: isRouteMissing
          ? "Backend endpoint not found (HTTP 404)."
          : `Request rejected with HTTP ${res.status}.`,
        root_cause: typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail),
        suggested_fix: isRouteMissing
          ? "Restart FastAPI in the backend folder so the latest routes (/files/preview, /paths/suggest, /prs/suggest) are loaded:\n   cd backend && .\\.venv\\Scripts\\uvicorn.exe app.main:app --reload --port 8000"
          : "Check repo format (owner/repo), PR number, branch, and path fields.",
        retryable: false,
      };
    }
  } catch {
    // Non-JSON response body
  }

  return makeBackendUnreachableError(baseUrl, `Backend returned HTTP ${res.status}.`);
}

export async function checkBackendHealth(baseUrl: string): Promise<boolean> {
  try {
    const res = await fetch(`${baseUrl.replace(/\/$/, "")}/health`, {
      method: "GET",
    });
    return res.ok;
  } catch {
    return false;
  }
}

export async function fetchReviewHistory(
  baseUrl: string,
  apiKey: string
): Promise<{ records: ReviewRecord[]; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/reviews`, {
      method: "GET",
      headers: buildHeaders(apiKey, false),
    });
    if (!res.ok) {
      return { records: [], error: await parseErrorResponse(res, cleanBase) };
    }
    const records = (await res.json()) as ReviewRecord[];
    return { records, error: null };
  } catch (err) {
    return {
      records: [],
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

function parseIgnoreGlobs(raw: string): string[] {
  return raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

export interface PrSuggestion {
  number: number;
  title: string;
  state: string;
  head_ref: string;
}

export interface SuggestPrsResult {
  pulls: PrSuggestion[];
  error: ReviewError | null;
}

export async function suggestPullRequests(
  baseUrl: string,
  apiKey: string,
  repo: string
): Promise<SuggestPrsResult> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/prs/suggest`, {
      method: "POST",
      headers: buildHeaders(apiKey, true),
      body: JSON.stringify({ repo: repo.trim() }),
    });
    if (!res.ok) {
      return { pulls: [], error: await parseErrorResponse(res, cleanBase) };
    }
    const data = (await res.json()) as { pulls?: PrSuggestion[] };
    return { pulls: data.pulls ?? [], error: null };
  } catch (err) {
    return {
      pulls: [],
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

export interface SuggestPathsResult {
  paths: string[];
  branches: string[];
  defaultBranch: string | null;
  branch: string | null;
  requestedBranchNotFound: string | null;
  error: ReviewError | null;
}

export async function suggestPaths(
  baseUrl: string,
  apiKey: string,
  repo: string,
  branch: string
): Promise<SuggestPathsResult> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/paths/suggest`, {
      method: "POST",
      headers: buildHeaders(apiKey, true),
      body: JSON.stringify({ repo: repo.trim(), branch: branch.trim() }),
    });
    if (!res.ok) {
      return {
        paths: [],
        branches: [],
        defaultBranch: null,
        branch: null,
        requestedBranchNotFound: null,
        error: await parseErrorResponse(res, cleanBase),
      };
    }
    const data = (await res.json()) as {
      paths?: string[];
      branches?: string[];
      default_branch?: string | null;
      branch?: string | null;
      requested_branch_not_found?: string | null;
    };
    return {
      paths: data.paths ?? [],
      branches: data.branches ?? [],
      defaultBranch: data.default_branch ?? null,
      branch: data.branch ?? null,
      requestedBranchNotFound: data.requested_branch_not_found ?? null,
      error: null,
    };
  } catch (err) {
    return {
      paths: [],
      branches: [],
      defaultBranch: null,
      branch: null,
      requestedBranchNotFound: null,
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

export async function previewFiles(
  baseUrl: string,
  apiKey: string,
  config: ReviewConfig
): Promise<{ preview: FilePreviewResponse | null; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  const payload: Record<string, unknown> = {
    repo: config.repo.trim(),
    mode: config.mode,
    token_budget: config.tokenBudget,
  };

  if (config.mode === "pr_review") {
    payload.pr_number = Number(config.prNumber);
  } else {
    payload.branch = config.branch.trim();
    payload.target_path = config.targetPath.trim();
    const globs = parseIgnoreGlobs(config.ignoreGlobs);
    if (globs.length > 0) {
      payload.ignore_globs = globs;
    }
  }

  try {
    const res = await fetch(`${cleanBase}/files/preview`, {
      method: "POST",
      headers: buildHeaders(apiKey, true),
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      return { preview: null, error: await parseErrorResponse(res, cleanBase) };
    }
    const preview = (await res.json()) as FilePreviewResponse;
    return { preview, error: null };
  } catch (err) {
    return {
      preview: null,
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

function buildPayload(config: ReviewConfig): Record<string, unknown> {
  const basePayload: Record<string, unknown> = {
    repo: config.repo.trim(),
    dry_run: config.dryRun,
    include_reviewbot_yml: config.includeReviewbotYml,
    include_contributing_md: config.includeContributingMd,
    token_budget: config.tokenBudget,
    enabled_agents: config.enabledAgents,
  };

  if (config.selectedFiles !== null) {
    basePayload.selected_files = config.selectedFiles;
  }

  if (config.mode === "pr_review") {
    return {
      ...basePayload,
      pr_number: Number(config.prNumber),
    };
  }

  const fullPayload: Record<string, unknown> = {
    ...basePayload,
    dry_run: true,
    branch: config.branch.trim(),
    target_path: config.targetPath.trim(),
  };

  const ignoreList = parseIgnoreGlobs(config.ignoreGlobs);
  if (ignoreList.length > 0) {
    fullPayload.ignore_globs = ignoreList;
  }
  if (config.maxFiles.trim()) {
    fullPayload.max_files = Number(config.maxFiles);
  }
  return fullPayload;
}

export async function streamReview(
  baseUrl: string,
  apiKey: string,
  config: ReviewConfig,
  callbacks: {
    onStep: (step: StreamStepEvent) => void;
    onResult: (record: ReviewRecord) => void;
    onError: (error: ReviewError) => void;
  },
  signal?: AbortSignal
): Promise<void> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  const endpoint =
    config.mode === "pr_review" ? "/review/stream" : "/full-review/stream";

  let res: Response;
  try {
    res = await fetch(`${cleanBase}${endpoint}`, {
      method: "POST",
      headers: buildHeaders(apiKey, true),
      body: JSON.stringify(buildPayload(config)),
      signal,
    });
  } catch (err) {
    if (signal?.aborted) return;
    callbacks.onError(
      makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Failed to connect"
      )
    );
    return;
  }

  if (!res.ok) {
    callbacks.onError(await parseErrorResponse(res, cleanBase));
    return;
  }

  if (!res.body) {
    callbacks.onError(
      makeBackendUnreachableError(cleanBase, "Response stream body was empty.")
    );
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processBlock = (block: string) => {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (!dataLines.length) return;
    const rawData = dataLines.join("\n");

    try {
      const parsed = JSON.parse(rawData);
      if (eventName === "step") {
        callbacks.onStep(parsed as StreamStepEvent);
      } else if (eventName === "result") {
        callbacks.onResult(parsed as ReviewRecord);
      } else if (eventName === "error" && parsed?.error) {
        callbacks.onError(parsed.error as ReviewError);
      }
    } catch {
      // Ignore malformed partial SSE frame
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || "";
    for (const part of parts) {
      if (part.trim()) processBlock(part);
    }
  }

  if (buffer.trim()) {
    processBlock(buffer);
  }
}
