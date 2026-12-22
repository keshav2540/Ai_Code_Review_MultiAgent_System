import type {
  FilePreviewResponse,
  ReviewConfig,
  ReviewError,
  ReviewRecord,
  StreamStepEvent,
} from "./types";

export const DEFAULT_API_BASE =
  import.meta.env?.VITE_API_BASE_URL || "http://localhost:8000";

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
      "2) Verify backend/.env includes:\n   CORS_ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://[::1]:5173",
    retryable: true,
  };
}

function buildHeaders(jsonBody = true): Record<string, string> {
  const headers: Record<string, string> = {};
  if (jsonBody) {
    headers["Content-Type"] = "application/json";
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
      credentials: "include",
    });
    return res.ok;
  } catch {
    return false;
  }
}

export async function fetchReviewHistory(
  baseUrl: string
): Promise<{ records: ReviewRecord[]; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/reviews`, {
      method: "GET",
      credentials: "include",
      headers: buildHeaders(false),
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

export async function clearReviewHistory(
  baseUrl: string
): Promise<{ cleared: number; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/reviews`, {
      method: "DELETE",
      credentials: "include",
      headers: buildHeaders(false),
    });
    if (!res.ok) {
      return { cleared: 0, error: await parseErrorResponse(res, cleanBase) };
    }
    const data = (await res.json()) as { cleared?: number };
    return { cleared: data.cleared ?? 0, error: null };
  } catch (err) {
    return {
      cleared: 0,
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

export interface AuthUser {
  user_id: string;
  created_at?: string | null;
}

export interface UserSecretItem {
  key_name: string;
  label: string;
  required: boolean;
  format_hint: string;
  description: string;
  is_saved: boolean;
  masked_preview: string;
  updated_at: string | null;
  decryption_error?: boolean;
}

export async function fetchCurrentUser(
  baseUrl: string
): Promise<{ user: AuthUser | null; offline: boolean }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/auth/me`, {
      method: "GET",
      credentials: "include",
    });
    if (res.ok) {
      return { user: (await res.json()) as AuthUser, offline: false };
    }
    return { user: null, offline: false };
  } catch {
    return { user: null, offline: true };
  }
}

export async function loginUser(
  baseUrl: string,
  userId: string,
  password: string
): Promise<{ user: AuthUser | null; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/auth/login`, {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: userId.trim(), password }),
    });
    if (!res.ok) {
      return { user: null, error: await parseErrorResponse(res, cleanBase) };
    }
    return { user: (await res.json()) as AuthUser, error: null };
  } catch (err) {
    return {
      user: null,
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

export async function loginDemoUser(
  baseUrl: string
): Promise<{ user: AuthUser | null; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/auth/demo`, {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
    });
    if (!res.ok) {
      return { user: null, error: await parseErrorResponse(res, cleanBase) };
    }
    return { user: (await res.json()) as AuthUser, error: null };
  } catch (err) {
    return {
      user: null,
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

export async function registerUser(
  baseUrl: string,
  userId: string,
  password: string
): Promise<{ user: AuthUser | null; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/auth/register`, {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: userId.trim(), password }),
    });
    if (!res.ok) {
      return { user: null, error: await parseErrorResponse(res, cleanBase) };
    }
    return { user: (await res.json()) as AuthUser, error: null };
  } catch (err) {
    return {
      user: null,
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

export async function logoutUser(baseUrl: string): Promise<void> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    await fetch(`${cleanBase}/auth/logout`, {
      method: "POST",
      credentials: "include",
    });
  } catch {
    // Ignore network error on logout
  }
}

export interface UserPreferences {
  groq_model: string;
  effective_groq_model: string;
  default_groq_model: string;
  is_custom: boolean;
  updated_at: string | null;
}

export async function fetchUserPreferences(
  baseUrl: string
): Promise<{ prefs: UserPreferences | null; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/preferences`, {
      method: "GET",
      credentials: "include",
    });
    if (!res.ok) {
      return { prefs: null, error: await parseErrorResponse(res, cleanBase) };
    }
    return { prefs: (await res.json()) as UserPreferences, error: null };
  } catch (err) {
    return {
      prefs: null,
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

export async function saveUserPreferences(
  baseUrl: string,
  groqModel: string
): Promise<{ prefs: UserPreferences | null; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/preferences`, {
      method: "PUT",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ groq_model: groqModel }),
    });
    if (!res.ok) {
      return { prefs: null, error: await parseErrorResponse(res, cleanBase) };
    }
    return { prefs: (await res.json()) as UserPreferences, error: null };
  } catch (err) {
    return {
      prefs: null,
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

export interface PoolKeyItem {
  id: string;
  label: string;
  masked_preview: string;
  enabled: boolean;
  status: "active" | "cooling_down" | "invalid";
  cooling_down?: boolean;
  created_at: string | null;
  updated_at: string | null;
  last_tested_at: string | null;
}

export interface PoolKeyStatsItem {
  id: string;
  label: string;
  masked_preview: string;
  enabled: boolean;
  status: "active" | "cooling_down" | "invalid";
  models: Record<
    string,
    {
      calls?: number;
      errors_429?: number;
      errors_413?: number;
      errors_auth?: number;
      errors_5xx?: number;
      tokens_estimated?: number;
      tokens_actual?: number;
      cooldown_remaining_seconds?: number;
    }
  >;
}

export async function fetchPoolKeys(
  baseUrl: string
): Promise<{ keys: PoolKeyItem[]; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/keys`, {
      method: "GET",
      credentials: "include",
    });
    if (!res.ok) return { keys: [], error: await parseErrorResponse(res, cleanBase) };
    const data = (await res.json()) as { keys?: PoolKeyItem[] };
    return { keys: data.keys ?? [], error: null };
  } catch (err) {
    return {
      keys: [],
      error: makeBackendUnreachableError(cleanBase, err instanceof Error ? err.message : "Network error"),
    };
  }
}

export async function fetchPoolKeyStats(
  baseUrl: string
): Promise<{ keys: PoolKeyStatsItem[]; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/keys/stats`, {
      method: "GET",
      credentials: "include",
    });
    if (!res.ok) return { keys: [], error: await parseErrorResponse(res, cleanBase) };
    const data = (await res.json()) as { keys?: PoolKeyStatsItem[] };
    return { keys: data.keys ?? [], error: null };
  } catch (err) {
    return {
      keys: [],
      error: makeBackendUnreachableError(cleanBase, err instanceof Error ? err.message : "Network error"),
    };
  }
}

export async function addPoolKey(
  baseUrl: string,
  label: string,
  apiKey: string
): Promise<{ item: PoolKeyItem | null; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/keys`, {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label: label.trim(), api_key: apiKey.trim() }),
    });
    if (!res.ok) return { item: null, error: await parseErrorResponse(res, cleanBase) };
    return { item: (await res.json()) as PoolKeyItem, error: null };
  } catch (err) {
    return {
      item: null,
      error: makeBackendUnreachableError(cleanBase, err instanceof Error ? err.message : "Network error"),
    };
  }
}

export async function updatePoolKey(
  baseUrl: string,
  keyId: string,
  patch: { enabled?: boolean; label?: string }
): Promise<{ item: PoolKeyItem | null; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/keys/${encodeURIComponent(keyId)}`, {
      method: "PATCH",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (!res.ok) return { item: null, error: await parseErrorResponse(res, cleanBase) };
    return { item: (await res.json()) as PoolKeyItem, error: null };
  } catch (err) {
    return {
      item: null,
      error: makeBackendUnreachableError(cleanBase, err instanceof Error ? err.message : "Network error"),
    };
  }
}

export async function deletePoolKey(
  baseUrl: string,
  keyId: string
): Promise<{ deleted: boolean; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/keys/${encodeURIComponent(keyId)}`, {
      method: "DELETE",
      credentials: "include",
    });
    if (!res.ok) return { deleted: false, error: await parseErrorResponse(res, cleanBase) };
    return { deleted: true, error: null };
  } catch (err) {
    return {
      deleted: false,
      error: makeBackendUnreachableError(cleanBase, err instanceof Error ? err.message : "Network error"),
    };
  }
}

export async function testPoolKey(
  baseUrl: string,
  keyId: string
): Promise<{
  valid: boolean;
  status: "active" | "invalid";
  detail: string;
  error: ReviewError | null;
}> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/keys/${encodeURIComponent(keyId)}/test`, {
      method: "POST",
      credentials: "include",
    });
    if (!res.ok) {
      return {
        valid: false,
        status: "invalid",
        detail: "Key test failed.",
        error: await parseErrorResponse(res, cleanBase),
      };
    }
    const data = (await res.json()) as {
      valid: boolean;
      status: "active" | "invalid";
      detail: string;
    };
    return { valid: data.valid, status: data.status, detail: data.detail, error: null };
  } catch (err) {
    return {
      valid: false,
      status: "invalid",
      detail: "Network error.",
      error: makeBackendUnreachableError(cleanBase, err instanceof Error ? err.message : "Network error"),
    };
  }
}

export async function fetchUserSecrets(
  baseUrl: string
): Promise<{ secrets: UserSecretItem[]; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/secrets`, {
      method: "GET",
      credentials: "include",
    });
    if (!res.ok) {
      return { secrets: [], error: await parseErrorResponse(res, cleanBase) };
    }
    const data = (await res.json()) as { secrets?: UserSecretItem[] };
    return { secrets: data.secrets ?? [], error: null };
  } catch (err) {
    return {
      secrets: [],
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

export async function saveUserSecret(
  baseUrl: string,
  keyName: string,
  value: string
): Promise<{
  item: { key_name: string; masked_preview: string; updated_at: string } | null;
  error: ReviewError | null;
}> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/secrets`, {
      method: "PUT",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key_name: keyName, value }),
    });
    if (!res.ok) {
      return { item: null, error: await parseErrorResponse(res, cleanBase) };
    }
    return {
      item: (await res.json()) as {
        key_name: string;
        masked_preview: string;
        updated_at: string;
      },
      error: null,
    };
  } catch (err) {
    return {
      item: null,
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
}

export async function testUserSecret(
  baseUrl: string,
  keyName: string
): Promise<{ valid: boolean; detail: string; error: ReviewError | null }> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/settings/secrets/test`, {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ key_name: keyName }),
    });
    if (!res.ok) {
      return {
        valid: false,
        detail: "Test request failed.",
        error: await parseErrorResponse(res, cleanBase),
      };
    }
    const data = (await res.json()) as { valid: boolean; detail: string };
    return { valid: data.valid, detail: data.detail, error: null };
  } catch (err) {
    return {
      valid: false,
      detail: "Network error.",
      error: makeBackendUnreachableError(
        cleanBase,
        err instanceof Error ? err.message : "Network error"
      ),
    };
  }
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
  repo: string
): Promise<SuggestPrsResult> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/prs/suggest`, {
      method: "POST",
      credentials: "include",
      headers: buildHeaders(true),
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
  repo: string,
  branch: string
): Promise<SuggestPathsResult> {
  const cleanBase = baseUrl.replace(/\/$/, "");
  try {
    const res = await fetch(`${cleanBase}/paths/suggest`, {
      method: "POST",
      credentials: "include",
      headers: buildHeaders(true),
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
      credentials: "include",
      headers: buildHeaders(true),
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
      credentials: "include",
      headers: buildHeaders(true),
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
