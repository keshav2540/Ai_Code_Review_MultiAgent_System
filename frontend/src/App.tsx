import {
  AlertTriangle,
  Bot,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  FileCode2,
  GitPullRequest,
  Moon,
  ShieldCheck,
  Sun,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  checkBackendHealth,
  DEFAULT_API_BASE,
  fetchReviewHistory,
  makeBackendUnreachableError,
  previewFiles,
  type PrSuggestion,
  streamReview,
  suggestPaths,
  suggestPullRequests,
} from "./api";
import { ConfigPanel, type ValidationErrors } from "./components/ConfigPanel";
import { ErrorDrawer } from "./components/ErrorDrawer";
import { KpiCards } from "./components/KpiCards";
import { PipelineBar } from "./components/PipelineBar";
import {
  ALL_AGENTS,
  ALL_CATEGORIES,
  type AgentName,
  type AgentStatuses,
  type Category,
  type FilePreviewResponse,
  type PipelineSteps,
  type ReviewConfig,
  type ReviewError,
  type ReviewMode,
  type ReviewRecord,
  type Severity,
} from "./types";

type ActiveTab = "findings" | "summary" | "guardrails" | "errors";
type ThemeMode = "dark" | "light";

const REPO_PATTERN = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;

function createInitialSteps(mode: ReviewMode, dryRun: boolean): PipelineSteps {
  return {
    fastapi: "pending",
    fetch: "pending",
    agents: "pending",
    aggregate: "pending",
    summarize: "pending",
    post_review: mode === "full_code" || dryRun ? "skipped" : "pending",
  };
}

function createInitialAgents(enabledAgents: AgentName[]): AgentStatuses {
  return {
    security: enabledAgents.includes("security") ? "pending" : "skipped",
    bug_logic: enabledAgents.includes("bug_logic") ? "pending" : "skipped",
    performance: enabledAgents.includes("performance") ? "pending" : "skipped",
    style: enabledAgents.includes("style") ? "pending" : "skipped",
    tests: enabledAgents.includes("tests") ? "pending" : "skipped",
  };
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    try {
      return localStorage.getItem("reviewbot-theme") === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });
  const [apiBase, setApiBase] = useState(DEFAULT_API_BASE);
  const [apiKey, setApiKey] = useState("");
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  const [config, setConfig] = useState<ReviewConfig>({
    mode: "pr_review",
    repo: "",
    prNumber: "",
    dryRun: true,
    branch: "",
    targetPath: "",
    ignoreGlobs: "",
    maxFiles: "",
    includeReviewbotYml: true,
    includeContributingMd: true,
    tokenBudget: 6000,
    enabledAgents: ALL_AGENTS.map((a) => a.id),
    selectedFiles: null,
  });

  const [filePreview, setFilePreview] = useState<FilePreviewResponse | null>(null);
  const [loadingFiles, setLoadingFiles] = useState(false);
  const [pathSuggestions, setPathSuggestions] = useState<string[]>([]);
  const [branchSuggestions, setBranchSuggestions] = useState<string[]>([]);
  const [defaultBranch, setDefaultBranch] = useState<string | null>(null);
  const [branchWarning, setBranchWarning] = useState<string | null>(null);
  const [loadingPaths, setLoadingPaths] = useState(false);
  const [prSuggestions, setPrSuggestions] = useState<PrSuggestion[]>([]);
  const [prHint, setPrHint] = useState<string | null>(null);
  const [loadingPrs, setLoadingPrs] = useState(false);
  const [validationErrors, setValidationErrors] = useState<ValidationErrors>({});

  const [running, setRunning] = useState(false);
  const [steps, setSteps] = useState<PipelineSteps>(() =>
    createInitialSteps("pr_review", true)
  );
  const [agentStatuses, setAgentStatuses] = useState<AgentStatuses>(() =>
    createInitialAgents(ALL_AGENTS.map((a) => a.id))
  );
  const [liveTokenEstimate, setLiveTokenEstimate] = useState(0);

  const [currentRecord, setCurrentRecord] = useState<ReviewRecord | null>(null);
  const [history, setHistory] = useState<ReviewRecord[]>([]);
  const [errors, setErrors] = useState<ReviewError[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [activeTab, setActiveTab] = useState<ActiveTab>("findings");

  const [searchQuery, setSearchQuery] = useState("");
  const [severityFilter, setSeverityFilter] = useState<Severity | "all">("all");
  const [categoryFilter, setCategoryFilter] = useState<Category | "all">("all");
  const [agentFilter, setAgentFilter] = useState<string>("all");
  const [expandedFindings, setExpandedFindings] = useState<Record<number, boolean>>({});
  const [copiedSummary, setCopiedSummary] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const initialHistoryLoadedRef = useRef(false);

  const refreshHealthAndHistory = async () => {
    const ok = await checkBackendHealth(apiBase);
    setBackendOnline(ok);
    if (ok) {
      setErrors((prev) => prev.filter((e) => e.code !== "CORS_OR_BACKEND_UNREACHABLE"));
      const { records } = await fetchReviewHistory(apiBase, apiKey);
      if (records.length > 0) {
        setHistory(records);
        if (!initialHistoryLoadedRef.current) {
          initialHistoryLoadedRef.current = true;
          const latest = records[0];
          setCurrentRecord(latest);
          setSteps(latest.pipeline_steps);
          setAgentStatuses(latest.agent_statuses);
          setLiveTokenEstimate(latest.token_estimate);
          setErrors(latest.errors || []);
        }
      }
    }
  };

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("reviewbot-theme", theme);
    } catch {
      // Storage unavailable
    }
  }, [theme]);

  useEffect(() => {
    void refreshHealthAndHistory();
  }, [apiBase]);

  useEffect(() => {
    if (backendOnline === true) return;
    const timer = window.setInterval(() => {
      void refreshHealthAndHistory();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [backendOnline, apiBase, apiKey]);

  const updateConfig = (next: ReviewConfig) => {
    const repoChanged = next.repo !== config.repo;
    const repoOrBranchChanged = repoChanged || next.branch !== config.branch;
    const scopeChanged =
      repoOrBranchChanged ||
      next.prNumber !== config.prNumber ||
      next.targetPath !== config.targetPath;

    if (repoChanged) {
      setBranchSuggestions([]);
      setDefaultBranch(null);
      setPrSuggestions([]);
      setPrHint(null);
    }
    if (repoOrBranchChanged) {
      setPathSuggestions([]);
      setBranchWarning(null);
    }
    if (scopeChanged) {
      setFilePreview(null);
      next = { ...next, selectedFiles: null };
    }
    setValidationErrors({});
    setConfig(next);
  };

  const validateConfig = (forRun: boolean): boolean => {
    const nextErrors: ValidationErrors = {};
    const trimmedRepo = config.repo.trim();

    if (!trimmedRepo) {
      nextErrors.repo = "Repository is required (format: owner/repo).";
    } else if (!REPO_PATTERN.test(trimmedRepo)) {
      nextErrors.repo = "Enter a valid repository in owner/repo format.";
    }

    if (config.mode === "pr_review") {
      const prRaw = config.prNumber.trim();
      const prNum = Number(prRaw);
      if (!prRaw) {
        nextErrors.prNumber = "Pull request number is required.";
      } else if (!Number.isInteger(prNum) || prNum < 1) {
        nextErrors.prNumber = "Enter a positive integer PR number.";
      }
    }

    if (forRun && filePreview !== null && (config.selectedFiles?.length ?? 0) === 0) {
      nextErrors.selectedFiles = "Select at least one file to review, or reload files.";
    }

    setValidationErrors(nextErrors);
    return Object.keys(nextErrors).length === 0;
  };

  const switchMode = (mode: ReviewMode) => {
    setConfig((prev) => ({
      ...prev,
      mode,
      dryRun: mode === "full_code" ? true : prev.dryRun,
      selectedFiles: null,
    }));
    setFilePreview(null);
    setValidationErrors({});
    if (!running) {
      setCurrentRecord(null);
      setErrors([]);
      setLiveTokenEstimate(0);
      setSteps(createInitialSteps(mode, mode === "full_code" ? true : config.dryRun));
      setAgentStatuses(createInitialAgents(config.enabledAgents));
    }
  };

  const toggleAgent = (agent: AgentName) => {
    setConfig((prev) => {
      const exists = prev.enabledAgents.includes(agent);
      const next = exists
        ? prev.enabledAgents.filter((a) => a !== agent)
        : [...prev.enabledAgents, agent];
      if (next.length === 0) return prev;
      return { ...prev, enabledAgents: next };
    });
  };

  const handleSuggestPrs = async () => {
    const trimmedRepo = config.repo.trim();
    if (!trimmedRepo || !REPO_PATTERN.test(trimmedRepo)) {
      setValidationErrors({ repo: "Enter a valid repository (owner/repo) first." });
      return;
    }
    setLoadingPrs(true);
    setPrHint(null);
    setErrors([]);
    const res = await suggestPullRequests(apiBase, apiKey, trimmedRepo);
    setLoadingPrs(false);
    if (res.error) {
      setErrors([res.error]);
      if (res.error.code === "CORS_OR_BACKEND_UNREACHABLE") setBackendOnline(false);
      setDrawerOpen(true);
      return;
    }
    setBackendOnline(true);
    setPrSuggestions(res.pulls);
    if (res.pulls.length === 0) {
      setPrHint(
        "No pull requests found in this repository. Create a PR or switch to Full Code Review mode."
      );
    }
  };

  const handleSuggestPaths = async () => {
    const trimmedRepo = config.repo.trim();
    if (!trimmedRepo || !REPO_PATTERN.test(trimmedRepo)) {
      setValidationErrors({ repo: "Enter a valid repository (owner/repo) first." });
      return;
    }
    setLoadingPaths(true);
    setBranchWarning(null);
    setErrors([]);
    const res = await suggestPaths(apiBase, apiKey, trimmedRepo, config.branch);
    setLoadingPaths(false);
    if (res.error) {
      setErrors([res.error]);
      if (res.error.code === "CORS_OR_BACKEND_UNREACHABLE") setBackendOnline(false);
      setDrawerOpen(true);
      return;
    }
    setBackendOnline(true);
    setPathSuggestions(res.paths);
    setBranchSuggestions(res.branches);
    setDefaultBranch(res.defaultBranch);
    if (res.requestedBranchNotFound) {
      setBranchWarning(
        `Branch '${res.requestedBranchNotFound}' not found. Showing paths for '${res.branch}'. Pick a valid branch below.`
      );
    }
  };

  const handleLoadFiles = async () => {
    if (!validateConfig(false)) return;
    setLoadingFiles(true);
    setErrors([]);

    const { preview, error } = await previewFiles(apiBase, apiKey, config);
    setLoadingFiles(false);

    if (error || !preview) {
      if (error) {
        setErrors([error]);
        if (error.code === "CORS_OR_BACKEND_UNREACHABLE") setBackendOnline(false);
        if (
          config.mode === "pr_review" &&
          error.code === "GITHUB_AUTH_OR_SCOPE_ERROR" &&
          REPO_PATTERN.test(config.repo.trim())
        ) {
          void suggestPullRequests(apiBase, apiKey, config.repo.trim()).then((prRes) => {
            if (!prRes.error) {
              setPrSuggestions(prRes.pulls);
              if (prRes.pulls.length === 0) {
                setPrHint(
                  "No pull requests found in this repository. Create a PR or switch to Full Code Review mode."
                );
              }
            }
          });
        }
        setDrawerOpen(true);
      }
      return;
    }

    setBackendOnline(true);
    setFilePreview(preview);
    if (preview.directory_paths && preview.directory_paths.length > 0) {
      setPathSuggestions(preview.directory_paths);
    }
    const autoSelected = preview.files
      .filter((f) => !f.skipped)
      .map((f) => f.path);
    setConfig((prev) => ({ ...prev, selectedFiles: autoSelected }));
  };

  const handleToggleFile = (path: string) => {
    if (!filePreview) return;
    const current = config.selectedFiles ?? [];
    if (current.includes(path)) {
      setConfig((prev) => ({
        ...prev,
        selectedFiles: current.filter((p) => p !== path),
      }));
    } else {
      setConfig((prev) => ({ ...prev, selectedFiles: [...current, path] }));
    }
    setValidationErrors((prev) => ({ ...prev, selectedFiles: undefined }));
  };

  const handleSelectAllFiles = () => {
    if (!filePreview) return;
    const ignored = new Set(
      config.ignoreGlobs
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
    );
    const allSelected = filePreview.files
      .filter((f) => !f.skipped && !ignored.has(f.path))
      .map((f) => f.path);
    setConfig((prev) => ({ ...prev, selectedFiles: allSelected }));
    setValidationErrors((prev) => ({ ...prev, selectedFiles: undefined }));
  };

  const handleToggleIgnoreEntry = (entry: string) => {
    const entries = config.ignoreGlobs
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const exists = entries.includes(entry);
    const nextEntries = exists
      ? entries.filter((item) => item !== entry)
      : [...entries, entry];

    setConfig((prev) => {
      const nextSelected =
        !exists && prev.selectedFiles !== null
          ? prev.selectedFiles.filter((p) => p !== entry)
          : prev.selectedFiles;
      return {
        ...prev,
        ignoreGlobs: nextEntries.join(", "),
        selectedFiles: nextSelected,
      };
    });
    setValidationErrors((prev) => ({ ...prev, selectedFiles: undefined }));
  };

  const handleAutoFitFiles = () => {
    if (!filePreview) return;
    const ignored = new Set(
      config.ignoreGlobs
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
    );
    const budget = filePreview.effective_file_budget;
    let used = 0;
    const selected: string[] = [];
    for (const item of filePreview.files) {
      if (item.skipped || ignored.has(item.path)) continue;
      if (used + item.estimated_tokens <= budget) {
        selected.push(item.path);
        used += item.estimated_tokens;
      }
    }
    setConfig((prev) => ({ ...prev, selectedFiles: selected }));
    setValidationErrors((prev) => ({ ...prev, selectedFiles: undefined }));
  };

  const handleClearFiles = () => {
    setConfig((prev) => ({ ...prev, selectedFiles: [] }));
  };

  const handleRunReview = async () => {
    if (!validateConfig(true)) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    initialHistoryLoadedRef.current = true;
    setRunning(true);
    setCurrentRecord(null);
    setErrors([]);
    setLiveTokenEstimate(0);
    setExpandedFindings({});
    setSteps(createInitialSteps(config.mode, config.dryRun));
    setAgentStatuses(createInitialAgents(config.enabledAgents));

    await streamReview(
      apiBase,
      apiKey,
      config,
      {
        onStep: (evt) => {
          setSteps(evt.pipeline_steps);
          setAgentStatuses(evt.agent_statuses);
          setLiveTokenEstimate(evt.token_estimate);
        },
        onResult: (record) => {
          setCurrentRecord(record);
          setSteps(record.pipeline_steps);
          setAgentStatuses(record.agent_statuses);
          setLiveTokenEstimate(record.token_estimate);
          setErrors(record.errors || []);
          setHistory((prev) => [record, ...prev.filter((r) => r.id !== record.id)]);
          setBackendOnline(true);
        },
        onError: (err) => {
          setErrors((prev) => [...prev, err]);
          if (err.code === "CORS_OR_BACKEND_UNREACHABLE") {
            setBackendOnline(false);
          }
          setSteps((prev) => ({
            ...prev,
            fetch: prev.fetch === "running" ? "failed" : prev.fetch,
            agents: prev.agents === "running" ? "failed" : prev.agents,
          }));
          setDrawerOpen(true);
        },
      },
      controller.signal
    );

    setRunning(false);
  };

  const filteredFindings = useMemo(() => {
    const list = currentRecord?.findings ?? [];
    const q = searchQuery.trim().toLowerCase();
    return list.filter((f) => {
      if (severityFilter !== "all" && f.severity !== severityFilter) return false;
      if (categoryFilter !== "all" && (f.category || "bug") !== categoryFilter) return false;
      if (agentFilter !== "all" && f.agent !== agentFilter) return false;
      if (!q) return true;
      return (
        f.file.toLowerCase().includes(q) ||
        f.message.toLowerCase().includes(q) ||
        f.suggestion.toLowerCase().includes(q) ||
        (f.code_fix || "").toLowerCase().includes(q)
      );
    });
  }, [currentRecord, searchQuery, severityFilter, categoryFilter, agentFilter]);

  const copySummary = async () => {
    if (!currentRecord?.summary) return;
    try {
      await navigator.clipboard.writeText(currentRecord.summary);
      setCopiedSummary(true);
      setTimeout(() => setCopiedSummary(false), 1500);
    } catch {
      // Clipboard unavailable
    }
  };

  const exportJson = () => {
    if (!currentRecord) return;
    const blob = new Blob([JSON.stringify(currentRecord, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `reviewbot-${currentRecord.mode}-${currentRecord.id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const openBackendDiagnostics = () => {
    if (errors.length === 0 && backendOnline === false) {
      setErrors([makeBackendUnreachableError(apiBase)]);
    }
    setDrawerOpen(true);
  };

  return (
    <div className="studio-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Bot size={20} />
          </div>
          <div>
            <h1>ReviewBot Studio</h1>
            <span>Manual Multi-Agent Code Reviewer • LangGraph + Groq</span>
          </div>
        </div>

        <div className="mode-switch" role="tablist" aria-label="Review Mode">
          <button
            className={`mode-btn ${config.mode === "pr_review" ? "active" : ""}`}
            onClick={() => switchMode("pr_review")}
            disabled={running}
          >
            <GitPullRequest size={15} /> PR Review
          </button>
          <button
            className={`mode-btn ${config.mode === "full_code" ? "active" : ""}`}
            onClick={() => switchMode("full_code")}
            disabled={running}
          >
            <FileCode2 size={15} /> Full Code Review
          </button>
        </div>

        <div className="topbar-right">
          {history.length > 0 && (
            <select
              className="select"
              style={{ width: "auto", maxWidth: 230 }}
              value={currentRecord?.id ?? ""}
              onChange={(e) => {
                const found = history.find((item) => item.id === e.target.value);
                if (found) {
                  setCurrentRecord(found);
                  setSteps(found.pipeline_steps);
                  setAgentStatuses(found.agent_statuses);
                  setLiveTokenEstimate(found.token_estimate);
                  setErrors(found.errors || []);
                }
              }}
              aria-label="Recent Runs"
            >
              <option value="" disabled>
                Recent runs ({history.length})
              </option>
              {history.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.mode === "pr_review" ? `PR #${item.pr_number}` : item.branch || "default"} •{" "}
                  {item.repo}
                </option>
              ))}
            </select>
          )}

          <button className="status-pill" onClick={openBackendDiagnostics}>
            <span className={`status-dot ${backendOnline ? "ok" : "offline"}`} />
            {backendOnline === null
              ? "Checking API..."
              : backendOnline
              ? "FastAPI Connected"
              : "Backend Offline (Fix)"}
          </button>

          <button className="secondary-btn" onClick={() => setDrawerOpen(true)}>
            <AlertTriangle size={14} /> Diagnostics ({errors.length})
          </button>

          <button
            className="secondary-btn"
            onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
            aria-label="Toggle Light/Dark Theme"
            title={theme === "dark" ? "Switch to Light Theme" : "Switch to Dark Theme"}
          >
            {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
            {theme === "dark" ? "Light" : "Dark"}
          </button>
        </div>
      </header>

      <div className="workspace-grid">
        <ConfigPanel
          config={config}
          apiBase={apiBase}
          apiKey={apiKey}
          running={running}
          loadingFiles={loadingFiles}
          loadingPaths={loadingPaths}
          loadingPrs={loadingPrs}
          prSuggestions={prSuggestions}
          prHint={prHint}
          branchSuggestions={branchSuggestions}
          defaultBranch={defaultBranch}
          branchWarning={branchWarning}
          pathSuggestions={pathSuggestions}
          filePreview={filePreview}
          validationErrors={validationErrors}
          onConfigChange={updateConfig}
          onApiBaseChange={setApiBase}
          onApiKeyChange={setApiKey}
          onToggleAgent={toggleAgent}
          onSuggestPrs={() => void handleSuggestPrs()}
          onSuggestPaths={() => void handleSuggestPaths()}
          onLoadFiles={() => void handleLoadFiles()}
          onToggleFile={handleToggleFile}
          onSelectAllFiles={handleSelectAllFiles}
          onToggleIgnoreEntry={handleToggleIgnoreEntry}
          onAutoFitFiles={handleAutoFitFiles}
          onClearFiles={handleClearFiles}
          onRunReview={() => void handleRunReview()}
        />

        <main className="main-area">
          <PipelineBar mode={config.mode} steps={steps} agentStatuses={agentStatuses} />

          <KpiCards
            record={currentRecord}
            liveTokenEstimate={liveTokenEstimate}
            configuredBudget={config.tokenBudget}
          />

          {errors.length > 0 && (
            <div
              className={`alert-banner ${
                errors.some((e) => e.severity === "error") ? "" : "warning"
              }`}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <AlertTriangle size={18} color="var(--warning)" />
                <div>
                  <strong>
                    {errors.length} Diagnostic{" "}
                    {errors.some((e) => e.severity === "error") ? "Error(s)" : "Warning(s)"}
                  </strong>
                  <div className="step-sub">
                    Latest: <span className="mono">{errors[errors.length - 1].code}</span> —{" "}
                    {errors[errors.length - 1].summary}
                  </div>
                </div>
              </div>
              <button className="secondary-btn" onClick={() => setDrawerOpen(true)}>
                Open Error Details Drawer
              </button>
            </div>
          )}

          {currentRecord && activeTab !== "summary" && (
            <div className="panel" style={{ background: "var(--surface-2)" }}>
              <div className="finding-top" style={{ marginBottom: 10 }}>
                <div className="finding-meta">
                  <span
                    className={`badge ${
                      currentRecord.decision === "REQUEST_CHANGES" ? "critical" : "ok"
                    }`}
                  >
                    {currentRecord.decision}
                  </span>
                  <strong>{currentRecord.pr_title || currentRecord.repo}</strong>
                  <span className="step-sub">
                    {currentRecord.files_scanned} file(s) scanned • {currentRecord.findings.length}{" "}
                    finding(s)
                  </span>
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <button className="secondary-btn" onClick={copySummary}>
                    {copiedSummary ? <Check size={13} /> : <Copy size={13} />}
                    {copiedSummary ? "Copied" : "Copy Summary"}
                  </button>
                  <button className="secondary-btn" onClick={exportJson}>
                    <Download size={13} /> Export JSON
                  </button>
                </div>
              </div>
              <pre className="summary-pre" style={{ margin: 0 }}>
                {currentRecord.summary}
              </pre>
            </div>
          )}

          <div className="panel">
            <div className="tabs-bar">
              <button
                className={`tab-btn ${activeTab === "findings" ? "active" : ""}`}
                onClick={() => setActiveTab("findings")}
              >
                Findings ({currentRecord?.findings?.length ?? 0})
              </button>
              <button
                className={`tab-btn ${activeTab === "summary" ? "active" : ""}`}
                onClick={() => setActiveTab("summary")}
              >
                Markdown Summary
              </button>
              <button
                className={`tab-btn ${activeTab === "guardrails" ? "active" : ""}`}
                onClick={() => setActiveTab("guardrails")}
              >
                <ShieldCheck size={14} /> Token & Security Guardrails
              </button>
              <button
                className={`tab-btn ${activeTab === "errors" ? "active" : ""}`}
                onClick={() => setActiveTab("errors")}
              >
                Error Diagnostics ({errors.length})
              </button>
            </div>

            {activeTab === "findings" && (
              <div style={{ marginTop: 12 }}>
                <div className="findings-toolbar">
                  <input
                    className="input"
                    style={{ flex: 1, minWidth: 200 }}
                    placeholder="Filter by file, message, or suggestion..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                  />
                  <select
                    className="select"
                    style={{ width: "auto" }}
                    value={severityFilter}
                    onChange={(e) => setSeverityFilter(e.target.value as Severity | "all")}
                  >
                    <option value="all">All Severities</option>
                    <option value="critical">Critical</option>
                    <option value="high">High</option>
                    <option value="medium">Medium</option>
                    <option value="low">Low</option>
                  </select>
                  <select
                    className="select"
                    style={{ width: "auto" }}
                    value={categoryFilter}
                    onChange={(e) => setCategoryFilter(e.target.value as Category | "all")}
                    aria-label="Filter by category"
                  >
                    <option value="all">All Categories</option>
                    {ALL_CATEGORIES.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.label}
                      </option>
                    ))}
                  </select>
                  <select
                    className="select"
                    style={{ width: "auto" }}
                    value={agentFilter}
                    onChange={(e) => setAgentFilter(e.target.value)}
                  >
                    <option value="all">All Agents</option>
                    {ALL_AGENTS.map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.label}
                      </option>
                    ))}
                  </select>
                </div>

                {filteredFindings.length === 0 ? (
                  <div className="empty-state">
                    {currentRecord
                      ? currentRecord.findings.length === 0
                        ? `Clean review — 0 issues detected across ${currentRecord.files_scanned} scanned file(s).`
                        : "No findings match the current filter."
                      : "Enter a repository on the left and click Run to inspect findings."}
                  </div>
                ) : (
                  filteredFindings.map((finding, index) => {
                    const isOpen = expandedFindings[index] ?? index === 0;
                    return (
                      <div key={`${finding.file}-${finding.line}-${index}`} className="finding-card">
                        <div className="finding-top">
                          <div className="finding-meta">
                            <span className={`badge ${finding.severity}`}>{finding.severity}</span>
                            <span className="badge low">{finding.category || finding.agent}</span>
                            {finding.merged_agents && finding.merged_agents.length > 1 && (
                              <span className="badge ok" title={`Merged from: ${finding.merged_agents.join(", ")}`}>
                                merged: {finding.merged_agents.join(" + ")}
                              </span>
                            )}
                            {finding.line_unverified && (
                              <span className="badge medium" title="Line number could not be matched to exact source keywords within ±5 lines">
                                line_unverified
                              </span>
                            )}
                            {finding.fix_needs_review && (
                              <span className="badge high" title="Fix verifier flagged this suggestion for manual review">
                                fix_needs_review
                              </span>
                            )}
                            <span className="mono" style={{ fontSize: "0.84rem" }}>
                              {finding.file}:{finding.line}
                            </span>
                          </div>
                          <button
                            className="secondary-btn"
                            onClick={() =>
                              setExpandedFindings((prev) => ({ ...prev, [index]: !isOpen }))
                            }
                          >
                            {isOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                            {isOpen ? "Hide Fix" : "Show Fix"}
                          </button>
                        </div>
                        <p style={{ margin: "8px 0 0", fontSize: "0.88rem" }}>{finding.message}</p>
                        {isOpen && (
                          <div className="fix-box mono">
                            <strong>Suggested Fix:</strong>
                            {"\n"}
                            {finding.suggestion}
                            {finding.code_fix && (
                              <>
                                {"\n\n"}
                                <strong>Code Snippet (before / after):</strong>
                                {"\n"}
                                {finding.code_fix}
                              </>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
            )}

            {activeTab === "summary" && (
              <div style={{ marginTop: 12 }}>
                <div style={{ display: "flex", gap: 8, marginBottom: 10, flexWrap: "wrap" }}>
                  <button
                    className="secondary-btn"
                    onClick={copySummary}
                    disabled={!currentRecord?.summary}
                  >
                    {copiedSummary ? <Check size={14} /> : <Copy size={14} />}
                    {copiedSummary ? "Copied Markdown" : "Copy Markdown"}
                  </button>
                  <button
                    className="secondary-btn"
                    onClick={exportJson}
                    disabled={!currentRecord}
                  >
                    <Download size={14} /> Export JSON
                  </button>
                </div>
                <pre className="summary-pre">
                  {currentRecord?.summary || "No review summary generated yet."}
                </pre>
              </div>
            )}

            {activeTab === "guardrails" && (
              <div className="guardrail-grid" style={{ marginTop: 12 }}>
                <div className="step-card completed">
                  <div className="step-header">Prompt Injection Delimiters</div>
                  <div className="step-sub">
                    All diffs, filenames, `.reviewbot.yml`, and `CONTRIBUTING.md` are isolated inside
                    `&lt;untrusted_*&gt;` blocks.
                  </div>
                </div>
                <div className="step-card completed">
                  <div className="step-header">Strict Post-LLM Schema Gate</div>
                  <div className="step-sub">
                    `ValidatedFinding` drops invalid severities or non-positive lines before
                    `post_review`.
                  </div>
                </div>
                <div className="step-card completed">
                  <div className="step-header">Token-Aware File Selection</div>
                  <div className="step-sub">
                    Used {currentRecord?.token_estimate ?? liveTokenEstimate} /{" "}
                    {currentRecord?.token_budget ?? config.tokenBudget} tokens. Skips binaries,
                    lockfiles, and deleted files automatically.
                  </div>
                </div>
                <div className="step-card completed">
                  <div className="step-header">Dry-Run & Comment Cap</div>
                  <div className="step-sub">
                    `dry_run=true` default; inline PR comments capped at 25 (`summary_only`:{" "}
                    {currentRecord?.summary_only_count ?? 0}).
                  </div>
                </div>
                <div className="step-card completed">
                  <div className="step-header">Function & File Coverage</div>
                  <div className="step-sub">
                    Files reviewed: {currentRecord?.coverage?.files_reviewed ?? currentRecord?.files_scanned ?? 0}
                    {" • "}Functions: {currentRecord?.coverage?.reviewed_functions ?? 0} /{" "}
                    {currentRecord?.coverage?.total_functions ?? 0}
                    {" • "}Batches: {currentRecord?.coverage?.batches_used ?? currentRecord?.batch_count ?? 1}
                    {" • "}Skipped: {currentRecord?.coverage?.files_skipped ?? currentRecord?.files_skipped ?? 0}
                    {" • "}Truncated: {currentRecord?.coverage?.files_truncated ?? currentRecord?.trimmed_files?.length ?? 0}
                    {currentRecord?.coverage?.uncovered_functions &&
                      currentRecord.coverage.uncovered_functions.length > 0 && (
                        <div style={{ marginTop: 4 }}>
                          Uncovered:{" "}
                          <span className="mono">
                            {currentRecord.coverage.uncovered_functions
                              .map((u) => `${u.file}:${u.name}`)
                              .join(", ")}
                          </span>
                        </div>
                      )}
                  </div>
                </div>
              </div>
            )}

            {activeTab === "errors" && (
              <div style={{ marginTop: 12 }}>
                {errors.length === 0 ? (
                  <div className="empty-state">No errors or warnings recorded.</div>
                ) : (
                  errors.map((err, idx) => (
                    <div key={`${err.code}-${idx}`} className="finding-card">
                      <div className="finding-top">
                        <div className="finding-meta">
                          <span
                            className={`badge ${err.severity === "error" ? "critical" : "medium"}`}
                          >
                            {err.code}
                          </span>
                          <span className="step-sub mono">stage: {err.stage}</span>
                        </div>
                        <button className="secondary-btn" onClick={() => setDrawerOpen(true)}>
                          View Fix Steps
                        </button>
                      </div>
                      <p style={{ margin: "8px 0 4px", fontSize: "0.88rem" }}>{err.summary}</p>
                      <div className="step-sub">{err.root_cause}</div>
                    </div>
                  ))
                )}
              </div>
            )}
          </div>
        </main>
      </div>

      <ErrorDrawer
        open={drawerOpen}
        errors={errors}
        onClose={() => setDrawerOpen(false)}
        onRetry={() => {
          setDrawerOpen(false);
          void handleRunReview();
        }}
      />
    </div>
  );
}
export default App;
