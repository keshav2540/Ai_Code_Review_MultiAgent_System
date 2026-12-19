import {
  ChevronDown,
  ChevronUp,
  EyeOff,
  FileText,
  Play,
  Sliders,
  Terminal,
} from "lucide-react";
import { useMemo, useState } from "react";
import type { PrSuggestion } from "../api";
import {
  ALL_AGENTS,
  type AgentName,
  type FilePreviewResponse,
  type ReviewConfig,
} from "../types";

export interface ValidationErrors {
  repo?: string;
  prNumber?: string;
  selectedFiles?: string;
}

const COMMON_IGNORE_PATTERNS = [
  "node_modules/**",
  ".venv/**",
  "dist/**",
  "build/**",
  "__pycache__/**",
  "*.lock",
  "*.min.*",
  "*.test.*",
];

interface ConfigPanelProps {
  config: ReviewConfig;
  apiBase: string;
  apiKey: string;
  running: boolean;
  loadingFiles: boolean;
  loadingPaths: boolean;
  loadingPrs: boolean;
  prSuggestions: PrSuggestion[];
  prHint: string | null;
  branchSuggestions: string[];
  defaultBranch: string | null;
  branchWarning: string | null;
  pathSuggestions: string[];
  filePreview: FilePreviewResponse | null;
  validationErrors: ValidationErrors;
  onConfigChange: (next: ReviewConfig) => void;
  onApiBaseChange: (value: string) => void;
  onApiKeyChange: (value: string) => void;
  onToggleAgent: (agent: AgentName) => void;
  onSuggestPrs: () => void;
  onSuggestPaths: () => void;
  onLoadFiles: () => void;
  onToggleFile: (path: string) => void;
  onSelectAllFiles: () => void;
  onToggleIgnoreEntry: (entry: string) => void;
  onAutoFitFiles: () => void;
  onClearFiles: () => void;
  onRunReview: () => void;
}

export function ConfigPanel({
  config,
  apiBase,
  apiKey,
  running,
  loadingFiles,
  loadingPaths,
  loadingPrs,
  prSuggestions,
  prHint,
  branchSuggestions,
  defaultBranch,
  branchWarning,
  pathSuggestions,
  filePreview,
  validationErrors,
  onConfigChange,
  onApiBaseChange,
  onApiKeyChange,
  onToggleAgent,
  onSuggestPrs,
  onSuggestPaths,
  onLoadFiles,
  onToggleFile,
  onSelectAllFiles,
  onToggleIgnoreEntry,
  onAutoFitFiles,
  onClearFiles,
  onRunReview,
}: ConfigPanelProps) {
  const [selectDropdownOpen, setSelectDropdownOpen] = useState(false);
  const [ignoreDropdownOpen, setIgnoreDropdownOpen] = useState(false);
  const [fileSearch, setFileSearch] = useState("");
  const [ignoreFileSearch, setIgnoreFileSearch] = useState("");

  const ignoreEntries = useMemo(
    () =>
      config.ignoreGlobs
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
    [config.ignoreGlobs]
  );
  const ignoreSet = useMemo(() => new Set(ignoreEntries), [ignoreEntries]);
  const selectedSet = useMemo(
    () => new Set(config.selectedFiles ?? []),
    [config.selectedFiles]
  );

  const effectiveBudget =
    filePreview?.effective_file_budget ??
    Math.max(200, config.tokenBudget - Math.floor(config.tokenBudget / 5));

  const selectedTokens = (filePreview?.files ?? [])
    .filter((f) => selectedSet.has(f.path))
    .reduce((sum, f) => sum + f.estimated_tokens, 0);

  const estimatedBatches =
    selectedTokens > 0 && effectiveBudget > 0
      ? Math.max(1, Math.ceil(selectedTokens / effectiveBudget))
      : 0;

  const budgetPct =
    effectiveBudget > 0 ? Math.min(100, Math.round((selectedTokens / effectiveBudget) * 100)) : 0;

  const filteredPreviewFiles = useMemo(() => {
    const q = fileSearch.trim().toLowerCase();
    return (filePreview?.files ?? []).filter((f) =>
      q ? f.path.toLowerCase().includes(q) : true
    );
  }, [filePreview, fileSearch]);

  const filteredIgnoreFiles = useMemo(() => {
    const q = ignoreFileSearch.trim().toLowerCase();
    return (filePreview?.files ?? []).filter((f) =>
      q ? f.path.toLowerCase().includes(q) : true
    );
  }, [filePreview, ignoreFileSearch]);

  return (
    <aside className="panel config-panel">
      <div className="config-group">
        <h2 className="section-title">
          <Sliders size={14} /> Target & Scope
        </h2>

        <div className="field">
          <label htmlFor="repo-input">Repository (owner/repo)</label>
          <input
            id="repo-input"
            className="input mono"
            value={config.repo}
            onChange={(e) => onConfigChange({ ...config, repo: e.target.value })}
            placeholder="owner/repo"
          />
          {validationErrors.repo && <div className="field-error">{validationErrors.repo}</div>}
        </div>

        {config.mode === "pr_review" ? (
          <>
            <div className="field">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 6,
                }}
              >
                <label htmlFor="pr-input">Pull Request Number</label>
                <button
                  type="button"
                  className="secondary-btn"
                  style={{ padding: "2px 8px", fontSize: "0.71rem" }}
                  onClick={onSuggestPrs}
                  disabled={loadingPrs || running}
                >
                  {loadingPrs ? "Loading..." : "Suggest"}
                </button>
              </div>
              <input
                id="pr-input"
                type="number"
                min={1}
                list="pr-suggestions"
                className="input"
                value={config.prNumber}
                onChange={(e) => onConfigChange({ ...config, prNumber: e.target.value })}
                placeholder="PR number"
              />
              <datalist id="pr-suggestions">
                {prSuggestions.map((pr) => (
                  <option
                    key={pr.number}
                    value={String(pr.number)}
                    label={`#${pr.number} (${pr.state}) ${pr.title}`}
                  />
                ))}
              </datalist>
              {validationErrors.prNumber && (
                <div className="field-error">{validationErrors.prNumber}</div>
              )}
              {prHint && <div className="field-error">{prHint}</div>}
            </div>

            {prSuggestions.length > 0 && (
              <div className="field">
                <label>Available Pull Requests</label>
                <div className="agent-pills-row" style={{ marginTop: 0 }}>
                  {prSuggestions.slice(0, 10).map((pr) => (
                    <button
                      key={pr.number}
                      type="button"
                      className={`agent-pill mono ${
                        config.prNumber === String(pr.number) ? "completed" : ""
                      }`}
                      style={{ cursor: "pointer", textAlign: "left" }}
                      title={pr.title ? `#${pr.number} (${pr.state}) — ${pr.title}` : `#${pr.number} (${pr.state})`}
                      onClick={() =>
                        onConfigChange({ ...config, prNumber: String(pr.number) })
                      }
                    >
                      #{pr.number}
                      {pr.title
                        ? ` · ${pr.title.length > 22 ? `${pr.title.slice(0, 22)}…` : pr.title}`
                        : ""}
                      {pr.state !== "open" ? ` (${pr.state})` : ""}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <label className={`toggle-card ${!config.dryRun ? "warn" : ""}`}>
              <div>
                <strong>Dry Run (Safe Mode)</strong>
                <small>
                  {config.dryRun
                    ? "Preview only — does NOT post to GitHub PR"
                    : "LIVE POST ENABLED — writes comments to GitHub!"}
                </small>
              </div>
              <input
                type="checkbox"
                checked={config.dryRun}
                onChange={(e) => onConfigChange({ ...config, dryRun: e.target.checked })}
              />
            </label>
          </>
        ) : (
          <>
            <div className="field">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 6,
                }}
              >
                <label htmlFor="branch-input">Branch (optional)</label>
                <button
                  type="button"
                  className="secondary-btn"
                  style={{ padding: "2px 8px", fontSize: "0.71rem" }}
                  onClick={onSuggestPaths}
                  disabled={loadingPaths || running}
                >
                  {loadingPaths ? "Loading..." : "Suggest"}
                </button>
              </div>
              <input
                id="branch-input"
                list="branch-suggestions"
                className="input mono"
                value={config.branch}
                onChange={(e) => onConfigChange({ ...config, branch: e.target.value })}
                placeholder="branch (optional)"
              />
              <datalist id="branch-suggestions">
                {branchSuggestions.map((br) => (
                  <option key={br} value={br} />
                ))}
              </datalist>
            </div>

            {branchWarning && <div className="field-error">{branchWarning}</div>}

            {branchSuggestions.length > 0 && (
              <div className="field">
                <label>Available Branches</label>
                <div className="agent-pills-row" style={{ marginTop: 0 }}>
                  {branchSuggestions.slice(0, 12).map((br) => (
                    <button
                      key={br}
                      type="button"
                      className={`agent-pill mono ${
                        config.branch === br ? "completed" : ""
                      }`}
                      style={{ cursor: "pointer" }}
                      onClick={() => onConfigChange({ ...config, branch: br })}
                    >
                      {br}
                      {defaultBranch === br ? " (default)" : ""}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="field">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 6,
                }}
              >
                <label htmlFor="path-input">Target Path (optional)</label>
                <button
                  type="button"
                  className="secondary-btn"
                  style={{ padding: "2px 8px", fontSize: "0.71rem" }}
                  onClick={onSuggestPaths}
                  disabled={loadingPaths || running}
                >
                  {loadingPaths ? "Loading..." : "Suggest Paths"}
                </button>
              </div>
              <input
                id="path-input"
                list="target-path-suggestions"
                className="input mono"
                value={config.targetPath}
                onChange={(e) => onConfigChange({ ...config, targetPath: e.target.value })}
                placeholder="path (optional)"
              />
              <datalist id="target-path-suggestions">
                {pathSuggestions.map((dir) => (
                  <option key={dir} value={dir} />
                ))}
              </datalist>
              {pathSuggestions.length > 0 && (
                <div className="agent-pills-row" style={{ marginTop: 4 }}>
                  <button
                    type="button"
                    className={`agent-pill ${config.targetPath === "" ? "completed" : ""}`}
                    style={{ cursor: "pointer" }}
                    onClick={() => onConfigChange({ ...config, targetPath: "" })}
                  >
                    / (root)
                  </button>
                  {pathSuggestions.slice(0, 12).map((dir) => (
                    <button
                      key={dir}
                      type="button"
                      className={`agent-pill mono ${
                        config.targetPath === dir ? "completed" : ""
                      }`}
                      style={{ cursor: "pointer" }}
                      onClick={() => onConfigChange({ ...config, targetPath: dir })}
                    >
                      {dir}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </>
        )}
      </div>

      {/* Token-Aware Select Files Dropdown */}
      <div className="config-group">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
          }}
        >
          <h2 className="section-title">
            <FileText size={13} /> Select Files
          </h2>
          <button
            className="secondary-btn"
            style={{ padding: "4px 9px", fontSize: "0.74rem" }}
            onClick={() => {
              onLoadFiles();
              setSelectDropdownOpen(true);
            }}
            disabled={loadingFiles || running}
            type="button"
          >
            {loadingFiles ? "Loading..." : filePreview ? "Reload Files" : "Load Files"}
          </button>
        </div>

        <button
          type="button"
          className="dropdown-trigger"
          onClick={() => setSelectDropdownOpen((prev) => !prev)}
          aria-expanded={selectDropdownOpen}
        >
          <span>
            {filePreview
              ? `${selectedSet.size}/${filePreview.reviewable_files} selected • ~${selectedTokens.toLocaleString()} tok${
                  estimatedBatches > 1 ? ` • ${estimatedBatches} batches` : ""
                }`
              : "Choose files to review (no limit)"}
          </span>
          {selectDropdownOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>

        {filePreview && (
          <>
            <div className="meter-track">
              <div
                className={`meter-fill ${estimatedBatches > 1 ? "warn" : ""}`}
                style={{ width: `${budgetPct}%` }}
              />
            </div>
            {estimatedBatches > 1 && (
              <div className="step-sub">
                Auto-splits into <strong>{estimatedBatches} batches</strong> — every selected file will be reviewed.
              </div>
            )}
          </>
        )}

        {selectDropdownOpen && (
          <div className="dropdown-panel">
            {!filePreview ? (
              <div className="step-sub">
                Click <strong>Load Files</strong> above to fetch file list with token estimates.
              </div>
            ) : (
              <>
                <input
                  className="input"
                  style={{ padding: "6px 8px", fontSize: "0.78rem" }}
                  placeholder="Search files..."
                  value={fileSearch}
                  onChange={(e) => setFileSearch(e.target.value)}
                />
                <div style={{ display: "flex", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
                  <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                    <button
                      className="secondary-btn"
                      style={{ padding: "4px 8px", fontSize: "0.72rem" }}
                      onClick={onSelectAllFiles}
                      type="button"
                    >
                      Select All
                    </button>
                    <button
                      className="secondary-btn"
                      style={{ padding: "4px 8px", fontSize: "0.72rem" }}
                      onClick={onAutoFitFiles}
                      type="button"
                    >
                      1-Batch Fit
                    </button>
                    <button
                      className="secondary-btn"
                      style={{ padding: "4px 8px", fontSize: "0.72rem" }}
                      onClick={onClearFiles}
                      type="button"
                    >
                      Clear
                    </button>
                  </div>
                  <span className="step-sub">
                    {effectiveBudget.toLocaleString()} tok/batch
                  </span>
                </div>

                <div className="file-list">
                  {filteredPreviewFiles.length === 0 ? (
                    <div className="step-sub" style={{ padding: 6 }}>
                      No matching files found.
                    </div>
                  ) : (
                    filteredPreviewFiles.map((item) => {
                      const isIgnored = ignoreSet.has(item.path);
                      const isSelected = !isIgnored && selectedSet.has(item.path);

                      return (
                        <label
                          key={item.path}
                          className={`file-row ${isSelected ? "selected" : ""} ${
                            item.skipped || isIgnored ? "disabled" : ""
                          }`}
                          title={item.path}
                        >
                          <input
                            type="checkbox"
                            checked={isSelected}
                            disabled={item.skipped || isIgnored}
                            onChange={() => onToggleFile(item.path)}
                          />
                          <span className="file-path mono">{item.path}</span>
                          {item.skipped ? (
                            <span className="tok-chip">{item.skip_reason}</span>
                          ) : isIgnored ? (
                            <span className="tok-chip over">ignored</span>
                          ) : (
                            <span className="tok-chip">~{item.estimated_tokens} tok</span>
                          )}
                        </label>
                      );
                    })
                  )}
                </div>
              </>
            )}
          </div>
        )}
        {validationErrors.selectedFiles && (
          <div className="field-error">{validationErrors.selectedFiles}</div>
        )}
      </div>

      {/* Ignore Files & Globs Dropdown */}
      <div className="config-group">
        <h2 className="section-title">
          <EyeOff size={13} /> Ignore Files & Globs
        </h2>

        <input
          id="ignore-input"
          className="input mono"
          value={config.ignoreGlobs}
          onChange={(e) => onConfigChange({ ...config, ignoreGlobs: e.target.value })}
          placeholder="e.g. *.lock, *.min.*"
        />

        <button
          type="button"
          className="dropdown-trigger"
          onClick={() => setIgnoreDropdownOpen((prev) => !prev)}
          aria-expanded={ignoreDropdownOpen}
        >
          <span>
            {ignoreEntries.length > 0
              ? `${ignoreEntries.length} ignore rule(s) active`
              : "Pick patterns or files to ignore"}
          </span>
          {ignoreDropdownOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </button>

        {ignoreDropdownOpen && (
          <div className="dropdown-panel">
            <div className="step-sub" style={{ fontWeight: 600 }}>
              Common Ignore Patterns
            </div>
            <div className="pattern-grid">
              {COMMON_IGNORE_PATTERNS.map((pattern) => (
                <label key={pattern} className="pattern-option mono">
                  <input
                    type="checkbox"
                    checked={ignoreSet.has(pattern)}
                    onChange={() => onToggleIgnoreEntry(pattern)}
                  />
                  <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                    {pattern}
                  </span>
                </label>
              ))}
            </div>

            {filePreview && filePreview.files.length > 0 && (
              <>
                <div className="step-sub" style={{ fontWeight: 600, marginTop: 4 }}>
                  Ignore Specific Loaded Files
                </div>
                <input
                  className="input"
                  style={{ padding: "6px 8px", fontSize: "0.78rem" }}
                  placeholder="Search files to ignore..."
                  value={ignoreFileSearch}
                  onChange={(e) => setIgnoreFileSearch(e.target.value)}
                />
                <div className="file-list" style={{ maxHeight: 160 }}>
                  {filteredIgnoreFiles.map((item) => {
                    const isIgnored = ignoreSet.has(item.path);
                    return (
                      <label
                        key={`ignore-${item.path}`}
                        className={`file-row ${isIgnored ? "selected" : ""}`}
                        title={item.path}
                      >
                        <input
                          type="checkbox"
                          checked={isIgnored}
                          onChange={() => onToggleIgnoreEntry(item.path)}
                        />
                        <span className="file-path mono">{item.path}</span>
                        <span className="tok-chip">
                          {item.skipped ? item.skip_reason : `~${item.estimated_tokens} tok`}
                        </span>
                      </label>
                    );
                  })}
                </div>
              </>
            )}
          </div>
        )}
      </div>

      <div className="config-group">
        <h2 className="section-title">Token & Context Guardrails</h2>

        <div className="field">
          <label htmlFor="budget-slider">
            Token Budget Cap: <strong>{config.tokenBudget.toLocaleString()} tokens</strong>
          </label>
          <input
            id="budget-slider"
            type="range"
            min={1000}
            max={24000}
            step={500}
            value={config.tokenBudget}
            onChange={(e) => onConfigChange({ ...config, tokenBudget: Number(e.target.value) })}
          />
        </div>

        <label className="toggle-card">
          <div>
            <strong>Include .reviewbot.yml</strong>
            <small>Capped & wrapped as untrusted context</small>
          </div>
          <input
            type="checkbox"
            checked={config.includeReviewbotYml}
            onChange={(e) =>
              onConfigChange({
                ...config,
                includeReviewbotYml: e.target.checked,
              })
            }
          />
        </label>

        <label className="toggle-card">
          <div>
            <strong>Include CONTRIBUTING.md</strong>
            <small>Shares combined 2,000-char context cap</small>
          </div>
          <input
            type="checkbox"
            checked={config.includeContributingMd}
            onChange={(e) =>
              onConfigChange({
                ...config,
                includeContributingMd: e.target.checked,
              })
            }
          />
        </label>
      </div>

      <div className="config-group">
        <h2 className="section-title">
          Specialist Agents ({config.enabledAgents.length}/5 active)
        </h2>
        <div className="agent-list">
          {ALL_AGENTS.map((agent) => {
            const enabled = config.enabledAgents.includes(agent.id);
            return (
              <div
                key={agent.id}
                className={`agent-chip ${enabled ? "enabled" : ""}`}
                onClick={() => onToggleAgent(agent.id)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onToggleAgent(agent.id);
                  }
                }}
              >
                <div>
                  <strong>{agent.label}</strong>
                  <div className="step-sub">{agent.description}</div>
                </div>
                <input type="checkbox" checked={enabled} readOnly tabIndex={-1} />
              </div>
            );
          })}
        </div>
      </div>

      <details className="config-group">
        <summary className="section-title" style={{ cursor: "pointer" }}>
          <Terminal size={13} /> Backend Connection & API Key
        </summary>
        <div style={{ display: "flex", flexDirection: "column", gap: 10, marginTop: 10 }}>
          <div className="field">
            <label htmlFor="api-base">FastAPI Base URL</label>
            <input
              id="api-base"
              className="input mono"
              value={apiBase}
              onChange={(e) => onApiBaseChange(e.target.value)}
            />
          </div>
          <div className="field">
            <label htmlFor="api-key">Optional X-API-Key (REVIEW_API_KEY)</label>
            <input
              id="api-key"
              type="password"
              className="input mono"
              value={apiKey}
              onChange={(e) => onApiKeyChange(e.target.value)}
              placeholder="Leave blank if unset in backend/.env"
            />
          </div>
        </div>
      </details>

      <button className="primary-btn" onClick={onRunReview} disabled={running}>
        <Play size={16} />
        {running
          ? "Running Multi-Agent Pipeline..."
          : config.mode === "pr_review"
          ? config.dryRun
            ? "Run PR Review (Dry Run)"
            : "Run & Post to GitHub PR"
          : "Run Full Code Review"}
      </button>
    </aside>
  );
}
