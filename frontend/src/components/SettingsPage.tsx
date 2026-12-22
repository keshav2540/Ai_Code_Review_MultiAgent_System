import { ArrowLeft, CheckCircle2, KeyRound, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { KeyPoolSection } from "./KeyPoolSection";
import {
  fetchUserPreferences,
  fetchUserSecrets,
  saveUserPreferences,
  saveUserSecret,
  testUserSecret,
  type UserPreferences,
  type UserSecretItem,
} from "../api";

interface SettingsPageProps {
  apiBase: string;
  userId: string;
  onBack: () => void;
}

export function SettingsPage({ apiBase, userId, onBack }: SettingsPageProps) {
  const [secrets, setSecrets] = useState<UserSecretItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  // Per-key UI editing state (never prefilled with real values!)
  const [editing, setEditing] = useState<Record<string, boolean>>({});
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [saving, setSaving] = useState<Record<string, boolean>>({});
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [testResults, setTestResults] = useState<
    Record<string, { loading: boolean; valid?: boolean; detail?: string }>
  >({});

  // Non-secret per-user GROQ_MODEL preference
  const [prefs, setPrefs] = useState<UserPreferences | null>(null);
  const [modelDraft, setModelDraft] = useState("");
  const [savingModel, setSavingModel] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);

  const loadSecrets = async () => {
    setLoading(true);
    setError(null);
    const [res, prefRes] = await Promise.all([
      fetchUserSecrets(apiBase),
      fetchUserPreferences(apiBase),
    ]);
    setLoading(false);
    if (res.error) {
      setError(res.error.summary);
      return;
    }
    setSecrets(res.secrets);
    if (prefRes.prefs) {
      setPrefs(prefRes.prefs);
      setModelDraft(prefRes.prefs.groq_model);
    }
  };

  const handleSaveModel = async (overrideValue?: string) => {
    const nextValue = (overrideValue ?? modelDraft).trim();
    setModelError(null);
    setSuccessMsg(null);
    setSavingModel(true);
    const res = await saveUserPreferences(apiBase, nextValue);
    setSavingModel(false);
    if (res.error || !res.prefs) {
      setModelError(res.error?.summary || "Failed to save model preference.");
      return;
    }
    setPrefs(res.prefs);
    setModelDraft(res.prefs.groq_model);
    setSuccessMsg(
      res.prefs.is_custom
        ? `Groq model updated to ${res.prefs.effective_groq_model} (active on your next review).`
        : `Reset to server default model (${res.prefs.effective_groq_model}).`
    );
  };

  useEffect(() => {
    void loadSecrets();
  }, [apiBase]);

  const validateClientSide = (item: UserSecretItem, raw: string): string | null => {
    const clean = raw.trim();
    if (!clean) return `${item.label} cannot be empty.`;
    if (item.key_name === "GROQ_API_KEY" && !clean.startsWith("gsk_")) {
      return "Groq API Key must start with gsk_.";
    }
    if (
      item.key_name === "GITHUB_TOKEN" &&
      !clean.startsWith("ghp_") &&
      !clean.startsWith("github_pat_")
    ) {
      return "GitHub Token must start with ghp_ or github_pat_.";
    }
    return null;
  };

  const handleSave = async (item: UserSecretItem) => {
    const value = drafts[item.key_name] ?? "";
    const localErr = validateClientSide(item, value);
    if (localErr) {
      setFieldErrors((prev) => ({ ...prev, [item.key_name]: localErr }));
      return;
    }

    setFieldErrors((prev) => {
      const next = { ...prev };
      delete next[item.key_name];
      return next;
    });
    setSuccessMsg(null);
    setSaving((prev) => ({ ...prev, [item.key_name]: true }));

    const res = await saveUserSecret(apiBase, item.key_name, value);
    setSaving((prev) => ({ ...prev, [item.key_name]: false }));

    if (res.error || !res.item) {
      setFieldErrors((prev) => ({
        ...prev,
        [item.key_name]: res.error?.summary || "Failed to save secret.",
      }));
      return;
    }

    // Clear typed value from state immediately and switch back to read-only masked Saved view
    setDrafts((prev) => ({ ...prev, [item.key_name]: "" }));
    setEditing((prev) => ({ ...prev, [item.key_name]: false }));
    setSecrets((prev) =>
      prev.map((s) =>
        s.key_name === item.key_name
          ? {
              ...s,
              is_saved: true,
              masked_preview: res.item!.masked_preview,
              updated_at: res.item!.updated_at,
              decryption_error: false,
            }
          : s
      )
    );
    setSuccessMsg(`${item.label} saved securely with AES-256-GCM encryption.`);
  };

  const handleTest = async (item: UserSecretItem) => {
    setTestResults((prev) => ({ ...prev, [item.key_name]: { loading: true } }));
    const res = await testUserSecret(apiBase, item.key_name);
    setTestResults((prev) => ({
      ...prev,
      [item.key_name]: {
        loading: false,
        valid: res.valid,
        detail: res.error?.summary || res.detail,
      },
    }));
  };

  const formatTimestamp = (iso: string | null) => {
    if (!iso) return "";
    try {
      return new Date(iso).toLocaleString();
    } catch {
      return iso;
    }
  };

  return (
    <div style={{ maxWidth: 820, margin: "0 auto", padding: "24px 16px" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 18,
          gap: 12,
          flexWrap: "wrap",
        }}
      >
        <div>
          <h2 style={{ margin: 0, display: "flex", alignItems: "center", gap: 8 }}>
            <KeyRound size={20} /> Account Settings
          </h2>
          <p className="step-sub" style={{ margin: "4px 0 0" }}>
            Signed in as <span className="mono">{userId}</span>. Keys are encrypted per user with
            AES-256-GCM and stored in MongoDB Atlas. Saved values are never returned in plaintext.
          </p>
        </div>
        <button type="button" className="secondary-btn" onClick={onBack}>
          <ArrowLeft size={14} /> Back to Studio
        </button>
      </div>

      {error && (
        <div className="alert-banner" style={{ marginBottom: 14 }}>
          <div className="step-sub" style={{ color: "var(--danger)" }}>
            {error}
          </div>
        </div>
      )}

      {successMsg && (
        <div
          className="alert-banner"
          style={{
            marginBottom: 14,
            borderColor: "var(--success)",
            background: "var(--surface-2)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--success)" }}>
            <CheckCircle2 size={16} />
            <span>{successMsg}</span>
          </div>
        </div>
      )}

      {loading ? (
        <div className="panel">
          <div className="empty-state">Loading saved settings...</div>
        </div>
      ) : (
        <div style={{ display: "grid", gap: 14 }}>
          <KeyPoolSection
            apiBase={apiBase}
            legacyGroq={secrets.find((s) => s.key_name === "GROQ_API_KEY" && s.is_saved) ?? null}
          />

          {secrets
            .filter((item) => item.key_name !== "GROQ_API_KEY")
            .map((item) => {
            const isEditing = !item.is_saved || !!editing[item.key_name];
            const draftValue = drafts[item.key_name] ?? "";
            const isSaving = !!saving[item.key_name];
            const testState = testResults[item.key_name];

            return (
              <div key={item.key_name} className="panel">
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "flex-start",
                    gap: 12,
                    flexWrap: "wrap",
                  }}
                >
                  <div>
                    <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                      <strong>{item.label}</strong>
                      <span className="mono step-sub">{item.key_name}</span>
                      {item.required && <span className="badge low">required</span>}
                    </div>
                    <div className="step-sub" style={{ marginTop: 4 }}>
                      {item.description}
                    </div>
                  </div>

                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    {item.is_saved ? (
                      <span className="badge ok">
                        {item.decryption_error ? "Re-save needed" : "Saved"}
                      </span>
                    ) : (
                      <span className="badge medium">Not set</span>
                    )}
                  </div>
                </div>

                {item.is_saved && item.updated_at && (
                  <div className="step-sub" style={{ marginTop: 6 }}>
                    Last updated: {formatTimestamp(item.updated_at)}
                  </div>
                )}

                {!isEditing && item.is_saved ? (
                  <div
                    style={{
                      marginTop: 12,
                      display: "flex",
                      gap: 8,
                      alignItems: "center",
                      flexWrap: "wrap",
                    }}
                  >
                    <input
                      className="input mono"
                      style={{ flex: 1, minWidth: 200 }}
                      value={item.masked_preview}
                      readOnly
                      aria-label={`${item.label} masked value`}
                    />
                    <button
                      type="button"
                      className="secondary-btn"
                      onClick={() => {
                        setDrafts((prev) => ({ ...prev, [item.key_name]: "" }));
                        setEditing((prev) => ({ ...prev, [item.key_name]: true }));
                        setFieldErrors((prev) => {
                          const next = { ...prev };
                          delete next[item.key_name];
                          return next;
                        });
                      }}
                    >
                      Change
                    </button>
                    <button
                      type="button"
                      className="secondary-btn"
                      disabled={!!testState?.loading}
                      onClick={() => void handleTest(item)}
                    >
                      {testState?.loading ? "Testing..." : "Test connection"}
                    </button>
                  </div>
                ) : (
                  <div style={{ marginTop: 12, display: "grid", gap: 8 }}>
                    <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                      <input
                        type="password"
                        className="input mono"
                        style={{ flex: 1, minWidth: 220 }}
                        value={draftValue}
                        onChange={(e) => {
                          setDrafts((prev) => ({ ...prev, [item.key_name]: e.target.value }));
                          if (fieldErrors[item.key_name]) {
                            setFieldErrors((prev) => {
                              const next = { ...prev };
                              delete next[item.key_name];
                              return next;
                            });
                          }
                        }}
                        placeholder={item.format_hint || `Enter ${item.label}`}
                        autoComplete="off"
                      />
                      <button
                        type="button"
                        className="primary-btn"
                        style={{ width: "auto" }}
                        disabled={isSaving || !draftValue.trim()}
                        onClick={() => void handleSave(item)}
                      >
                        {isSaving ? "Saving..." : "Save"}
                      </button>
                      {item.is_saved && (
                        <button
                          type="button"
                          className="secondary-btn"
                          onClick={() => {
                            setDrafts((prev) => ({ ...prev, [item.key_name]: "" }));
                            setEditing((prev) => ({ ...prev, [item.key_name]: false }));
                            setFieldErrors((prev) => {
                              const next = { ...prev };
                              delete next[item.key_name];
                              return next;
                            });
                          }}
                        >
                          Cancel
                        </button>
                      )}
                    </div>
                    {item.format_hint && <div className="step-sub">{item.format_hint}</div>}
                  </div>
                )}

                {fieldErrors[item.key_name] && (
                  <div className="field-error" style={{ marginTop: 6 }}>
                    {fieldErrors[item.key_name]}
                  </div>
                )}

                {testState && !testState.loading && testState.detail && (
                  <div
                    className="step-sub"
                    style={{
                      marginTop: 8,
                      color: testState.valid ? "var(--success)" : "var(--danger)",
                    }}
                  >
                    {testState.valid ? "✓ " : "✕ "}
                    {testState.detail}
                  </div>
                )}
              </div>
            );
          })}

          {prefs && (
            <div className="panel">
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "flex-start",
                  gap: 12,
                  flexWrap: "wrap",
                }}
              >
                <div>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <strong>Groq Model Preference</strong>
                    <span className="mono step-sub">GROQ_MODEL</span>
                    <span className="badge low">optional</span>
                  </div>
                  <div className="step-sub" style={{ marginTop: 4 }}>
                    Non-secret model override applied immediately on your next review (no restart).
                    Active model: <span className="mono">{prefs.effective_groq_model}</span>
                  </div>
                </div>
                <span className={`badge ${prefs.is_custom ? "ok" : "low"}`}>
                  {prefs.is_custom ? "Custom" : "Server default"}
                </span>
              </div>

              <div style={{ marginTop: 12, display: "flex", gap: 8, flexWrap: "wrap" }}>
                <input
                  type="text"
                  className="input mono"
                  style={{ flex: 1, minWidth: 220 }}
                  value={modelDraft}
                  onChange={(e) => {
                    setModelDraft(e.target.value);
                    if (modelError) setModelError(null);
                  }}
                  placeholder={`Default: ${prefs.default_groq_model}`}
                  autoComplete="off"
                />
                <button
                  type="button"
                  className="primary-btn"
                  style={{ width: "auto" }}
                  disabled={savingModel}
                  onClick={() => void handleSaveModel()}
                >
                  {savingModel ? "Saving..." : "Save Model"}
                </button>
                {prefs.is_custom && (
                  <button
                    type="button"
                    className="secondary-btn"
                    disabled={savingModel}
                    onClick={() => void handleSaveModel("")}
                  >
                    Use Default
                  </button>
                )}
              </div>

              {modelError && (
                <div className="field-error" style={{ marginTop: 6 }}>
                  {modelError}
                </div>
              )}
            </div>
          )}

          <div className="panel" style={{ background: "var(--surface-2)" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
              <ShieldCheck size={16} color="var(--success)" />
              <strong>Data Protection Guarantees</strong>
            </div>
            <div className="step-sub">
              • Saved values persist across logout, login, page reloads, and server restarts.
              <br />
              • Empty submissions are blocked so saved keys cannot be accidentally wiped.
              <br />
              • No Delete button is shown here to prevent accidental key loss.
              <br />
              • Server-level config (MongoDB URI, JWT secret, master encryption key) stays strictly
              on the server.
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
