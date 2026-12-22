import { KeyRound, Plus, RefreshCw, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import {
  addPoolKey,
  deletePoolKey,
  fetchPoolKeys,
  fetchPoolKeyStats,
  type PoolKeyItem,
  type PoolKeyStatsItem,
  testPoolKey,
  updatePoolKey,
  type UserSecretItem,
} from "../api";

interface KeyPoolSectionProps {
  apiBase: string;
  legacyGroq?: UserSecretItem | null;
}

export function KeyPoolSection({ apiBase, legacyGroq }: KeyPoolSectionProps) {
  const [keys, setKeys] = useState<PoolKeyItem[]>([]);
  const [stats, setStats] = useState<Record<string, PoolKeyStatsItem>>({});
  const [loading, setLoading] = useState(true);
  const [label, setLabel] = useState("");
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [adding, setAdding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [testingId, setTestingId] = useState<string | null>(null);
  const [testMessages, setTestMessages] = useState<Record<string, { valid: boolean; detail: string }>>({});

  const loadPool = async () => {
    setLoading(true);
    setError(null);
    const [kRes, sRes] = await Promise.all([
      fetchPoolKeys(apiBase),
      fetchPoolKeyStats(apiBase),
    ]);
    setLoading(false);
    if (kRes.error) {
      setError(kRes.error.summary);
      return;
    }
    setKeys(kRes.keys);
    if (!sRes.error) {
      const map: Record<string, PoolKeyStatsItem> = {};
      for (const s of sRes.keys) map[s.id] = s;
      setStats(map);
    }
  };

  useEffect(() => {
    void loadPool();
  }, [apiBase]);

  const handleAdd = async () => {
    const cleanLabel = label.trim();
    const cleanKey = apiKeyInput.trim();
    setError(null);
    setNotice(null);
    if (!cleanLabel) {
      setError("Please enter a label for this key (e.g. Org 1).");
      return;
    }
    if (!cleanKey.startsWith("gsk_")) {
      setError("Groq API key must start with gsk_.");
      return;
    }
    setAdding(true);
    const res = await addPoolKey(apiBase, cleanLabel, cleanKey);
    setAdding(false);
    // Clear plaintext immediately from component state regardless of outcome
    setApiKeyInput("");
    if (res.error || !res.item) {
      setError(res.error?.summary || "Failed to add Groq API key.");
      return;
    }
    setLabel("");
    setNotice(`Added "${res.item.label}" (${res.item.masked_preview}) encrypted with AES-256-GCM.`);
    await loadPool();
  };

  const handleToggle = async (item: PoolKeyItem) => {
    setError(null);
    const res = await updatePoolKey(apiBase, item.id, { enabled: !item.enabled });
    if (res.error || !res.item) {
      setError(res.error?.summary || "Failed to update key.");
      return;
    }
    setKeys((prev) => prev.map((k) => (k.id === item.id ? { ...k, enabled: res.item!.enabled } : k)));
  };

  const handleDelete = async (item: PoolKeyItem) => {
    setError(null);
    setNotice(null);
    const res = await deletePoolKey(apiBase, item.id);
    if (res.error) {
      setError(res.error.summary);
      return;
    }
    setKeys((prev) => prev.filter((k) => k.id !== item.id));
    setNotice(`Removed "${item.label}".`);
  };

  const handleTest = async (item: PoolKeyItem) => {
    setTestingId(item.id);
    setError(null);
    const res = await testPoolKey(apiBase, item.id);
    setTestingId(null);
    if (res.error) {
      setTestMessages((prev) => ({
        ...prev,
        [item.id]: { valid: false, detail: res.error!.summary },
      }));
      return;
    }
    setTestMessages((prev) => ({
      ...prev,
      [item.id]: { valid: res.valid, detail: res.detail },
    }));
    setKeys((prev) =>
      prev.map((k) => (k.id === item.id ? { ...k, status: res.status } : k))
    );
  };

  const statusBadgeClass = (status: PoolKeyItem["status"]) => {
    if (status === "invalid") return "badge critical";
    if (status === "cooling_down") return "badge medium";
    return "badge ok";
  };

  const statusLabel = (status: PoolKeyItem["status"]) => {
    if (status === "cooling_down") return "cooling down";
    return status;
  };

  return (
    <div className="panel">
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-start",
          gap: 10,
          flexWrap: "wrap",
          marginBottom: 10,
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <KeyRound size={16} />
            <strong>Groq Key Pool (Multi-Org Parallel Rotation)</strong>
          </div>
          <div className="step-sub" style={{ marginTop: 4 }}>
            Add multiple Groq keys from separate orgs for parallel agents and automatic model-first
            → key fallback. Keys are encrypted at rest with AES-256-GCM and shown masked only.
            Cooldowns/limiters are in-memory per worker (<code>--workers 1</code>).
          </div>
        </div>
        <button type="button" className="secondary-btn" onClick={() => void loadPool()}>
          <RefreshCw size={13} /> Refresh
        </button>
      </div>

      {/* Add Key Form */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
        <input
          type="text"
          className="input"
          style={{ width: 170 }}
          value={label}
          onChange={(e) => setLabel(e.target.value)}
          placeholder="Label (e.g. Org 1)"
          autoComplete="off"
        />
        <input
          type="password"
          className="input mono"
          style={{ flex: 1, minWidth: 220 }}
          value={apiKeyInput}
          onChange={(e) => setApiKeyInput(e.target.value)}
          placeholder="gsk_..."
          autoComplete="off"
        />
        <button
          type="button"
          className="primary-btn"
          style={{ width: "auto" }}
          disabled={adding || !label.trim() || !apiKeyInput.trim()}
          onClick={() => void handleAdd()}
        >
          <Plus size={14} /> {adding ? "Adding..." : "Add Key"}
        </button>
      </div>

      {error && (
        <div className="field-error" style={{ marginBottom: 10 }}>
          {error}
        </div>
      )}
      {notice && (
        <div className="step-sub" style={{ color: "var(--success)", marginBottom: 10 }}>
          {notice}
        </div>
      )}

      {loading ? (
        <div className="step-sub">Loading key pool...</div>
      ) : keys.length === 0 ? (
        <div className="step-sub">
          {legacyGroq ? (
            <>
              Using previously saved Groq key{" "}
              <span className="mono">{legacyGroq.masked_preview}</span>. Add keys above to manage
              1 or more keys (2+ separate org keys enable parallel agent rotation).
            </>
          ) : (
            <>
              No Groq API keys added yet. Add 1 key to run reviews, or 2+ keys from separate orgs
              to enable parallel agent fan-out across independent TPM budgets.
            </>
          )}
        </div>
      ) : (
        <div style={{ display: "grid", gap: 8 }}>
          {keys.map((item) => {
            const st = stats[item.id];
            const modelEntries = st ? Object.entries(st.models) : [];
            const testMsg = testMessages[item.id];

            return (
              <div
                key={item.id}
                style={{
                  padding: 10,
                  borderRadius: 8,
                  border: "1px solid var(--border)",
                  background: "var(--surface-2)",
                  display: "grid",
                  gap: 6,
                }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 8,
                    flexWrap: "wrap",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <label style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={item.enabled}
                        onChange={() => void handleToggle(item)}
                        aria-label={`Enable ${item.label}`}
                      />
                      <strong>{item.label}</strong>
                    </label>
                    <span className="mono step-sub">{item.masked_preview}</span>
                    <span className={statusBadgeClass(item.status)}>{statusLabel(item.status)}</span>
                    {!item.enabled && <span className="badge low">disabled</span>}
                  </div>

                  <div style={{ display: "flex", gap: 6 }}>
                    <button
                      type="button"
                      className="secondary-btn"
                      disabled={testingId === item.id}
                      onClick={() => void handleTest(item)}
                    >
                      {testingId === item.id ? "Testing..." : "Test"}
                    </button>
                    <button
                      type="button"
                      className="secondary-btn"
                      onClick={() => void handleDelete(item)}
                      aria-label={`Delete ${item.label}`}
                      title={`Delete ${item.label}`}
                    >
                      <Trash2 size={13} /> Delete
                    </button>
                  </div>
                </div>

                {modelEntries.length > 0 && (
                  <div className="step-sub mono" style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                    {modelEntries.map(([modelName, mStat]) => (
                      <span key={modelName}>
                        {modelName}: {mStat.calls ?? 0} calls · {mStat.tokens_actual ?? 0} tok
                        {(mStat.errors_429 ?? 0) > 0 ? ` · 429:${mStat.errors_429}` : ""}
                        {(mStat.cooldown_remaining_seconds ?? 0) > 0
                          ? ` · cooldown ${mStat.cooldown_remaining_seconds}s`
                          : ""}
                      </span>
                    ))}
                  </div>
                )}

                {testMsg && (
                  <div
                    className="step-sub"
                    style={{ color: testMsg.valid ? "var(--success)" : "var(--danger)" }}
                  >
                    {testMsg.valid ? "✓ " : "✕ "}
                    {testMsg.detail}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
