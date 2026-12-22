import { Lock, Moon, Sparkles, Sun, UserPlus } from "lucide-react";
import { type FormEvent, useState } from "react";
import { type AuthUser, loginDemoUser, loginUser, registerUser } from "../api";

interface AuthPageProps {
  apiBase: string;
  theme: "dark" | "light";
  backendOffline: boolean;
  onToggleTheme: () => void;
  onAuthenticated: (user: AuthUser) => void;
}

export function AuthPage({
  apiBase,
  theme,
  backendOffline,
  onToggleTheme,
  onAuthenticated,
}: AuthPageProps) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [userId, setUserId] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    const cleanId = userId.trim();

    if (!cleanId) {
      setError("User ID is required.");
      return;
    }
    if (mode === "register") {
      if (cleanId.length < 3 || !/^[A-Za-z0-9_.-]+$/.test(cleanId)) {
        setError("User ID must be 3-64 characters (letters, digits, _, ., -).");
        return;
      }
      if (password.length < 8) {
        setError("Password must be at least 8 characters.");
        return;
      }
      if (password !== confirmPassword) {
        setError("Passwords do not match.");
        return;
      }
    } else if (!password) {
      setError("Password is required.");
      return;
    }

    setSubmitting(true);
    const res =
      mode === "login"
        ? await loginUser(apiBase, cleanId, password)
        : await registerUser(apiBase, cleanId, password);
    setSubmitting(false);

    if (res.error || !res.user) {
      setError(res.error?.summary || "Authentication failed.");
      return;
    }

    setPassword("");
    setConfirmPassword("");
    onAuthenticated(res.user);
  };

  const handleDemoLogin = async () => {
    setError(null);
    setSubmitting(true);
    const res = await loginDemoUser(apiBase);
    setSubmitting(false);
    if (res.error || !res.user) {
      setError(res.error?.summary || "Demo login is not available.");
      return;
    }
    setPassword("");
    setConfirmPassword("");
    onAuthenticated(res.user);
  };

  return (
    <div
      style={{
        minHeight: "100vh",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 24,
        background: "var(--bg)",
        color: "var(--text)",
      }}
    >
      <div
        className="panel"
        style={{ width: "100%", maxWidth: 420, padding: 28, position: "relative" }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginBottom: 20,
          }}
        >
          <div className="brand">
            <div className="brand-icon">
              <img src="/code-review.svg" alt="Review Code Studio" />
            </div>
            <div>
              <h1 style={{ fontSize: "1.1rem", margin: 0 }}>Review Code Studio</h1>
              <span style={{ fontSize: "0.75rem", color: "var(--muted)" }}>
                Encrypted Per-User Workspace
              </span>
            </div>
          </div>
          <button
            type="button"
            className="secondary-btn"
            onClick={onToggleTheme}
            aria-label="Toggle Light/Dark Theme"
          >
            {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
          </button>
        </div>

        <div className="mode-switcher" style={{ width: "100%", marginBottom: 18 }}>
          <button
            type="button"
            className={`mode-btn ${mode === "login" ? "active" : ""}`}
            style={{ flex: 1, justifyContent: "center" }}
            onClick={() => {
              setMode("login");
              setError(null);
            }}
          >
            <Lock size={14} /> Sign In
          </button>
          <button
            type="button"
            className={`mode-btn ${mode === "register" ? "active" : ""}`}
            style={{ flex: 1, justifyContent: "center" }}
            onClick={() => {
              setMode("register");
              setError(null);
            }}
          >
            <UserPlus size={14} /> Create Account
          </button>
        </div>

        {backendOffline && (
          <div className="alert-banner warning" style={{ marginBottom: 14 }}>
            <div className="step-sub">
              Backend at <span className="mono">{apiBase}</span> is unreachable. Start FastAPI and
              check <span className="mono">MONGODB_URI</span> / <span className="mono">ENCRYPTION_KEY</span>.
            </div>
          </div>
        )}

        {error && (
          <div className="alert-banner" style={{ marginBottom: 14 }}>
            <div className="step-sub" style={{ color: "var(--danger)" }}>
              {error}
            </div>
          </div>
        )}

        <form onSubmit={(e) => void handleSubmit(e)} style={{ display: "grid", gap: 14 }}>
          <div className="field">
            <label htmlFor="auth-user-id">User ID</label>
            <input
              id="auth-user-id"
              className="input mono"
              autoComplete="username"
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              placeholder="e.g. your_username"
              disabled={submitting}
            />
          </div>

          <div className="field">
            <label htmlFor="auth-password">Password</label>
            <input
              id="auth-password"
              type="password"
              className="input"
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={mode === "register" ? "Minimum 8 characters" : "Enter password"}
              disabled={submitting}
            />
          </div>

          {mode === "register" && (
            <div className="field">
              <label htmlFor="auth-confirm-password">Confirm Password</label>
              <input
                id="auth-confirm-password"
                type="password"
                className="input"
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="Repeat password"
                disabled={submitting}
              />
            </div>
          )}

          <button type="submit" className="primary-btn" disabled={submitting} style={{ marginTop: 4 }}>
            {submitting
              ? mode === "login"
                ? "Signing in..."
                : "Creating account..."
              : mode === "login"
              ? "Sign In"
              : "Create Account"}
          </button>

          <button
            type="button"
            className="secondary-btn"
            disabled={submitting}
            onClick={() => void handleDemoLogin()}
            style={{ width: "100%", justifyContent: "center" }}
          >
            <Sparkles size={14} /> Try It
          </button>
        </form>

        <p className="step-sub" style={{ marginTop: 16, textAlign: "center" }}>
          Sessions use an <span className="mono">httpOnly</span> cookie. Your API keys are
          encrypted with AES-256-GCM in MongoDB Atlas.
        </p>
      </div>
    </div>
  );
}
