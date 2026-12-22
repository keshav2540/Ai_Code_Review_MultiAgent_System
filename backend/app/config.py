"""Application configuration loaded from environment variables."""

import base64
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)


@dataclass(frozen=True)
class UserSecretDef:
    """Definition of a user-level env variable stored encrypted per user in MongoDB."""

    name: str
    label: str
    required: bool
    pattern: str | None = None
    format_hint: str = ""
    description: str = ""


# Single source of truth for user-level secrets shown on the Settings page.
USER_SECRET_DEFS: tuple[UserSecretDef, ...] = (
    UserSecretDef(
        name="GROQ_API_KEY",
        label="Groq API Key",
        required=True,
        pattern=r"^gsk_[A-Za-z0-9_-]{8,}$",
        format_hint="Must start with gsk_",
        description="Used to run the multi-agent LLM review and summary.",
    ),
    UserSecretDef(
        name="GITHUB_TOKEN",
        label="GitHub Token",
        required=True,
        pattern=r"^(ghp_|github_pat_)[A-Za-z0-9_]{8,}$",
        format_hint="Must start with ghp_ or github_pat_",
        description="Used to read repositories, branches, PR diffs, and optionally post reviews.",
    ),
)

USER_SECRET_MAP: dict[str, UserSecretDef] = {
    item.name: item for item in USER_SECRET_DEFS
}


def validate_user_secret_value(key_name: str, value: str) -> str | None:
    """Return an error message if a secret value fails validation, or None if valid."""
    spec = USER_SECRET_MAP.get(key_name)
    if not spec:
        return f"Unknown setting '{key_name}'."
    if not isinstance(value, str) or not value.strip():
        return f"{spec.label} cannot be empty."
    cleaned = value.strip()
    if spec.pattern and not re.match(spec.pattern, cleaned):
        return f"Invalid {spec.label} format. {spec.format_hint}."
    return None


def mask_secret_preview(plaintext: str) -> str:
    """Return masked preview showing only first 4 and last 4 characters."""
    value = (plaintext or "").strip()
    if len(value) <= 8:
        return "****"
    return f"{value[:4]}****{value[-4:]}"


_GROQ_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]{2,100}$")


def get_default_groq_model() -> str:
    """Read the server default GROQ_MODEL fresh from env (no lru_cache)."""
    return os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"


def validate_groq_model_name(model_name: str) -> str | None:
    """Validate a non-secret Groq model identifier; empty string means reset to default."""
    if not isinstance(model_name, str):
        return "Model name must be a plain string."
    cleaned = model_name.strip()
    if not cleaned:
        return None
    if "$" in cleaned or not _GROQ_MODEL_RE.match(cleaned):
        return "Model name must be 2-100 characters (letters, digits, ., _, :, /, -)."
    return None


_ALLOWED_AGENT_MODEL_KEYS = frozenset(
    {"security", "bug_logic", "performance", "style", "tests", "data_flow", "recheck"}
)


def get_agent_models() -> dict[str, str]:
    """Read optional AGENT_MODELS JSON map fresh from env (no lru_cache)."""
    import json

    raw = os.getenv("AGENT_MODELS", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except Exception:
        return {}
    if not isinstance(parsed, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in parsed.items():
        if k in _ALLOWED_AGENT_MODEL_KEYS and isinstance(v, str) and v.strip():
            if validate_groq_model_name(v.strip()) is None:
                out[k] = v.strip()
    return out


def get_model_for_agent(agent_name: str, fallback_model: str) -> str:
    """Return configured per-agent model from AGENT_MODELS, else fallback_model."""
    models = get_agent_models()
    return models.get(agent_name) or fallback_model


DEFAULT_MODEL_FALLBACK: tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
)


def get_model_fallback() -> tuple[str, ...]:
    """Read MODEL_FALLBACK (JSON array or comma-separated) fresh from env, best to cheapest."""
    import json

    raw = os.getenv("MODEL_FALLBACK", "").strip()
    if not raw:
        return DEFAULT_MODEL_FALLBACK
    items: list[str] = []
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                items = [str(x).strip() for x in parsed if isinstance(x, str) and x.strip()]
        except Exception:
            items = []
    else:
        items = [x.strip() for x in raw.split(",") if x.strip()]
    valid = [m for m in items if validate_groq_model_name(m) is None]
    return tuple(dict.fromkeys(valid)) or DEFAULT_MODEL_FALLBACK


def sanitize_model_env_key(model: str) -> str:
    """Convert a model name like 'openai/gpt-oss-120b' into 'OPENAI_GPT_OSS_120B'."""
    return re.sub(r"[^A-Za-z0-9]+", "_", (model or "").strip()).strip("_").upper()


def get_tpm_limit_for_model(model: str) -> int:
    """Read TPM_LIMIT_<MODEL> fresh from env, falling back to TPM_LIMIT (default 8000)."""
    env_key = f"TPM_LIMIT_{sanitize_model_env_key(model)}"
    raw = os.getenv(env_key, "").strip()
    if raw:
        try:
            return max(500, int(raw))
        except ValueError:
            pass
    raw_global = os.getenv("TPM_LIMIT", "").strip()
    if raw_global:
        try:
            return max(500, int(raw_global))
        except ValueError:
            pass
    return 8000


def get_seed_groq_api_keys() -> list[str]:
    """Read optional comma-separated GROQ_API_KEYS seed/fallback (empty by default)."""
    raw = os.getenv("GROQ_API_KEYS", "").strip()
    if not raw:
        return []
    return [k.strip() for k in raw.split(",") if k.strip()]


def resolve_max_concurrency(active_key_count: int) -> int:
    """Default MAX_CONCURRENCY to number of active keys (capped 1..8); honor explicit env override."""
    raw = os.getenv("MAX_CONCURRENCY", "").strip()
    if raw:
        try:
            return max(1, min(8, int(raw)))
        except ValueError:
            pass
    return max(1, min(8, max(1, active_key_count)))


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_origins(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def decode_encryption_key(raw: str) -> bytes:
    """Validate and decode base64 ENCRYPTION_KEY into exactly 32 raw bytes."""
    if not raw or not raw.strip():
        raise RuntimeError(
            "ENCRYPTION_KEY is missing. Generate one with: "
            'python -c "import os,base64;print(base64.b64encode(os.urandom(32)).decode())"'
        )
    try:
        key_bytes = base64.b64decode(raw.strip(), validate=True)
    except Exception as exc:
        raise RuntimeError(
            "ENCRYPTION_KEY must be valid base64 encoding 32 bytes."
        ) from exc
    if len(key_bytes) != 32:
        raise RuntimeError(
            f"ENCRYPTION_KEY must decode to exactly 32 bytes (got {len(key_bytes)})."
        )
    return key_bytes


@dataclass(frozen=True)
class Settings:
    """Runtime server-level settings for Code Review Studio."""

    # Server-level database, auth & encryption config
    mongodb_uri: str
    mongodb_db_name: str
    jwt_secret: str
    encryption_key: str
    app_env: str = "development"
    encryption_key_version: int = 1
    jwt_expire_minutes: int = 60
    cookie_secure: bool = True
    cookie_samesite: str = "lax"
    # App/model defaults (user keys are NEVER loaded from server env)
    groq_model: str = "llama-3.3-70b-versatile"
    cors_allowed_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://[::1]:5173",
    )
    rate_limit_per_minute: int = 30
    login_rate_limit_per_minute: int = 5
    register_rate_limit_per_minute: int = 5
    settings_rate_limit_per_minute: int = 30
    settings_test_rate_limit_per_minute: int = 10
    max_concurrent_reviews: int = 5
    trust_proxy_hops: int = 1
    github_timeout_seconds: int = 15
    max_diff_chars: int = 24000
    max_patch_chars: int = 6000
    max_context_chars: int = 2000
    max_pr_token_budget: int = 6000
    tpm_limit: int = 8000
    max_prompt_tokens: int = 3500
    max_output_tokens: int = 4096
    max_concurrency: int = 2
    max_router_wait_seconds: float = 90.0
    max_inline_comments: int = 25
    default_dry_run: bool = True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache settings from the current environment."""
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
    cors_raw = os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://[::1]:5173",
    )
    cookie_samesite = os.getenv("COOKIE_SAMESITE", "lax").strip().lower()
    return Settings(
        mongodb_uri=os.getenv("MONGODB_URI", "").strip(),
        mongodb_db_name=os.getenv("MONGODB_DB_NAME", "reviewbot_studio").strip(),
        jwt_secret=os.getenv("JWT_SECRET", "").strip(),
        encryption_key=os.getenv("ENCRYPTION_KEY", "").strip(),
        app_env=os.getenv("APP_ENV", "development").strip().lower(),
        encryption_key_version=int(os.getenv("ENCRYPTION_KEY_VERSION", "1")),
        jwt_expire_minutes=int(os.getenv("JWT_EXPIRE_MINUTES", "60")),
        cookie_secure=_parse_bool(os.getenv("COOKIE_SECURE"), True),
        cookie_samesite=cookie_samesite,
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        cors_allowed_origins=_parse_origins(cors_raw),
        rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "30")),
        login_rate_limit_per_minute=int(os.getenv("LOGIN_RATE_LIMIT_PER_MINUTE", "5")),
        register_rate_limit_per_minute=int(os.getenv("REGISTER_RATE_LIMIT_PER_MINUTE", "5")),
        settings_rate_limit_per_minute=int(os.getenv("SETTINGS_RATE_LIMIT_PER_MINUTE", "30")),
        settings_test_rate_limit_per_minute=int(os.getenv("SETTINGS_TEST_RATE_LIMIT_PER_MINUTE", "10")),
        max_concurrent_reviews=max(1, int(os.getenv("MAX_CONCURRENT_REVIEWS", "5"))),
        trust_proxy_hops=max(0, int(os.getenv("TRUST_PROXY_HOPS", "1"))),
        github_timeout_seconds=max(5, int(os.getenv("GITHUB_TIMEOUT_SECONDS", "15"))),
        max_diff_chars=int(os.getenv("MAX_DIFF_CHARS", "24000")),
        max_patch_chars=int(os.getenv("MAX_PATCH_CHARS", "6000")),
        max_context_chars=int(os.getenv("MAX_CONTEXT_CHARS", "2000")),
        max_pr_token_budget=int(os.getenv("MAX_PR_TOKEN_BUDGET", "6000")),
        tpm_limit=max(500, int(os.getenv("TPM_LIMIT", "8000"))),
        max_prompt_tokens=max(400, int(os.getenv("MAX_PROMPT_TOKENS", "3500"))),
        max_output_tokens=max(256, int(os.getenv("MAX_OUTPUT_TOKENS", "4096"))),
        max_concurrency=resolve_max_concurrency(2),
        max_router_wait_seconds=max(0.0, float(os.getenv("MAX_ROUTER_WAIT_SECONDS", "90"))),
        max_inline_comments=int(os.getenv("MAX_INLINE_COMMENTS", "25")),
        default_dry_run=_parse_bool(os.getenv("DEFAULT_DRY_RUN"), True),
    )


def validate_startup_config(settings: Settings | None = None) -> None:
    """Fail fast at app startup if required MongoDB, JWT, or encryption env vars are missing/invalid."""
    cfg = settings or get_settings()
    if not cfg.mongodb_uri:
        raise RuntimeError(
            "MONGODB_URI is missing. Set your MongoDB Atlas connection string (mongodb+srv://...) in backend/.env."
        )
    if not cfg.mongodb_db_name:
        raise RuntimeError("MONGODB_DB_NAME is missing in backend/.env.")
    if not cfg.jwt_secret or len(cfg.jwt_secret) < 16:
        raise RuntimeError(
            "JWT_SECRET is missing or too short (minimum 16 characters). "
            'Generate one with: python -c "import secrets;print(secrets.token_urlsafe(32))"'
        )
    if cfg.cookie_samesite not in {"lax", "strict", "none"}:
        raise RuntimeError(
            f"COOKIE_SAMESITE must be one of 'lax', 'strict', or 'none' (got '{cfg.cookie_samesite}')."
        )
    if cfg.app_env == "production" and not cfg.cookie_secure:
        raise RuntimeError(
            "COOKIE_SECURE must be true when APP_ENV=production."
        )
    if cfg.cookie_samesite == "none" and not cfg.cookie_secure:
        raise RuntimeError(
            "COOKIE_SECURE must be true when COOKIE_SAMESITE=none."
        )
    decode_encryption_key(cfg.encryption_key)
