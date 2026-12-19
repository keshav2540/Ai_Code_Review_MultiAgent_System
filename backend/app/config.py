"""Application configuration loaded from environment variables."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from dotenv import load_dotenv

_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_origins(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Multi-Agent AI Code Reviewer."""

    groq_api_key: str
    groq_model: str
    github_token: str
    cors_allowed_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://[::1]:5173",
    )
    review_api_key: str = ""
    rate_limit_per_minute: int = 30
    max_diff_chars: int = 24000
    max_patch_chars: int = 6000
    max_context_chars: int = 2000
    max_pr_token_budget: int = 6000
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
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        github_token=os.getenv("GITHUB_TOKEN", ""),
        cors_allowed_origins=_parse_origins(cors_raw),
        review_api_key=os.getenv("REVIEW_API_KEY", ""),
        rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "30")),
        max_diff_chars=int(os.getenv("MAX_DIFF_CHARS", "24000")),
        max_patch_chars=int(os.getenv("MAX_PATCH_CHARS", "6000")),
        max_context_chars=int(os.getenv("MAX_CONTEXT_CHARS", "2000")),
        max_pr_token_budget=int(os.getenv("MAX_PR_TOKEN_BUDGET", "6000")),
        max_inline_comments=int(os.getenv("MAX_INLINE_COMMENTS", "25")),
        default_dry_run=_parse_bool(os.getenv("DEFAULT_DRY_RUN"), True),
    )
