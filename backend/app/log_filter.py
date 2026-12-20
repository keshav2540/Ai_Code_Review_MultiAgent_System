"""Logging filter & formatter that redact API keys, DB credentials, auth secrets, and headers."""

import logging
import os
import re

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"gsk_[A-Za-z0-9_-]{6,}"), "[REDACTED]"),
    (re.compile(r"ghp_[A-Za-z0-9_]{6,}"), "[REDACTED]"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{6,}"), "[REDACTED]"),
    (re.compile(r"(mongodb(?:\+srv)?://[^:\s/]+:)([^@\s/]+)(@)", re.I), r"\1[REDACTED]\3"),
    (
        re.compile(r"((?:authorization|cookie|set-cookie)\s*[:=]\s*)([^\r\n]+)", re.I),
        r"\1[REDACTED]",
    ),
)


def redact_secrets(text: str) -> str:
    """Replace known API keys, DB passwords, auth headers, JWT_SECRET, and ENCRYPTION_KEY."""
    if not text:
        return text
    out = text
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    for env_name in ("JWT_SECRET", "ENCRYPTION_KEY"):
        val = os.getenv(env_name, "").strip()
        if len(val) >= 8 and val in out:
            out = out.replace(val, "[REDACTED]")
    return out


class SecretRedactingFilter(logging.Filter):
    """Attach to root/uvicorn loggers so secrets never leak into logs or exc_text tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: (redact_secrets(v) if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
        if isinstance(record.exc_text, str):
            record.exc_text = redact_secrets(record.exc_text)
        return True


class RedactingFormatter(logging.Formatter):
    """Wrap any logging.Formatter to scrub formatted output including full tracebacks."""

    def __init__(self, inner: logging.Formatter | None = None) -> None:
        super().__init__()
        self._inner = inner or logging.Formatter()

    def format(self, record: logging.LogRecord) -> str:
        return redact_secrets(self._inner.format(record))


def install_secret_redaction_filter() -> None:
    """Install SecretRedactingFilter and RedactingFormatter on root & uvicorn loggers idempotently."""
    flt = SecretRedactingFilter()
    for name in (None, "uvicorn", "uvicorn.access", "uvicorn.error", "app"):
        target = logging.getLogger(name)
        if not any(isinstance(f, SecretRedactingFilter) for f in target.filters):
            target.addFilter(flt)
        for handler in target.handlers:
            if not isinstance(handler.formatter, RedactingFormatter):
                handler.setFormatter(RedactingFormatter(handler.formatter))
