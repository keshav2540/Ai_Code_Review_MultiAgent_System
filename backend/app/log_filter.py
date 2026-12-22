"""Logging filter & formatter that redact API keys, DB credentials, auth secrets, and headers."""

import logging
import os
import re

_SAFE_ASSIGN_VAL_RE = re.compile(
    r"^(?:\[REDACTED\]|os\.getenv|os\.environ|process\.env|getenv|config\.|env\.|req\.|settings\.|<[^>]*>|\$\{?|\{\{?|none|null|true|false|undefined|changeme|example|your_|placeholder|xxx+|\*+)$",
    re.I,
)

_SECRET_ASSIGN_RE = re.compile(
    r"""(?i)\b([A-Za-z0-9_]*(?:key|secret|token|password|passwd|api)[A-Za-z0-9_]*)\b(\s*[:=]\s*)(['"]?)([^\s'",;){}\]\r\n#]{4,})(\3)"""
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bgsk_[A-Za-z0-9_-]{6,}"), "[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "[REDACTED]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{6,}"), "[REDACTED]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{6,}"), "[REDACTED]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"), "[REDACTED]"),
    (re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}"), "[REDACTED]"),
    (re.compile(r"(mongodb(?:\+srv)?://[^:\s/]+:)([^@\s/]+)(@)", re.I), r"\1[REDACTED]\3"),
    (
        re.compile(r"((?:authorization|cookie|set-cookie)\s*[:=]\s*)([^\r\n]+)", re.I),
        r"\1[REDACTED]",
    ),
)


def _redact_secret_assignment(match: re.Match[str]) -> str:
    name, sep, quote, val, end_quote = (
        match.group(1),
        match.group(2),
        match.group(3),
        match.group(4),
        match.group(5),
    )
    # Never redact safe lookups, placeholders, pure numbers, or already-redacted values
    stripped = val.strip()
    if not stripped or stripped == "[REDACTED]" or _SAFE_ASSIGN_VAL_RE.match(stripped):
        return match.group(0)
    if re.fullmatch(r"\d+(?:\.\d+)?", stripped):
        return match.group(0)
    # Skip unquoted code expressions like env.FOO, os.getenv(...), bar_name
    if not quote and (
        "(" in stripped
        or stripped.startswith(("os.", "process.", "self.", "cls.", "req.", "config.", "env."))
    ):
        return match.group(0)
    # Skip prose words after unquoted "key:" / "token=" unless clearly secret-like (quoted or digits/symbols)
    if not quote and re.fullmatch(r"[A-Za-z]+", stripped):
        return match.group(0)
    # Skip template variable names / file-like / markdown backtick descriptions
    if name.lower() in {"api", "key", "token", "secret"} and not quote and not re.search(r"[\d_-]", stripped):
        return match.group(0)
    return f"{name}{sep}{quote}[REDACTED]{end_quote}"


def redact_secrets(text: str) -> str:
    """Replace API keys (sk-/gsk_/ghp_/AKIA/etc.), assigned secret literals, DB creds, and auth headers."""
    if not text:
        return text
    out = text
    for pattern, repl in _SECRET_PATTERNS:
        out = pattern.sub(repl, out)
    out = _SECRET_ASSIGN_RE.sub(_redact_secret_assignment, out)
    for env_name in ("JWT_SECRET", "ENCRYPTION_KEY"):
        val = os.getenv(env_name, "").strip()
        if len(val) >= 8 and val in out:
            out = out.replace(val, "[REDACTED]")
    return out


def redact_secrets_deep(obj):
    """Recursively redact every string field inside nested dicts, lists, and tuples."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, list):
        return [redact_secrets_deep(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact_secrets_deep(item) for item in obj)
    if isinstance(obj, dict):
        return {k: redact_secrets_deep(v) for k, v in obj.items()}
    return obj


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
