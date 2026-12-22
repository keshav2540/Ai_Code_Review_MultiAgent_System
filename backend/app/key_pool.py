"""Per-user encrypted Groq API KeyPool backed by MongoDB groq_key_pool (AES-256-GCM).

Reuses the existing ENCRYPTION_KEY (32-byte base64) with per-(user_id, key_id) AAD binding.
Never logs, prints, or returns plaintext API keys.
"""

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import os
import re
from threading import Lock
import uuid

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.config import (
    decode_encryption_key,
    get_seed_groq_api_keys,
    get_settings,
    mask_secret_preview,
)
from app.crypto_service import decrypt_secret
from app.db import assert_plain_str, get_groq_key_pool_collection
from app.log_filter import redact_secrets

logger = logging.getLogger(__name__)

_GROQ_KEY_RE = re.compile(r"^gsk_[A-Za-z0-9_-]{8,}$")


def _pool_aad(user_id: str, key_id: str) -> bytes:
    """Bind each key ciphertext strictly to its owner and key record ID."""
    return f"{user_id}:groq_key_pool:{key_id}".encode("utf-8")


def _master_key() -> tuple[bytes, int]:
    settings = get_settings()
    return decode_encryption_key(settings.encryption_key), settings.encryption_key_version


def validate_groq_api_key_format(value: str) -> str | None:
    """Return an error message if a Groq API key is empty/malformed, else None."""
    if not isinstance(value, str) or not value.strip():
        return "Groq API key cannot be empty."
    if not _GROQ_KEY_RE.match(value.strip()):
        return "Invalid Groq API key format. Must start with gsk_."
    return None


@dataclass
class KeyEntry:
    """In-memory runtime entry for one Groq API key (plaintext hidden from repr/logs)."""

    id: str
    label: str
    plaintext: str = field(repr=False)
    masked_preview: str
    source: str = "db"  # "db" | "legacy" | "env"
    enabled: bool = True
    status: str = "active"  # "active" | "invalid"


def _doc_to_masked_dict(doc: dict) -> dict:
    created = doc.get("created_at")
    updated = doc.get("updated_at")
    tested = doc.get("last_tested_at")
    return {
        "id": doc["id"],
        "label": doc.get("label", "Key"),
        "masked_preview": doc.get("masked_preview", "****"),
        "enabled": bool(doc.get("enabled", True)),
        "status": doc.get("status", "active"),
        "created_at": created.isoformat() if created else None,
        "updated_at": updated.isoformat() if updated else None,
        "last_tested_at": tested.isoformat() if tested else None,
    }


def add_pool_key(user_id: str, label: str, plaintext: str) -> dict:
    """Encrypt (AES-256-GCM, fresh 12-byte nonce) and store a new pool key; returns masked dict only."""
    clean_uid = assert_plain_str(user_id, "user_id")
    clean_label = assert_plain_str(label, "label")[:64]
    err = validate_groq_api_key_format(plaintext)
    if err:
        raise ValueError(err)
    clean_val = plaintext.strip()

    key_id = uuid.uuid4().hex
    master_key, key_version = _master_key()
    nonce = os.urandom(12)
    ciphertext = AESGCM(master_key).encrypt(nonce, clean_val.encode("utf-8"), _pool_aad(clean_uid, key_id))
    now = datetime.now(timezone.utc)
    doc = {
        "id": key_id,
        "user_id": clean_uid,
        "label": clean_label,
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "key_version": key_version,
        "masked_preview": mask_secret_preview(clean_val),
        "enabled": True,
        "status": "active",
        "created_at": now,
        "updated_at": now,
        "last_tested_at": None,
    }
    get_groq_key_pool_collection().insert_one(doc)
    logger.info("Added Groq pool key user_id=%s key_id=%s label=%s", clean_uid, key_id, clean_label)
    return _doc_to_masked_dict(doc)


def list_pool_keys(user_id: str) -> list[dict]:
    """Return masked metadata for all pool keys owned by user_id (never decrypts)."""
    clean_uid = assert_plain_str(user_id, "user_id")
    cursor = (
        get_groq_key_pool_collection()
        .find({"user_id": clean_uid}, {"ciphertext": 0, "nonce": 0, "_id": 0})
        .sort("created_at", 1)
    )
    return [_doc_to_masked_dict(doc) for doc in cursor]


def update_pool_key(
    user_id: str,
    key_id: str,
    *,
    enabled: bool | None = None,
    label: str | None = None,
) -> dict | None:
    """Toggle enabled state or rename label for a user-owned pool key."""
    clean_uid = assert_plain_str(user_id, "user_id")
    clean_id = assert_plain_str(key_id, "key_id")
    updates: dict = {"updated_at": datetime.now(timezone.utc)}
    if enabled is not None:
        updates["enabled"] = bool(enabled)
    if label is not None:
        updates["label"] = assert_plain_str(label, "label")[:64]

    col = get_groq_key_pool_collection()
    res = col.update_one({"user_id": clean_uid, "id": clean_id}, {"$set": updates})
    if res.matched_count == 0:
        return None
    doc = col.find_one({"user_id": clean_uid, "id": clean_id}, {"ciphertext": 0, "nonce": 0, "_id": 0})
    return _doc_to_masked_dict(doc) if doc else None


def delete_pool_key(user_id: str, key_id: str) -> bool:
    """Delete a user-owned pool key."""
    clean_uid = assert_plain_str(user_id, "user_id")
    clean_id = assert_plain_str(key_id, "key_id")
    res = get_groq_key_pool_collection().delete_one({"user_id": clean_uid, "id": clean_id})
    return res.deleted_count > 0


def mark_pool_key_status(
    user_id: str,
    key_id: str,
    status: str,
    *,
    tested: bool = False,
) -> None:
    """Update status ('active' | 'invalid') for a DB-backed pool key."""
    if status not in ("active", "invalid"):
        raise ValueError(f"Unsupported key status: {status}")
    clean_uid = assert_plain_str(user_id, "user_id")
    clean_id = assert_plain_str(key_id, "key_id")
    updates: dict = {"status": status, "updated_at": datetime.now(timezone.utc)}
    if tested:
        updates["last_tested_at"] = updates["updated_at"]
    get_groq_key_pool_collection().update_one({"user_id": clean_uid, "id": clean_id}, {"$set": updates})


def decrypt_pool_key(user_id: str, key_id: str) -> str | None:
    """Decrypt a single user-owned pool key in memory. Raises RuntimeError on tampering/wrong key."""
    clean_uid = assert_plain_str(user_id, "user_id")
    clean_id = assert_plain_str(key_id, "key_id")
    doc = get_groq_key_pool_collection().find_one({"user_id": clean_uid, "id": clean_id})
    if not doc:
        return None
    master_key, _version = _master_key()
    try:
        nonce = base64.b64decode(doc["nonce"], validate=True)
        ciphertext = base64.b64decode(doc["ciphertext"], validate=True)
        plaintext = AESGCM(master_key).decrypt(nonce, ciphertext, _pool_aad(clean_uid, clean_id))
        return plaintext.decode("utf-8")
    except (InvalidTag, KeyError, ValueError) as exc:
        logger.error("KeyPool decryption failed user_id=%s key_id=%s", clean_uid, clean_id)
        raise RuntimeError(redact_secrets("Failed to decrypt pooled Groq API key.")) from exc


class KeyPool:
    """In-memory per-request pool of decrypted Groq API keys with round-robin start rotation."""

    def __init__(self, entries: list[KeyEntry]) -> None:
        self._entries: list[KeyEntry] = list(entries)
        self._rr_index = 0
        self._lock = Lock()

    @classmethod
    def load_for_user(
        cls,
        user_id: str,
        *,
        include_legacy_single: bool = True,
        include_env_seed: bool = True,
    ) -> "KeyPool":
        """Load enabled, non-invalid keys for user_id (DB pool -> legacy single key -> optional env seed)."""
        clean_uid = assert_plain_str(user_id, "user_id")
        entries: list[KeyEntry] = []
        seen_hashes: set[str] = set()

        def _append(entry: KeyEntry) -> None:
            # Avoid duplicate keys if the same secret is in both pool and legacy/env
            import hashlib

            digest = hashlib.sha256(entry.plaintext.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                return
            seen_hashes.add(digest)
            entries.append(entry)

        col = get_groq_key_pool_collection()
        docs = list(col.find({"user_id": clean_uid}).sort("created_at", 1))
        for doc in docs:
            if not doc.get("enabled", True) or doc.get("status") == "invalid":
                continue
            try:
                plaintext = decrypt_pool_key(clean_uid, doc["id"])
            except RuntimeError:
                continue
            if plaintext:
                _append(
                    KeyEntry(
                        id=doc["id"],
                        label=doc.get("label", "Key"),
                        plaintext=plaintext,
                        masked_preview=doc.get("masked_preview", mask_secret_preview(plaintext)),
                        source="db",
                        enabled=True,
                        status="active",
                    )
                )

        if not entries and include_legacy_single:
            try:
                legacy = decrypt_secret(clean_uid, "GROQ_API_KEY")
            except RuntimeError:
                legacy = None
            if legacy:
                _append(
                    KeyEntry(
                        id=f"legacy:{clean_uid}",
                        label="Primary (Settings)",
                        plaintext=legacy,
                        masked_preview=mask_secret_preview(legacy),
                        source="legacy",
                        enabled=True,
                        status="active",
                    )
                )

        if include_env_seed:
            for idx, raw_key in enumerate(get_seed_groq_api_keys(), start=1):
                if validate_groq_api_key_format(raw_key) is None:
                    _append(
                        KeyEntry(
                            id=f"env:{idx}",
                            label=f"Env Key #{idx}",
                            plaintext=raw_key.strip(),
                            masked_preview=mask_secret_preview(raw_key),
                            source="env",
                            enabled=True,
                            status="active",
                        )
                    )

        return cls(entries)

    @property
    def active_entries(self) -> list[KeyEntry]:
        return [e for e in self._entries if e.enabled and e.status != "invalid" and e.plaintext]

    def next_start_index(self) -> int:
        with self._lock:
            idx = self._rr_index
            self._rr_index += 1
            return idx

    def rotated_entries(self, start_index: int | None = None) -> list[KeyEntry]:
        active = self.active_entries
        if not active:
            return []
        idx = self.next_start_index() if start_index is None else start_index
        offset = idx % len(active)
        return active[offset:] + active[:offset]

    def masked_list(self) -> list[dict]:
        return [
            {
                "id": e.id,
                "label": e.label,
                "masked_preview": e.masked_preview,
                "source": e.source,
                "enabled": e.enabled,
                "status": e.status,
            }
            for e in self._entries
        ]

    def wipe(self) -> None:
        """Clear plaintext key strings from memory once a request finishes."""
        with self._lock:
            for entry in self._entries:
                entry.plaintext = ""
            self._entries.clear()
