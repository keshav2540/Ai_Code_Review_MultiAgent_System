"""AES-256-GCM per-user secret encryption service backed by MongoDB user_secrets.

Public API (intentionally minimal):
- encrypt_secret(user_id, key_name, plaintext)
- decrypt_secret(user_id, key_name)
"""

import base64
from datetime import datetime, timezone
import logging
import os
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.config import decode_encryption_key, get_settings, mask_secret_preview
from app.db import assert_plain_str, get_user_secrets_collection

logger = logging.getLogger(__name__)


def _build_aad(user_id: str, key_name: str) -> bytes:
    """Bind ciphertext to its owner and key name using AES-GCM associated data."""
    return f"{user_id}:{key_name}".encode("utf-8")


def _get_master_key() -> tuple[bytes, int]:
    settings = get_settings()
    return decode_encryption_key(settings.encryption_key), settings.encryption_key_version


def encrypt_secret(user_id: str, key_name: str, plaintext: str) -> dict:
    """Encrypt plaintext with a fresh 12-byte nonce (AES-256-GCM) and upsert into MongoDB."""
    clean_uid = assert_plain_str(user_id, "user_id")
    clean_key = assert_plain_str(key_name, "key_name")
    if not isinstance(plaintext, str) or not plaintext.strip():
        raise ValueError("Secret value cannot be empty")
    clean_val = plaintext.strip()

    master_key, key_version = _get_master_key()
    nonce = os.urandom(12)
    aad = _build_aad(clean_uid, clean_key)
    ciphertext = AESGCM(master_key).encrypt(nonce, clean_val.encode("utf-8"), aad)

    now = datetime.now(timezone.utc)
    ct_b64 = base64.b64encode(ciphertext).decode("ascii")
    nonce_b64 = base64.b64encode(nonce).decode("ascii")
    masked = mask_secret_preview(clean_val)

    col = get_user_secrets_collection()
    col.update_one(
        {"user_id": clean_uid, "key_name": clean_key},
        {
            "$set": {
                "ciphertext": ct_b64,
                "nonce": nonce_b64,
                "key_version": key_version,
                "masked_preview": masked,
                "updated_at": now,
            },
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )
    return {
        "user_id": clean_uid,
        "key_name": clean_key,
        "key_version": key_version,
        "updated_at": now,
    }


def decrypt_secret(user_id: str, key_name: str) -> str | None:
    """Fetch and decrypt a user's secret in memory. Returns None if not saved.

    Raises RuntimeError (generic message, never leaking ciphertext or plaintext)
    when decryption fails due to tampering, wrong key, or owner mismatch.
    """
    clean_uid = assert_plain_str(user_id, "user_id")
    clean_key = assert_plain_str(key_name, "key_name")

    col = get_user_secrets_collection()
    doc = col.find_one({"user_id": clean_uid, "key_name": clean_key})
    if not doc:
        return None

    master_key, _current_version = _get_master_key()
    try:
        nonce = base64.b64decode(doc["nonce"], validate=True)
        ciphertext = base64.b64decode(doc["ciphertext"], validate=True)
        aad = _build_aad(clean_uid, clean_key)
        plaintext_bytes = AESGCM(master_key).decrypt(nonce, ciphertext, aad)
        return plaintext_bytes.decode("utf-8")
    except (InvalidTag, KeyError, ValueError) as exc:
        logger.error("Secret decryption failed for user_id=%s key_name=%s", clean_uid, clean_key)
        raise RuntimeError("Failed to decrypt saved secret.") from exc
