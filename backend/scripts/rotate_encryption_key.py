"""Rotate ENCRYPTION_KEY by re-encrypting all documents in MongoDB user_secrets.

Usage:
  cd backend
  set OLD_ENCRYPTION_KEY=<old-base64-key>
  set NEW_ENCRYPTION_KEY=<new-base64-key>
  set NEW_KEY_VERSION=2
  .\\.venv\\Scripts\\python.exe scripts/rotate_encryption_key.py
"""

import base64
from datetime import datetime, timezone
import os
import sys
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pymongo import MongoClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import decode_encryption_key, get_settings  # noqa: E402


def main() -> None:
    settings = get_settings()
    old_key_raw = os.getenv("OLD_ENCRYPTION_KEY") or settings.encryption_key
    new_key_raw = os.getenv("NEW_ENCRYPTION_KEY", "")
    new_version = int(os.getenv("NEW_KEY_VERSION", str(settings.encryption_key_version + 1)))

    if not settings.mongodb_uri:
        raise RuntimeError("MONGODB_URI is required.")

    old_key = decode_encryption_key(old_key_raw)
    new_key = decode_encryption_key(new_key_raw)
    old_aes = AESGCM(old_key)
    new_aes = AESGCM(new_key)

    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=10000)
    try:
        col = client[settings.mongodb_db_name]["user_secrets"]
        docs = list(col.find({}))
        rotated = 0
        for doc in docs:
            uid = doc["user_id"]
            kname = doc["key_name"]
            aad = f"{uid}:{kname}".encode("utf-8")
            old_nonce = base64.b64decode(doc["nonce"], validate=True)
            old_ct = base64.b64decode(doc["ciphertext"], validate=True)
            plaintext = old_aes.decrypt(old_nonce, old_ct, aad)

            new_nonce = os.urandom(12)
            new_ct = new_aes.encrypt(new_nonce, plaintext, aad)
            col.update_one(
                {"_id": doc["_id"]},
                {
                    "$set": {
                        "ciphertext": base64.b64encode(new_ct).decode("ascii"),
                        "nonce": base64.b64encode(new_nonce).decode("ascii"),
                        "key_version": new_version,
                        "updated_at": datetime.now(timezone.utc),
                    }
                },
            )
            rotated += 1
        print(f"Rotated {rotated} secret document(s) to key_version={new_version}.")
    finally:
        client.close()


if __name__ == "__main__":
    main()
