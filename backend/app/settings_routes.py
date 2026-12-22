"""Authenticated Settings routes for per-user encrypted secrets (never returns plaintext)."""

from datetime import datetime, timezone
import logging
from fastapi import APIRouter, Depends
import httpx
from pydantic import BaseModel, Field

from app.auth import get_current_user
from app.config import (
    USER_SECRET_DEFS,
    USER_SECRET_MAP,
    get_default_groq_model,
    get_settings,
    mask_secret_preview,
    validate_groq_model_name,
    validate_user_secret_value,
)
from app.crypto_service import decrypt_secret, encrypt_secret
from app.db import assert_plain_str, get_user_secrets_collection, get_users_collection
from app.errors import ReviewPipelineException, make_error
from app.key_pool import (
    add_pool_key,
    decrypt_pool_key,
    delete_pool_key,
    list_pool_keys,
    mark_pool_key_status,
    update_pool_key,
)
from app.llm_router import get_shared_llm_router
from app.log_filter import redact_secrets
from app.rate_limit import check_rate_limit

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/settings", tags=["settings"])


class SaveSecretRequest(BaseModel):
    key_name: str = Field(min_length=1, max_length=64)
    value: str = Field(max_length=2048)


class TestSecretRequest(BaseModel):
    key_name: str = Field(min_length=1, max_length=64)


class DeleteSecretRequest(BaseModel):
    confirm_key_name: str = Field(min_length=1, max_length=64)


class SavePreferencesRequest(BaseModel):
    groq_model: str = Field(default="", max_length=100)


@router.get("/secrets")
def list_user_secrets(user_id: str = Depends(get_current_user)) -> dict:
    """Return status and masked previews for every user-level variable. Never returns plaintext."""
    check_rate_limit(
        scope="settings:read",
        identity=user_id,
        limit=get_settings().settings_rate_limit_per_minute,
        stage="settings:list",
    )
    col = get_user_secrets_collection()
    docs = {
        doc["key_name"]: doc
        for doc in col.find({"user_id": user_id}, {"ciphertext": 0, "nonce": 0})
    }

    items: list[dict] = []
    for spec in USER_SECRET_DEFS:
        doc = docs.get(spec.name)
        is_saved = doc is not None
        masked_preview = ""
        updated_at = None
        decryption_error = False

        if is_saved:
            ts = doc.get("updated_at")
            updated_at = ts.isoformat() if ts else None
            stored_mask = doc.get("masked_preview")
            if isinstance(stored_mask, str) and stored_mask:
                masked_preview = stored_mask
            else:
                # Lazy migration for legacy records created before masked_preview was stored
                try:
                    plaintext = decrypt_secret(user_id, spec.name)
                    masked_preview = mask_secret_preview(plaintext or "")
                    del plaintext
                    if masked_preview:
                        col.update_one(
                            {"user_id": user_id, "key_name": spec.name},
                            {"$set": {"masked_preview": masked_preview}},
                        )
                except RuntimeError:
                    masked_preview = "****"
                    decryption_error = True

        items.append(
            {
                "key_name": spec.name,
                "label": spec.label,
                "required": spec.required,
                "format_hint": spec.format_hint,
                "description": spec.description,
                "is_saved": is_saved,
                "masked_preview": masked_preview,
                "updated_at": updated_at,
                "decryption_error": decryption_error,
            }
        )
    return {"secrets": items}


@router.put("/secrets")
def save_user_secret(
    payload: SaveSecretRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Validate, encrypt (fresh 12-byte nonce), and upsert a user secret. Rejects empty values."""
    check_rate_limit(
        scope="settings:write",
        identity=user_id,
        limit=get_settings().settings_rate_limit_per_minute,
        stage="settings:save",
    )
    try:
        key_name = assert_plain_str(payload.key_name, "key_name")
    except ValueError as exc:
        raise ReviewPipelineException(
            make_error(
                "SECRET_VALIDATION_ERROR",
                stage="settings:save",
                summary="Invalid setting key name.",
                root_cause=str(exc),
            ),
            status_code=400,
        ) from exc

    validation_err = validate_user_secret_value(key_name, payload.value)
    if validation_err:
        raise ReviewPipelineException(
            make_error(
                "SECRET_VALIDATION_ERROR",
                stage="settings:save",
                summary=validation_err,
                root_cause=validation_err,
            ),
            status_code=400,
        )

    meta = encrypt_secret(user_id, key_name, payload.value)
    masked = mask_secret_preview(payload.value)
    spec = USER_SECRET_MAP[key_name]
    logger.info("Saved encrypted secret user_id=%s key_name=%s", user_id, key_name)
    return {
        "key_name": key_name,
        "label": spec.label,
        "is_saved": True,
        "masked_preview": masked,
        "updated_at": meta["updated_at"].isoformat(),
    }


@router.post("/secrets/test")
def test_user_secret(
    payload: TestSecretRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Validate a user's saved key using a harmless read-only API call."""
    check_rate_limit(
        scope="settings:test",
        identity=user_id,
        limit=get_settings().settings_test_rate_limit_per_minute,
        stage="settings:test",
        summary="Too many connection test requests. Please wait a minute.",
    )
    try:
        key_name = assert_plain_str(payload.key_name, "key_name")
    except ValueError as exc:
        raise ReviewPipelineException(
            make_error("SECRET_VALIDATION_ERROR", stage="settings:test", summary=str(exc)),
            status_code=400,
        ) from exc

    if key_name not in USER_SECRET_MAP:
        raise ReviewPipelineException(
            make_error("SECRET_VALIDATION_ERROR", stage="settings:test", summary=f"Unknown key '{key_name}'."),
            status_code=400,
        )

    try:
        value = decrypt_secret(user_id, key_name)
    except RuntimeError as exc:
        return {"key_name": key_name, "valid": False, "detail": "Unable to decrypt saved key."}

    if not value:
        return {"key_name": key_name, "valid": False, "detail": "Not saved yet."}

    try:
        if key_name == "GITHUB_TOKEN":
            resp = httpx.get(
                "https://api.github.com/user",
                headers={"Authorization": f"Bearer {value}", "Accept": "application/vnd.github+json"},
                timeout=10.0,
            )
            ok = resp.status_code == 200
            detail = "GitHub token is valid." if ok else f"GitHub returned HTTP {resp.status_code}."
            return {"key_name": key_name, "valid": ok, "detail": detail}
        if key_name == "GROQ_API_KEY":
            resp = httpx.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {value}"},
                timeout=10.0,
            )
            ok = resp.status_code == 200
            detail = "Groq API key is valid." if ok else f"Groq returned HTTP {resp.status_code}."
            return {"key_name": key_name, "valid": ok, "detail": detail}
        return {"key_name": key_name, "valid": True, "detail": "Saved and decrypted successfully."}
    except Exception:
        return {"key_name": key_name, "valid": False, "detail": "Connection test failed (network error)."}
    finally:
        del value


@router.delete("/secrets/{key_name}")
def remove_user_secret(
    key_name: str,
    payload: DeleteSecretRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Backend-only explicit Remove endpoint requiring exact key_name confirmation."""
    check_rate_limit(
        scope="settings:delete",
        identity=user_id,
        limit=get_settings().settings_rate_limit_per_minute,
        stage="settings:delete",
    )
    clean_key = assert_plain_str(key_name, "key_name")
    if payload.confirm_key_name.strip() != clean_key:
        raise ReviewPipelineException(
            make_error(
                "SECRET_VALIDATION_ERROR",
                stage="settings:delete",
                summary="Confirmation key name did not match.",
                root_cause="confirm_key_name must exactly match the key being removed.",
            ),
            status_code=400,
        )
    res = get_user_secrets_collection().delete_one({"user_id": user_id, "key_name": clean_key})
    logger.info("Removed secret user_id=%s key_name=%s deleted=%d", user_id, clean_key, res.deleted_count)
    return {"key_name": clean_key, "deleted": res.deleted_count > 0}


def _build_preferences_response(user_doc: dict | None) -> dict:
    default_model = get_default_groq_model()
    raw_model = user_doc.get("groq_model") if isinstance(user_doc, dict) else None
    custom_model = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else ""
    ts = user_doc.get("groq_model_updated_at") if isinstance(user_doc, dict) else None
    return {
        "groq_model": custom_model,
        "effective_groq_model": custom_model or default_model,
        "default_groq_model": default_model,
        "is_custom": bool(custom_model),
        "updated_at": ts.isoformat() if ts else None,
    }


@router.get("/preferences")
def get_user_preferences(user_id: str = Depends(get_current_user)) -> dict:
    """Return the user's non-secret model preference with fresh server env default."""
    check_rate_limit(
        scope="settings:read",
        identity=user_id,
        limit=get_settings().settings_rate_limit_per_minute,
        stage="settings:preferences",
    )
    user_doc = get_users_collection().find_one(
        {"user_id": user_id}, {"groq_model": 1, "groq_model_updated_at": 1}
    )
    return _build_preferences_response(user_doc)


@router.put("/preferences")
def save_user_preferences(
    payload: SavePreferencesRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Save or reset the logged-in user's non-secret GROQ_MODEL preference (takes effect next run)."""
    check_rate_limit(
        scope="settings:write",
        identity=user_id,
        limit=get_settings().settings_rate_limit_per_minute,
        stage="settings:preferences",
    )
    err = validate_groq_model_name(payload.groq_model)
    if err:
        raise ReviewPipelineException(
            make_error(
                "SECRET_VALIDATION_ERROR",
                stage="settings:preferences",
                summary=err,
                root_cause=err,
            ),
            status_code=400,
        )

    cleaned = payload.groq_model.strip()
    now = datetime.now(timezone.utc)
    users = get_users_collection()
    if cleaned:
        users.update_one(
            {"user_id": user_id},
            {"$set": {"groq_model": cleaned, "groq_model_updated_at": now}},
        )
    else:
        users.update_one(
            {"user_id": user_id},
            {"$unset": {"groq_model": "", "groq_model_updated_at": ""}},
        )
    user_doc = users.find_one({"user_id": user_id}, {"groq_model": 1, "groq_model_updated_at": 1})
    logger.info("Updated GROQ_MODEL preference user_id=%s custom=%s", user_id, bool(cleaned))
    return _build_preferences_response(user_doc)


# ============================================================
# Multi-Key Groq Pool endpoints (AES-256-GCM, masked-only API)
# ============================================================


class AddPoolKeyRequest(BaseModel):
    label: str = Field(min_length=1, max_length=64)
    api_key: str = Field(min_length=1, max_length=256)


class UpdatePoolKeyRequest(BaseModel):
    enabled: bool | None = None
    label: str | None = Field(default=None, min_length=1, max_length=64)


@router.post("/keys", status_code=201)
def create_pool_key(
    payload: AddPoolKeyRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Encrypt and store a new Groq API key in the user's pool (returns masked metadata only)."""
    check_rate_limit(
        scope="settings:keys:add",
        identity=user_id,
        limit=get_settings().settings_rate_limit_per_minute,
        stage="settings:keys:add",
        summary="Too many key additions. Please wait a minute.",
    )
    try:
        return add_pool_key(user_id, payload.label, payload.api_key)
    except ValueError as exc:
        safe_msg = redact_secrets(str(exc))
        raise ReviewPipelineException(
            make_error(
                "SECRET_VALIDATION_ERROR",
                stage="settings:keys:add",
                summary=safe_msg,
                root_cause=safe_msg,
            ),
            status_code=400,
        ) from exc


@router.get("/keys/stats")
def get_pool_key_stats(user_id: str = Depends(get_current_user)) -> dict:
    """Return per-key usage and (key, model) cooldown stats (masked keys only)."""
    check_rate_limit(
        scope="settings:read",
        identity=user_id,
        limit=get_settings().settings_rate_limit_per_minute,
        stage="settings:keys:stats",
    )
    masked = list_pool_keys(user_id)
    return {"keys": get_shared_llm_router().get_stats(masked)}


@router.get("/keys")
def get_pool_keys(user_id: str = Depends(get_current_user)) -> dict:
    """List masked Groq API keys owned by the logged-in user with live cooldown status."""
    check_rate_limit(
        scope="settings:read",
        identity=user_id,
        limit=get_settings().settings_rate_limit_per_minute,
        stage="settings:keys:list",
    )
    masked = list_pool_keys(user_id)
    stats_by_id = {s["id"]: s for s in get_shared_llm_router().get_stats(masked)}
    enriched: list[dict] = []
    for item in masked:
        stat = stats_by_id.get(item["id"])
        cooling = stat is not None and stat.get("status") == "cooling_down"
        effective_status = stat["status"] if stat else item["status"]
        enriched.append(
            {
                **item,
                "status": effective_status,
                "cooling_down": cooling,
            }
        )
    return {"keys": enriched}


@router.patch("/keys/{key_id}")
def patch_pool_key(
    key_id: str,
    payload: UpdatePoolKeyRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Enable/disable or rename a user-owned Groq pool key."""
    check_rate_limit(
        scope="settings:write",
        identity=user_id,
        limit=get_settings().settings_rate_limit_per_minute,
        stage="settings:keys:patch",
    )
    try:
        updated = update_pool_key(
            user_id,
            key_id,
            enabled=payload.enabled,
            label=payload.label,
        )
    except ValueError as exc:
        safe_msg = redact_secrets(str(exc))
        raise ReviewPipelineException(
            make_error("SECRET_VALIDATION_ERROR", stage="settings:keys:patch", summary=safe_msg, root_cause=safe_msg),
            status_code=400,
        ) from exc
    if not updated:
        raise ReviewPipelineException(
            make_error(
                "SECRET_VALIDATION_ERROR",
                stage="settings:keys:patch",
                summary="Key not found.",
                root_cause="No Groq API key with that ID exists for your account.",
            ),
            status_code=404,
        )
    return updated


@router.delete("/keys/{key_id}")
def remove_pool_key(
    key_id: str,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Delete a user-owned Groq pool key."""
    check_rate_limit(
        scope="settings:delete",
        identity=user_id,
        limit=get_settings().settings_rate_limit_per_minute,
        stage="settings:keys:delete",
    )
    try:
        deleted = delete_pool_key(user_id, key_id)
    except ValueError as exc:
        raise ReviewPipelineException(
            make_error("SECRET_VALIDATION_ERROR", stage="settings:keys:delete", summary=redact_secrets(str(exc))),
            status_code=400,
        ) from exc
    if not deleted:
        raise ReviewPipelineException(
            make_error(
                "SECRET_VALIDATION_ERROR",
                stage="settings:keys:delete",
                summary="Key not found.",
                root_cause="No Groq API key with that ID exists for your account.",
            ),
            status_code=404,
        )
    return {"id": key_id, "deleted": True}


@router.post("/keys/{key_id}/test")
def test_pool_key(
    key_id: str,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Validate a pooled Groq key with a tiny read-only API call; updates active/invalid status."""
    check_rate_limit(
        scope="settings:keys:test",
        identity=user_id,
        limit=get_settings().settings_test_rate_limit_per_minute,
        stage="settings:keys:test",
        summary="Too many key test requests. Please wait a minute.",
    )
    try:
        clean_id = assert_plain_str(key_id, "key_id")
    except ValueError as exc:
        raise ReviewPipelineException(
            make_error("SECRET_VALIDATION_ERROR", stage="settings:keys:test", summary=redact_secrets(str(exc))),
            status_code=400,
        ) from exc

    try:
        value = decrypt_pool_key(user_id, clean_id)
    except RuntimeError:
        return {"id": clean_id, "valid": False, "status": "invalid", "detail": "Unable to decrypt saved key."}

    if not value:
        raise ReviewPipelineException(
            make_error(
                "SECRET_VALIDATION_ERROR",
                stage="settings:keys:test",
                summary="Key not found.",
                root_cause="No Groq API key with that ID exists for your account.",
            ),
            status_code=404,
        )

    try:
        resp = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {value}"},
            timeout=10.0,
        )
        if resp.status_code == 200:
            mark_pool_key_status(user_id, clean_id, "active", tested=True)
            get_shared_llm_router().clear_key_invalid(clean_id)
            return {"id": clean_id, "valid": True, "status": "active", "detail": "Groq API key is valid."}
        if resp.status_code in (401, 403):
            mark_pool_key_status(user_id, clean_id, "invalid", tested=True)
            return {
                "id": clean_id,
                "valid": False,
                "status": "invalid",
                "detail": f"Groq rejected key (HTTP {resp.status_code}).",
            }
        return {
            "id": clean_id,
            "valid": False,
            "status": "active",
            "detail": redact_secrets(f"Groq returned HTTP {resp.status_code}."),
        }
    except Exception:
        return {"id": clean_id, "valid": False, "status": "active", "detail": "Connection test failed (network error)."}
    finally:
        del value
