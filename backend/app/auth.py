"""Authentication router: Argon2 password hashing, httpOnly JWT cookies, and login rate limiting."""

from datetime import datetime, timedelta, timezone
import logging
import os
import re

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, VerificationError
from fastapi import APIRouter, Cookie, Depends, Request, Response
import jwt
from pydantic import BaseModel, Field, field_validator
from pymongo.errors import DuplicateKeyError

from app.config import get_settings
from app.db import assert_plain_str, get_users_collection
from app.errors import ReviewPipelineException, make_error
from app.rate_limit import check_rate_limit, get_real_client_ip

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

SESSION_COOKIE_NAME = "reviewbot_session"
_USER_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")
_hasher = PasswordHasher()
# Precomputed dummy hash so missing-user logins run Argon2 too (prevents timing enumeration)
_DUMMY_PASSWORD_HASH = _hasher.hash("dummy-timing-equalization-password")


def _create_session_token(user_id: str) -> tuple[str, int]:
    settings = get_settings()
    ttl_seconds = max(60, settings.jwt_expire_minutes * 60)
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=ttl_seconds)).timestamp()),
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm="HS256")
    return token, ttl_seconds


def _set_session_cookie(response: Response, token: str, max_age: int) -> None:
    settings = get_settings()
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=max_age,
        httponly=True,
        secure=settings.cookie_secure,
        samesite=settings.cookie_samesite,
        path="/",
    )


def _invalid_credentials() -> ReviewPipelineException:
    return ReviewPipelineException(
        make_error(
            "INVALID_CREDENTIALS",
            stage="auth:login",
            summary="Invalid credentials",
            root_cause="Invalid credentials",
            suggested_fix="Verify your user ID and password and try again.",
        ),
        status_code=401,
    )


class RegisterRequest(BaseModel):
    user_id: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("user_id")
    @classmethod
    def _validate_user_id(cls, value: str) -> str:
        clean = assert_plain_str(value, "user_id")
        if not _USER_ID_RE.match(clean):
            raise ValueError("User ID must be 3-64 characters (letters, digits, _, ., -).")
        return clean


class LoginRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("user_id")
    @classmethod
    def _validate_user_id(cls, value: str) -> str:
        return assert_plain_str(value, "user_id")


def get_current_user(
    session_token: str | None = Cookie(default=None, alias=SESSION_COOKIE_NAME),
) -> str:
    """Validate httpOnly JWT session cookie and return the authenticated user_id."""
    if not session_token:
        raise ReviewPipelineException(
            make_error("API_UNAUTHORIZED", stage="auth"),
            status_code=401,
        )
    try:
        payload = jwt.decode(session_token, get_settings().jwt_secret, algorithms=["HS256"])
        sub = payload.get("sub")
        user_id = assert_plain_str(sub, "user_id")
    except Exception as exc:
        raise ReviewPipelineException(
            make_error("API_UNAUTHORIZED", stage="auth"),
            status_code=401,
        ) from exc
    return user_id


@router.post("/register", status_code=201)
def register(payload: RegisterRequest, request: Request, response: Response) -> dict:
    """Register a new user with an Argon2-hashed password and start an httpOnly session."""
    check_rate_limit(
        scope="auth:register",
        identity=get_real_client_ip(request),
        limit=get_settings().register_rate_limit_per_minute,
        stage="auth:register",
        summary="Too many registration attempts. Please wait a minute.",
    )
    users = get_users_collection()
    password_hash = _hasher.hash(payload.password)
    now = datetime.now(timezone.utc)
    try:
        users.insert_one(
            {
                "user_id": payload.user_id,
                "password_hash": password_hash,
                "created_at": now,
            }
        )
    except DuplicateKeyError as exc:
        raise ReviewPipelineException(
            make_error(
                "INVALID_CREDENTIALS",
                stage="auth:register",
                summary="User ID is already taken.",
                root_cause="An account with this user ID already exists.",
                suggested_fix="Choose a different user ID or sign in instead.",
                retryable=False,
            ),
            status_code=409,
        ) from exc

    token, ttl = _create_session_token(payload.user_id)
    _set_session_cookie(response, token, ttl)
    logger.info("Registered user_id=%s", payload.user_id)
    return {"user_id": payload.user_id, "created_at": now.isoformat()}


@router.post("/login")
def login(payload: LoginRequest, request: Request, response: Response) -> dict:
    """Authenticate a user and issue a short-lived httpOnly JWT cookie."""
    check_rate_limit(
        scope="auth:login",
        identity=get_real_client_ip(request),
        limit=get_settings().login_rate_limit_per_minute,
        stage="auth:login",
        summary="Too many login attempts. Please wait a minute.",
    )
    users = get_users_collection()
    user = users.find_one({"user_id": payload.user_id})
    if not user:
        try:
            _hasher.verify(_DUMMY_PASSWORD_HASH, payload.password)
        except (VerifyMismatchError, VerificationError):
            pass
        raise _invalid_credentials()

    try:
        _hasher.verify(user["password_hash"], payload.password)
    except (VerifyMismatchError, VerificationError, KeyError) as exc:
        raise _invalid_credentials() from exc

    # Rehash transparently if Argon2 parameters improved
    if _hasher.check_needs_rehash(user["password_hash"]):
        users.update_one(
            {"user_id": payload.user_id},
            {"$set": {"password_hash": _hasher.hash(payload.password)}},
        )

    token, ttl = _create_session_token(payload.user_id)
    _set_session_cookie(response, token, ttl)
    logger.info("User signed in user_id=%s", payload.user_id)
    return {"user_id": payload.user_id}


@router.post("/logout")
def logout(response: Response) -> dict:
    """Clear the httpOnly session cookie (never touches saved secrets in MongoDB)."""
    settings = get_settings()
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        httponly=True,
        secure=settings.cookie_secure,
        samesite=settings.cookie_samesite,
        path="/",
    )
    return {"status": "logged_out"}


@router.post("/demo")
def demo_login(request: Request, response: Response) -> dict:
    """Optional one-click 'Try It' login backed strictly by server env DEMO_USER_ID / DEMO_PASSWORD."""
    check_rate_limit(
        scope="auth:demo",
        identity=get_real_client_ip(request),
        limit=get_settings().login_rate_limit_per_minute,
        stage="auth:demo",
        summary="Too many demo login attempts. Please wait a minute.",
    )
    demo_uid = os.getenv("DEMO_USER_ID", "").strip()
    demo_pwd = os.getenv("DEMO_PASSWORD", "")
    if not demo_uid or len(demo_pwd) < 8 or not _USER_ID_RE.match(demo_uid):
        raise ReviewPipelineException(
            make_error(
                "API_UNAUTHORIZED",
                stage="auth:demo",
                summary="Demo account is not configured on this server.",
                root_cause="DEMO_USER_ID and DEMO_PASSWORD (min 8 chars) are not set in backend/.env.",
                suggested_fix="Set DEMO_USER_ID and DEMO_PASSWORD in backend/.env (use a dedicated password, never an API key) and restart FastAPI, or register an account.",
            ),
            status_code=404,
        )

    users = get_users_collection()
    user = users.find_one({"user_id": demo_uid})
    if not user:
        now = datetime.now(timezone.utc)
        try:
            users.insert_one(
                {
                    "user_id": demo_uid,
                    "password_hash": _hasher.hash(demo_pwd),
                    "created_at": now,
                }
            )
        except DuplicateKeyError:
            user = users.find_one({"user_id": demo_uid})
    if user:
        try:
            _hasher.verify(user["password_hash"], demo_pwd)
        except (VerifyMismatchError, VerificationError, KeyError) as exc:
            raise _invalid_credentials() from exc

    token, ttl = _create_session_token(demo_uid)
    _set_session_cookie(response, token, ttl)
    logger.info("Demo login user_id=%s", demo_uid)
    return {"user_id": demo_uid, "demo": True}


@router.get("/me")
def me(user_id: str = Depends(get_current_user)) -> dict:
    """Return the currently logged-in user's ID and creation timestamp; reject deleted users."""
    user = get_users_collection().find_one({"user_id": user_id}, {"password_hash": 0})
    if not user:
        raise ReviewPipelineException(
            make_error("API_UNAUTHORIZED", stage="auth"),
            status_code=401,
        )
    created_at = user.get("created_at")
    return {
        "user_id": user_id,
        "created_at": created_at.isoformat() if created_at else None,
    }
