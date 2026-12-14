"""Accounts: sign-up/login with JWT access tokens + rotating refresh tokens, password reset
(by email link or recovery code), and per-user saved progress.

Tokens
  * access token: a signed JWT (HS256, 15 minutes). Sent as `Authorization: Bearer <jwt>`.
    Verified without a database lookup.
  * refresh token: an opaque random string, stored only as a SHA-256 hash (table `sessions`),
    valid 30 days and ROTATED on every use. Logout, password reset and account deletion delete
    refresh tokens, so access ends within at most 15 minutes.
"""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
import uuid

import jwt
from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field

import db
import mailer

router = APIRouter()

ACCESS_TTL = 15 * 60  # seconds
REFRESH_DAYS = 30
RESET_TTL_MS = 30 * 60 * 1000
MAX_STATE_BYTES = 2_000_000
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
ISSUER = "dsa-ai-coach"

JWT_SECRET = os.getenv("JWT_SECRET", "")
if len(JWT_SECRET) < 32:
    # Without a configured secret, access tokens die on restart; clients silently refresh.
    if JWT_SECRET:
        print("[auth] JWT_SECRET is too short (need 32+ chars); using a random one")
    elif db.ACCOUNTS_ENABLED:
        print("[auth] JWT_SECRET not set; using a random secret (set it on the server for stable tokens)")
    JWT_SECRET = secrets.token_urlsafe(48)

# scrypt parameters (stdlib, no extra dependency). ~50ms per hash.
N, R, P = 2**14, 8, 1


def now_ms() -> int:
    return int(time.time() * 1000)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=N, r=R, p=P, dklen=32)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${N}${R}${P}${b64(salt)}${b64(digest)}"


def verify_password(password: str, stored: str | None) -> bool:
    try:
        _, n, r, p, salt, digest = (stored or "").split("$")
        expected = base64.b64decode(digest)
        got = hashlib.scrypt(
            password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=len(expected)
        )
        return hmac.compare_digest(got, expected)
    except Exception:
        return False


_DUMMY_HASH = hash_password(secrets.token_hex(8))  # equalises timing for unknown emails

# Recovery codes: 16 chars from an alphabet without look-alikes (0/O, 1/I/L), shown as XXXX-XXXX-XXXX-XXXX.
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"


def new_recovery_code() -> str:
    raw = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(16))
    return "-".join(raw[i : i + 4] for i in range(0, 16, 4))


def _normalise_code(code: str) -> str:
    raw = re.sub(r"[^A-Z0-9]", "", code.upper())
    return "-".join(raw[i : i + 4] for i in range(0, len(raw), 4))


# ---------- Brute-force protection (per process, good enough for one instance) ----------

_failures: dict[str, list[float]] = {}
_lock = threading.Lock()
WINDOW, MAX_PER_EMAIL, MAX_PER_IP = 15 * 60, 8, 30


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "?")


def _too_many(keys: list[tuple[str, int]]) -> bool:
    cutoff = time.time() - WINDOW
    with _lock:
        for key, limit in keys:
            recent = [t for t in _failures.get(key, []) if t > cutoff]
            _failures[key] = recent
            if len(recent) >= limit:
                return True
    return False


def _record_failure(keys: list[str]) -> None:
    with _lock:
        for key in keys:
            _failures.setdefault(key, []).append(time.time())


# ---------- Tokens ----------

def _sha256(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _access_token(user: dict) -> str:
    now = int(time.time())
    claims = {
        "sub": user["id"],
        "email": user["email"],
        "name": user["name"],
        "type": "access",
        "iss": ISSUER,
        "iat": now,
        "exp": now + ACCESS_TTL,
        "jti": secrets.token_hex(8),
    }
    return jwt.encode(claims, JWT_SECRET, algorithm="HS256")


def _issue_tokens(user: dict) -> dict:
    refresh = secrets.token_urlsafe(32)
    t = now_ms()
    db.query(
        "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
        (_sha256(refresh), user["id"], t, t + REFRESH_DAYS * 86_400_000),
    )
    return {
        "accessToken": _access_token(user),
        "refreshToken": refresh,
        "expiresIn": ACCESS_TTL,
        "user": _public(user),
    }


def _require_enabled() -> None:
    if not db.ACCOUNTS_ENABLED:
        raise HTTPException(503, "Accounts aren't set up on this server yet. Your progress is saved in this browser.")


def current_user(authorization: str | None = Header(default=None)) -> dict:
    _require_enabled()
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Please log in.")
    try:
        claims = jwt.decode(
            authorization[7:].strip(),
            JWT_SECRET,
            algorithms=["HS256"],  # pinned: never trust the token's own "alg"
            issuer=ISSUER,
            options={"require": ["exp", "iat", "sub", "iss"]},
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "token_expired")
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid session. Please log in again.")
    if claims.get("type") != "access":
        raise HTTPException(401, "Invalid session. Please log in again.")
    return {"id": claims["sub"], "email": claims.get("email", ""), "name": claims.get("name", "")}


def _public(user: dict) -> dict:
    return {"id": user["id"], "email": user["email"], "name": user["name"]}


def _revoke_all(user_id: str) -> None:
    db.query("DELETE FROM sessions WHERE user_id = ?", (user_id,))
    db.query("DELETE FROM password_resets WHERE user_id = ?", (user_id,))


# ---------- Sign up / log in / tokens ----------

class SignupRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    email: str = Field(max_length=200)
    password: str = Field(min_length=8, max_length=200)


class LoginRequest(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


class RefreshRequest(BaseModel):
    refreshToken: str = Field(max_length=200)


class PasswordConfirm(BaseModel):
    password: str = Field(max_length=200)


@router.get("/auth/config")
def auth_config():
    return {"accountsEnabled": db.ACCOUNTS_ENABLED, "emailResetEnabled": db.ACCOUNTS_ENABLED and mailer.ENABLED}


@router.post("/auth/signup")
def signup(data: SignupRequest, request: Request):
    _require_enabled()
    email = data.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(400, "Please enter a valid email address.")
    if _too_many([(f"ip:{_client_ip(request)}", MAX_PER_IP)]):
        raise HTTPException(429, "Too many attempts. Please wait a few minutes.")
    if db.one("SELECT id FROM users WHERE email = ?", (email,)):
        _record_failure([f"ip:{_client_ip(request)}"])
        raise HTTPException(409, "An account with this email already exists. Try logging in.")
    user = {"id": uuid.uuid4().hex, "email": email, "name": data.name.strip()}
    code = new_recovery_code()
    db.query(
        "INSERT INTO users (id, email, name, password_hash, recovery_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (user["id"], email, user["name"], hash_password(data.password), hash_password(code), now_ms()),
    )
    # The recovery code is shown exactly once: only its hash is stored.
    return {**_issue_tokens(user), "recoveryCode": code}


@router.post("/auth/login")
def login(data: LoginRequest, request: Request):
    _require_enabled()
    email = data.email.strip().lower()
    ip = _client_ip(request)
    if _too_many([(f"email:{email}", MAX_PER_EMAIL), (f"ip:{ip}", MAX_PER_IP)]):
        raise HTTPException(429, "Too many failed attempts. Please wait 15 minutes and try again.")
    row = db.one("SELECT id, email, name, password_hash FROM users WHERE email = ?", (email,))
    if not verify_password(data.password, row["password_hash"] if row else _DUMMY_HASH) or not row:
        _record_failure([f"email:{email}", f"ip:{ip}"])
        raise HTTPException(401, "Wrong email or password.")
    db.query("DELETE FROM sessions WHERE user_id = ? AND expires_at < ?", (row["id"], now_ms()))
    return _issue_tokens(row)


@router.post("/auth/refresh")
def refresh(data: RefreshRequest):
    """Swap a refresh token for a new access token AND a new refresh token (rotation)."""
    _require_enabled()
    h = _sha256(data.refreshToken)
    row = db.one(
        "SELECT u.id, u.email, u.name, s.expires_at FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token_hash = ?",
        (h,),
    )
    if not row:
        raise HTTPException(401, "Your session has ended. Please log in again.")
    db.query("DELETE FROM sessions WHERE token_hash = ?", (h,))  # single use
    if row["expires_at"] < now_ms():
        raise HTTPException(401, "Your session has expired. Please log in again.")
    return _issue_tokens(row)


@router.post("/auth/logout")
def logout(data: RefreshRequest):
    _require_enabled()
    db.query("DELETE FROM sessions WHERE token_hash = ?", (_sha256(data.refreshToken),))
    return {"ok": True}


@router.get("/auth/me")
def me(user: dict = Depends(current_user)):
    row = db.one("SELECT id, email, name FROM users WHERE id = ?", (user["id"],))
    if not row:
        raise HTTPException(401, "This account no longer exists.")
    return {"user": _public(row)}


@router.post("/auth/delete-account")
def delete_account(data: PasswordConfirm, user: dict = Depends(current_user)):
    row = db.one("SELECT password_hash FROM users WHERE id = ?", (user["id"],))
    if not row or not verify_password(data.password, row["password_hash"]):
        raise HTTPException(401, "Wrong password.")
    # Explicit deletes so it also works where foreign-key cascades are off.
    db.query("DELETE FROM user_state WHERE user_id = ?", (user["id"],))
    _revoke_all(user["id"])
    db.query("DELETE FROM users WHERE id = ?", (user["id"],))
    return {"ok": True}


# ---------- Forgot password ----------

class ForgotRequest(BaseModel):
    email: str = Field(max_length=200)


class ResetWithTokenRequest(BaseModel):
    token: str = Field(max_length=200)
    password: str = Field(min_length=8, max_length=200)


class ResetWithCodeRequest(BaseModel):
    email: str = Field(max_length=200)
    recoveryCode: str = Field(max_length=40)
    password: str = Field(min_length=8, max_length=200)


@router.post("/auth/forgot-password")
def forgot_password(data: ForgotRequest, request: Request, background: BackgroundTasks):
    """Email a single-use reset link. Always answers the same way, so it can't reveal who has an account."""
    _require_enabled()
    if not mailer.ENABLED:
        raise HTTPException(503, "Email reset isn't set up on this server. Use your recovery code instead.")
    email = data.email.strip().lower()
    ip = _client_ip(request)
    if _too_many([(f"reset:{email}", 3), (f"reset-ip:{ip}", 10)]):
        raise HTTPException(429, "Too many reset requests. Please wait 15 minutes.")
    _record_failure([f"reset:{email}", f"reset-ip:{ip}"])  # count every request toward the limit
    row = db.one("SELECT id, name, email FROM users WHERE email = ?", (email,))
    if row:
        token = secrets.token_urlsafe(32)
        db.query("DELETE FROM password_resets WHERE user_id = ?", (row["id"],))  # only the newest link works
        db.query(
            "INSERT INTO password_resets (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (_sha256(token), row["id"], now_ms() + RESET_TTL_MS),
        )
        background.add_task(mailer.send_password_reset, row["email"], row["name"], token)
    return {"ok": True, "message": "If an account exists for that email, a reset link is on its way. It works for 30 minutes."}


@router.post("/auth/reset-password")
def reset_password(data: ResetWithTokenRequest):
    _require_enabled()
    h = _sha256(data.token)
    row = db.one("SELECT user_id, expires_at FROM password_resets WHERE token_hash = ?", (h,))
    if not row or row["expires_at"] < now_ms():
        raise HTTPException(400, "This reset link is invalid or has expired. Please request a new one.")
    db.query("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(data.password), row["user_id"]))
    _revoke_all(row["user_id"])  # logs out every device, and uses up the link
    return {"ok": True}


@router.post("/auth/reset-with-recovery-code")
def reset_with_recovery_code(data: ResetWithCodeRequest, request: Request):
    _require_enabled()
    email = data.email.strip().lower()
    ip = _client_ip(request)
    if _too_many([(f"email:{email}", MAX_PER_EMAIL), (f"ip:{ip}", MAX_PER_IP)]):
        raise HTTPException(429, "Too many failed attempts. Please wait 15 minutes and try again.")
    row = db.one("SELECT id, recovery_hash FROM users WHERE email = ?", (email,))
    if not verify_password(_normalise_code(data.recoveryCode), row["recovery_hash"] if row else _DUMMY_HASH) or not row:
        _record_failure([f"email:{email}", f"ip:{ip}"])
        raise HTTPException(401, "That email and recovery code don't match.")
    code = new_recovery_code()  # a used code is replaced, never reusable
    db.query(
        "UPDATE users SET password_hash = ?, recovery_hash = ? WHERE id = ?",
        (hash_password(data.password), hash_password(code), row["id"]),
    )
    _revoke_all(row["id"])
    return {"ok": True, "recoveryCode": code}


@router.post("/auth/recovery-code")
def regenerate_recovery_code(data: PasswordConfirm, user: dict = Depends(current_user)):
    row = db.one("SELECT password_hash FROM users WHERE id = ?", (user["id"],))
    if not row or not verify_password(data.password, row["password_hash"]):
        raise HTTPException(401, "Wrong password.")
    code = new_recovery_code()
    db.query("UPDATE users SET recovery_hash = ? WHERE id = ?", (hash_password(code), user["id"]))
    return {"recoveryCode": code}


# ---------- Saved progress ----------

class StateBody(BaseModel):
    data: dict


@router.get("/state")
def get_state(user: dict = Depends(current_user)):
    row = db.one("SELECT data, updated_at FROM user_state WHERE user_id = ?", (user["id"],))
    if not row:
        return {"data": None, "updatedAt": None}
    return {"data": json.loads(row["data"]), "updatedAt": row["updated_at"]}


@router.put("/state")
def put_state(body: StateBody, user: dict = Depends(current_user)):
    raw = json.dumps(body.data, separators=(",", ":"))
    if len(raw.encode()) > MAX_STATE_BYTES:
        raise HTTPException(413, "Saved progress is too large.")
    if not db.one("SELECT id FROM users WHERE id = ?", (user["id"],)):
        raise HTTPException(401, "This account no longer exists.")
    t = now_ms()
    db.query(
        "INSERT INTO user_state (user_id, data, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT (user_id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
        (user["id"], raw, t),
    )
    return {"updatedAt": t}
