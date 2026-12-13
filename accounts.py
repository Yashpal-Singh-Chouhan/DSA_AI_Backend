"""Accounts: email + password sign-up/login, revocable sessions, and per-user saved progress."""

import base64
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
import uuid

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field

import db

router = APIRouter()

SESSION_DAYS = 30
MAX_STATE_BYTES = 2_000_000
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# scrypt parameters (stdlib, no extra dependency). ~50ms per hash.
N, R, P = 2**14, 8, 1


def now_ms() -> int:
    return int(time.time() * 1000)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=N, r=R, p=P, dklen=32)
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${N}${R}${P}${b64(salt)}${b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, digest = stored.split("$")
        expected = base64.b64decode(digest)
        got = hashlib.scrypt(
            password.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=len(expected)
        )
        return hmac.compare_digest(got, expected)
    except Exception:
        return False


_DUMMY_HASH = hash_password(secrets.token_hex(8))  # equalises timing for unknown emails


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


# ---------- Sessions ----------

def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _new_session(user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    t = now_ms()
    db.query(
        "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
        (_token_hash(token), user_id, t, t + SESSION_DAYS * 86_400_000),
    )
    return token


def _require_enabled() -> None:
    if not db.ACCOUNTS_ENABLED:
        raise HTTPException(503, "Accounts aren't set up on this server yet. Your progress is saved in this browser.")


def _bearer(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Please log in.")
    return authorization[7:].strip()


def current_user(authorization: str | None = Header(default=None)) -> dict:
    _require_enabled()
    row = db.one(
        "SELECT u.id, u.email, u.name, s.expires_at FROM sessions s JOIN users u ON u.id = s.user_id "
        "WHERE s.token_hash = ?",
        (_token_hash(_bearer(authorization)),),
    )
    if not row or row["expires_at"] < now_ms():
        raise HTTPException(401, "Your session has expired. Please log in again.")
    return {"id": row["id"], "email": row["email"], "name": row["name"]}


def _public(user: dict) -> dict:
    return {"id": user["id"], "email": user["email"], "name": user["name"]}


# ---------- Endpoints ----------

class SignupRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    email: str = Field(max_length=200)
    password: str = Field(min_length=8, max_length=200)


class LoginRequest(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


class PasswordConfirm(BaseModel):
    password: str = Field(max_length=200)


@router.get("/auth/config")
def auth_config():
    return {"accountsEnabled": db.ACCOUNTS_ENABLED}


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
    db.query(
        "INSERT INTO users (id, email, name, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
        (user["id"], email, user["name"], hash_password(data.password), now_ms()),
    )
    return {"token": _new_session(user["id"]), "user": user}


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
    return {"token": _new_session(row["id"]), "user": _public(row)}


@router.post("/auth/logout")
def logout(authorization: str | None = Header(default=None)):
    _require_enabled()
    db.query("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(_bearer(authorization)),))
    return {"ok": True}


@router.get("/auth/me")
def me(user: dict = Depends(current_user)):
    return {"user": user}


@router.post("/auth/delete-account")
def delete_account(data: PasswordConfirm, user: dict = Depends(current_user)):
    row = db.one("SELECT password_hash FROM users WHERE id = ?", (user["id"],))
    if not row or not verify_password(data.password, row["password_hash"]):
        raise HTTPException(401, "Wrong password.")
    # Explicit deletes so it also works where foreign-key cascades are off.
    db.query("DELETE FROM user_state WHERE user_id = ?", (user["id"],))
    db.query("DELETE FROM sessions WHERE user_id = ?", (user["id"],))
    db.query("DELETE FROM users WHERE id = ?", (user["id"],))
    return {"ok": True}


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
    t = now_ms()
    db.query(
        "INSERT INTO user_state (user_id, data, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT (user_id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
        (user["id"], raw, t),
    )
    return {"updatedAt": t}
