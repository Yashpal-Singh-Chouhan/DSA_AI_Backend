"""Tiny storage layer: Postgres in production (DATABASE_URL), SQLite file for local development.

Render's free disk is wiped on every restart, so accounts are only enabled there when a real
database is configured. Without one the app still works in guest mode (progress in the browser).
"""

import os
import sqlite3
from pathlib import Path

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
IS_POSTGRES = DATABASE_URL.startswith(("postgres://", "postgresql://"))
ON_RENDER = bool(os.getenv("RENDER"))
SQLITE_PATH = Path(os.getenv("SQLITE_PATH", Path(__file__).with_name("dsa_ai.db")))

# Never keep accounts on an ephemeral disk in production: users would silently lose them.
ACCOUNTS_ENABLED = IS_POSTGRES or not ON_RENDER or os.getenv("ALLOW_SQLITE_IN_PRODUCTION") == "1"

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        email TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        recovery_hash TEXT,
        created_at BIGINT NOT NULL
    )""",
    # One row per refresh token (rotated on every use). Access tokens are stateless JWTs.
    """CREATE TABLE IF NOT EXISTS sessions (
        token_hash TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        created_at BIGINT NOT NULL,
        expires_at BIGINT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS sessions_user ON sessions(user_id)",
    """CREATE TABLE IF NOT EXISTS password_resets (
        token_hash TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        expires_at BIGINT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS user_state (
        user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
        data TEXT NOT NULL,
        updated_at BIGINT NOT NULL
    )""",
]


MIGRATIONS = ["ALTER TABLE users ADD COLUMN recovery_hash TEXT"]


def _connect():
    if IS_POSTGRES:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(DATABASE_URL, row_factory=dict_row, autocommit=True, connect_timeout=10)
    conn = sqlite3.connect(SQLITE_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _sql(query: str) -> str:
    # Code is written with "?" placeholders; psycopg wants "%s".
    return query.replace("?", "%s") if IS_POSTGRES else query


def query(sql: str, params: tuple = ()) -> list[dict]:
    conn = _connect()
    try:
        cur = conn.execute(_sql(sql), params)
        rows = cur.fetchall() if cur.description else []
        if not IS_POSTGRES:
            conn.commit()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def one(sql: str, params: tuple = ()) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


def init() -> None:
    if not ACCOUNTS_ENABLED:
        print("[db] accounts disabled: set DATABASE_URL to a Postgres database to enable them")
        return
    for statement in SCHEMA:
        query(statement)
    for column in MIGRATIONS:  # columns added after the first release
        try:
            query(column)
        except Exception:
            pass  # already exists
    print(f"[db] accounts enabled ({'postgres' if IS_POSTGRES else f'sqlite at {SQLITE_PATH}'})")
