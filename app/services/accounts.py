"""Local account management with SQLite storage."""
from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
from pathlib import Path
from typing import Optional

LOGIN_COOKIE = "edis_session"
SESSION_SECONDS = 7 * 24 * 60 * 60  # 7 days


class AccountStore:
    """SQLite-backed user account and session management."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None

    def initialize(self) -> None:
        """Create database tables if they don't exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            conn = self._get_conn()
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_owner ON sessions(owner);
                CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);
            """)
            conn.commit()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    @staticmethod
    def _hash_password(password: str) -> str:
        salt = secrets.token_hex(16)
        hashed = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100000)
        return f"{salt}:{hashed.hex()}"

    @staticmethod
    def _verify_password(password: str, stored_hash: str) -> bool:
        try:
            salt, hash_hex = stored_hash.split(":")
            hashed = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100000)
            return secrets.compare_digest(hashed.hex(), hash_hex)
        except (ValueError, AttributeError):
            return False

    def signup(self, username: str, password: str) -> Optional[str]:
        """Create a new account. Returns owner ID or None if username taken."""
        with self._lock:
            conn = self._get_conn()
            try:
                conn.execute(
                    "INSERT INTO accounts (username, password_hash) VALUES (?, ?)",
                    (username, self._hash_password(password)),
                )
                conn.commit()
                return username
            except sqlite3.IntegrityError:
                return None

    def verify(self, username: str, password: str) -> Optional[str]:
        """Verify credentials. Returns owner ID or None if invalid."""
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT password_hash FROM accounts WHERE username = ?", (username,)
            ).fetchone()
            if row and self._verify_password(password, row["password_hash"]):
                return username
            return None

    def start_session(self, owner: str, existing_token: Optional[str] = None) -> str:
        """Create or refresh a session. Returns session token."""
        with self._lock:
            conn = self._get_conn()
            # Clean up expired sessions
            conn.execute("DELETE FROM sessions WHERE expires_at < datetime('now')")
            # Invalidate existing token if provided
            if existing_token:
                conn.execute("DELETE FROM sessions WHERE token = ?", (existing_token,))
            # Create new session
            token = secrets.token_hex(16)
            conn.execute(
                "INSERT INTO sessions (token, owner, expires_at) VALUES (?, ?, datetime('now', '+7 days'))",
                (token, owner),
            )
            conn.commit()
            return token

    def session_owner(self, token: Optional[str]) -> Optional[str]:
        """Get the owner of a valid session, or None."""
        if not token:
            return None
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT owner FROM sessions WHERE token = ? AND expires_at > datetime('now')",
                (token,),
            ).fetchone()
            return row["owner"] if row else None

    def end_session(self, token: Optional[str]) -> None:
        """Invalidate a session token."""
        if not token:
            return
        with self._lock:
            conn = self._get_conn()
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()
