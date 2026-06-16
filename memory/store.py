import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "data" / "memory.db"


@dataclass
class Exchange:
    user_message: str
    assistant_message: str
    session_id: str
    timestamp: str


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS exchanges (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id      TEXT NOT NULL,
            user_message    TEXT NOT NULL,
            assistant_message TEXT NOT NULL,
            timestamp       TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS preferences (
            key         TEXT PRIMARY KEY,
            value       TEXT NOT NULL,
            updated_at  TEXT NOT NULL
        );
    """)
    conn.commit()
    return conn


def save_exchange(user_message: str, assistant_message: str, session_id: str) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO exchanges (session_id, user_message, assistant_message, timestamp) "
            "VALUES (?, ?, ?, ?)",
            (session_id, user_message, assistant_message, datetime.now(timezone.utc).isoformat()),
        )


def get_history(session_id: str, limit: int = 10) -> list[Exchange]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT user_message, assistant_message, session_id, timestamp "
            "FROM exchanges WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [Exchange(*row) for row in reversed(rows)]


def save_preference(key: str, value: str) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO preferences (key, value, updated_at) VALUES (?, ?, ?)",
            (key, value, datetime.now(timezone.utc).isoformat()),
        )


def get_preferences() -> dict[str, str]:
    with _connect() as conn:
        rows = conn.execute("SELECT key, value FROM preferences").fetchall()
    return dict(rows)
