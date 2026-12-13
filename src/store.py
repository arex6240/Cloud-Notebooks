"""Local session and aggregate performance history; no chat content is stored here."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_SETTINGS = {
    "provider": "kaggle",
    "weekly_budget_hours": 30.0,
    "warning_percent": 80,
    "block_at_budget": True,
    "stop_at_budget": False,
    "idle_seconds": 900,
    "max_session_seconds": 7200,
}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def parse_time(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)


class SessionStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY, started_at TEXT NOT NULL, ended_at TEXT,
                    status TEXT NOT NULL, boot_seconds REAL, stop_confirmed INTEGER NOT NULL DEFAULT 0
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_open_session ON sessions ((1)) WHERE ended_at IS NULL;
                CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY, started_at TEXT NOT NULL, duration_seconds REAL NOT NULL,
                    first_token_seconds REAL, output_tokens INTEGER, outcome TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS leases (name TEXT PRIMARY KEY, owner TEXT NOT NULL, expires_at REAL NOT NULL);
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def settings(self) -> dict[str, Any]:
        with self._lock, self._connect() as db:
            saved = {row["key"]: json.loads(row["value"]) for row in db.execute("SELECT * FROM settings")}
        return {**DEFAULT_SETTINGS, **saved}

    def save_settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        with self._lock, self._connect() as db:
            db.executemany("INSERT OR REPLACE INTO settings(key,value) VALUES (?,?)",
                           [(key, json.dumps(value)) for key, value in settings.items() if key in DEFAULT_SETTINGS])
        return self.settings()

    def acquire_start_lease(self, owner: str, now: float, ttl: float = 1200) -> bool:
        with self._lock, self._connect() as db:
            db.execute("DELETE FROM leases WHERE name='start' AND expires_at < ?", (now,))
            cursor = db.execute("INSERT OR IGNORE INTO leases(name,owner,expires_at) VALUES ('start',?,?)",
                                (owner, now + ttl))
            return cursor.rowcount == 1

    def release_start_lease(self, owner: str) -> None:
        with self._lock, self._connect() as db:
            db.execute("DELETE FROM leases WHERE name='start' AND owner=?", (owner,))

    def active_session(self) -> dict[str, Any] | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE ended_at IS NULL ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    def begin_session(self, started_at: str | None = None) -> int:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT id FROM sessions WHERE ended_at IS NULL ORDER BY id DESC LIMIT 1").fetchone()
            if row:
                return int(row["id"])
            try:
                cur = db.execute("INSERT INTO sessions(started_at,status) VALUES (?,?)", (started_at or now_utc().isoformat(), "starting"))
                return int(cur.lastrowid)
            except sqlite3.IntegrityError:
                row = db.execute("SELECT id FROM sessions WHERE ended_at IS NULL LIMIT 1").fetchone()
                if row:
                    return int(row["id"])
                raise

    def update_session(self, session_id: int, status: str, *, boot_seconds: float | None = None,
                       ended: bool = False, confirmed: bool = False) -> None:
        with self._lock, self._connect() as db:
            db.execute("UPDATE sessions SET status=?, boot_seconds=COALESCE(?,boot_seconds), "
                       "ended_at=CASE WHEN ? THEN ? ELSE ended_at END, stop_confirmed=? WHERE id=?",
                       (status, boot_seconds, ended, now_utc().isoformat(), int(confirmed), session_id))

    def app_hours(self) -> float:
        """Approximate local elapsed time over a rolling seven days, including unconfirmed sessions."""
        now = now_utc()
        cutoff = now - timedelta(days=7)
        with self._lock, self._connect() as db:
            rows = db.execute("SELECT started_at, ended_at FROM sessions").fetchall()
        seconds = 0.0
        for row in rows:
            try:
                start = max(parse_time(row["started_at"]), cutoff)
                end = min(parse_time(row["ended_at"]) if row["ended_at"] else now, now)
                seconds += max(0.0, (end - start).total_seconds())
            except (TypeError, ValueError):
                continue
        return seconds / 3600

    def record_request(self, started_at: str, duration: float, first_token: float | None,
                       output_tokens: int | None, outcome: str) -> None:
        with self._lock, self._connect() as db:
            db.execute("INSERT INTO requests(started_at,duration_seconds,first_token_seconds,output_tokens,outcome) "
                       "VALUES (?,?,?,?,?)", (started_at, duration, first_token, output_tokens, outcome))

    def dashboard(self) -> dict[str, Any]:
        with self._lock, self._connect() as db:
            summary = db.execute("SELECT COUNT(*) AS requests, "
                                 "SUM(CASE WHEN outcome='success' THEN 1 ELSE 0 END) AS successes, "
                                 "AVG(duration_seconds) AS avg_duration_seconds, "
                                 "AVG(first_token_seconds) AS avg_first_token_seconds FROM requests").fetchone()
            recent = [dict(row) for row in db.execute("SELECT * FROM requests ORDER BY id DESC LIMIT 10")]
            sessions = [dict(row) for row in db.execute("SELECT * FROM sessions ORDER BY id DESC LIMIT 5")]
        summary_dict = dict(summary)
        summary_dict["successes"] = summary_dict["successes"] or 0
        summary_dict["failures"] = summary_dict["requests"] - summary_dict["successes"]
        return {"summary": summary_dict, "recent_requests": recent, "recent_sessions": sessions,
                "app_hours_7d": self.app_hours()}
