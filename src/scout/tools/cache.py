"""SQLite response cache & polite token-bucket rate limiter for jobs APIs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class RateLimiter:
    """Simple thread-safe minimum-interval rate limiter per API provider."""

    def __init__(self, min_interval_seconds: float = 0.6) -> None:
        self.min_interval = min_interval_seconds
        self._lock = threading.Lock()
        self._last_call: dict[str, float] = {}

    def wait(self, provider: str) -> None:
        with self._lock:
            now = time.monotonic()
            last = self._last_call.get(provider, 0.0)
            wait_for = self.min_interval - (now - last)
            if wait_for > 0:
                time.sleep(wait_for)
            self._last_call[provider] = time.monotonic()


class PersistentHTTPCache:
    """SQLite-backed TTL cache for jobs API responses to protect free-tier quotas."""

    def __init__(self, db_path: str | Path, ttl_hours: int = 168, enabled: bool = True) -> None:
        self.enabled = enabled
        self.ttl_seconds = max(60, ttl_hours * 3600)
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS http_cache (
                cache_key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_epoch REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    @staticmethod
    def make_key(provider: str, params: dict[str, Any]) -> str:
        normalized = json.dumps(params, sort_keys=True, default=str)
        digest = hashlib.sha256(f"{provider}:{normalized}".encode("utf-8")).hexdigest()
        return f"{provider}:{digest}"

    def get(self, provider: str, params: dict[str, Any]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        key = self.make_key(provider, params)
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json, created_epoch FROM http_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            payload_json, created_epoch = row
            if (time.time() - float(created_epoch)) > self.ttl_seconds:
                self._conn.execute("DELETE FROM http_cache WHERE cache_key = ?", (key,))
                self._conn.commit()
                return None
            return json.loads(payload_json)

    def set(self, provider: str, params: dict[str, Any], payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        key = self.make_key(provider, params)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO http_cache (cache_key, provider, payload_json, created_epoch)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key)
                DO UPDATE SET payload_json = excluded.payload_json, created_epoch = excluded.created_epoch
                """,
                (key, provider, json.dumps(payload, default=str), time.time()),
            )
            self._conn.commit()
