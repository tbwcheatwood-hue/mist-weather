"""SQLite storage for MIST settings, favorites and cache metadata.

Only small JSON records live here. Radar arrays and large files stay on disk
outside SQLite. The database path is ``$MIST_HOME/mist.db`` and defaults to
``~/.local/share/mist-weather/mist.db``.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..contracts import Place
from ..util import parse_time, utcnow


def default_data_dir() -> Path:
    override = os.environ.get("MIST_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".local" / "share" / "mist-weather"


@dataclass
class CacheEntry:
    key: str
    kind: str
    fetched_at: datetime
    payload: Any
    url: str = ""
    stored_bytes: int = 0


class MistCache:
    """Thread-safe SQLite store. A connection is opened per operation."""

    def __init__(self, path: str | Path | None = None, *, home: str | Path | None = None):
        if path is None:
            base = Path(home).expanduser() if home is not None else default_data_dir()
            base.mkdir(parents=True, exist_ok=True)
            path = base / "mist.db"
        else:
            path = Path(path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
        self.path = Path(path)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 15000")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            try:
                conn.execute("PRAGMA journal_mode = WAL")
            except sqlite3.DatabaseError:
                pass
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_cache_kind ON cache(kind);
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS favorites (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    region TEXT NOT NULL DEFAULT '',
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    timezone TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    # ---- cache ---------------------------------------------------------
    def get_cache(self, key: str, kind: str | None = None) -> CacheEntry | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT key, kind, fetched_at, payload, url FROM cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        if kind is not None and row["kind"] != kind:
            return None
        fetched_at = parse_time(row["fetched_at"]) or utcnow()
        try:
            payload = json.loads(row["payload"])
        except (TypeError, ValueError):
            return None
        return CacheEntry(
            key=row["key"],
            kind=row["kind"],
            fetched_at=fetched_at,
            payload=payload,
            url=row["url"] or "",
            stored_bytes=len(row["payload"].encode("utf-8")),
        )

    def put_cache(
        self,
        key: str,
        kind: str,
        payload: Any,
        fetched_at: datetime | None = None,
        url: str = "",
    ) -> None:
        stamp = (fetched_at or utcnow()).isoformat()
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO cache(key, kind, fetched_at, payload, url) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET kind=excluded.kind, fetched_at=excluded.fetched_at, "
                "payload=excluded.payload, url=excluded.url",
                (key, kind, stamp, text, url or ""),
            )

    def delete_cache(self, key: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM cache WHERE key = ?", (key,))

    def clear_cache(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM cache")

    def cache_stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT kind, COUNT(*) AS n, COALESCE(SUM(LENGTH(payload)), 0) AS bytes FROM cache GROUP BY kind"
            ).fetchall()
            total = conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(LENGTH(payload)), 0) AS bytes FROM cache"
            ).fetchone()
        return {
            "entries": int(total["n"]),
            "bytes": int(total["bytes"]),
            "kinds": {r["kind"]: {"entries": int(r["n"]), "bytes": int(r["bytes"])} for r in rows},
        }

    def prune_cache(self, kind: str, *, keep: int = 32) -> int:
        """Keep the newest ``keep`` records of one kind. Returns rows removed."""
        keep = max(0, int(keep))
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM cache WHERE kind = ? AND key NOT IN ("
                "SELECT key FROM cache WHERE kind = ? ORDER BY fetched_at DESC LIMIT ?)",
                (kind, kind, keep),
            )
            return int(cur.rowcount or 0)

    # ---- settings ------------------------------------------------------
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except (TypeError, ValueError):
            return default

    def set_setting(self, key: str, value: Any) -> None:
        text = json.dumps(value, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO settings(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, text),
            )

    def all_settings(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
        result: dict[str, Any] = {}
        for row in rows:
            try:
                result[row["key"]] = json.loads(row["value"])
            except (TypeError, ValueError):
                continue
        return result

    # ---- favorites -----------------------------------------------------
    def list_favorites(self) -> list[Place]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, region, lat, lon, timezone FROM favorites ORDER BY created_at, name"
            ).fetchall()
        return [
            Place(
                id=row["id"], name=row["name"], region=row["region"],
                lat=float(row["lat"]), lon=float(row["lon"]), timezone=row["timezone"],
            )
            for row in rows
        ]

    def add_favorite(self, place: Place) -> None:
        if place.sample:
            raise ValueError("A sample place cannot be saved as a real favorite.")
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO favorites(id, name, region, lat, lon, timezone, created_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET name=excluded.name, region=excluded.region, lat=excluded.lat, "
                "lon=excluded.lon, timezone=excluded.timezone",
                (place.id, place.name, place.region, place.lat, place.lon, place.timezone, utcnow().isoformat()),
            )

    def remove_favorite(self, place_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM favorites WHERE id = ?", (place_id,))
