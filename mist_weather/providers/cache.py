"""SQLite storage for MIST settings, favorites and cache metadata.

Only small JSON records live here. Radar arrays and large files stay on disk
outside SQLite. The database path is ``$MIST_HOME/mist.db`` and defaults to
``~/.local/share/mist-weather/mist.db``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..contracts import Place
from ..util import parse_time, to_utc, utcnow


def default_data_dir() -> Path:
    override = os.environ.get("MIST_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".local" / "share" / "mist-weather"


def default_cache_dir() -> Path:
    override = os.environ.get("MIST_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "mist-weather"


@dataclass
class CacheEntry:
    key: str
    kind: str
    fetched_at: datetime
    payload: Any
    url: str = ""
    stored_bytes: int = 0


@dataclass
class CacheResult:
    """Result of a persistent HTTP/disk cache get with explicit staleness."""

    key: str
    url: str
    body: bytes | None
    fetched_at: datetime | None
    stale: bool = False
    from_cache: bool = False
    status: int = 0
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.body is not None

    @property
    def text(self) -> str:
        if self.body is None:
            return ""
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)


class MistCache:
    """Thread-safe SQLite store. A connection is opened per operation."""

    def __init__(self, path: str | Path | None = None, *, home: str | Path | None = None,
                 max_http_entries: int = 256, max_http_bytes: int = 64 * 1024 * 1024):
        if path is None:
            base = Path(home).expanduser() if home is not None else default_data_dir()
            base.mkdir(parents=True, exist_ok=True)
            path = base / "mist.db"
            if home is not None and not os.environ.get("MIST_CACHE_DIR"):
                cache_root = base / "cache"
            else:
                cache_root = default_cache_dir()
        else:
            path = Path(path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            cache_root = path.parent / "cache"
        self.path = Path(path)
        self._cache_root = Path(cache_root)
        self._lock = threading.RLock()
        self._max_http_entries = max(1, int(max_http_entries))
        self._max_http_bytes = max(1024, int(max_http_bytes))
        try:
            self._init_schema()
        except sqlite3.DatabaseError:
            # Recover from a truncated/corrupt database instead of failing boot.
            for suffix in ("", "-wal", "-shm"):
                source = Path(str(self.path) + suffix)
                if source.exists():
                    try:
                        os.replace(source, Path(str(self.path) + ".corrupt" + suffix))
                    except OSError:
                        pass
            self._init_schema()
        self._cache_root.mkdir(parents=True, exist_ok=True)

    def cache_dir(self) -> Path:
        return self._cache_root

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=15.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 15000")
        except Exception:
            conn.close()
            raise
        return conn

    @contextmanager
    def _connection(self):
        """Yield a connection, commit/rollback, and always close it."""
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connection() as conn:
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
                CREATE TABLE IF NOT EXISTS http_cache (
                    key TEXT PRIMARY KEY,
                    url TEXT NOT NULL DEFAULT '',
                    fetched_at TEXT NOT NULL,
                    etag TEXT NOT NULL DEFAULT '',
                    last_modified TEXT NOT NULL DEFAULT '',
                    status INTEGER NOT NULL DEFAULT 200,
                    content_type TEXT NOT NULL DEFAULT '',
                    body_file TEXT NOT NULL DEFAULT ''
                );
                """
            )

    # ---- cache ---------------------------------------------------------
    def get_cache(self, key: str, kind: str | None = None) -> CacheEntry | None:
        with self._lock, self._connection() as conn:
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
        with self._lock, self._connection() as conn:
            conn.execute(
                "INSERT INTO cache(key, kind, fetched_at, payload, url) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET kind=excluded.kind, fetched_at=excluded.fetched_at, "
                "payload=excluded.payload, url=excluded.url",
                (key, kind, stamp, text, url or ""),
            )

    def delete_cache(self, key: str) -> None:
        with self._lock, self._connection() as conn:
            conn.execute("DELETE FROM cache WHERE key = ?", (key,))

    def clear_cache(self) -> None:
        with self._lock, self._connection() as conn:
            conn.execute("DELETE FROM cache")
            conn.execute("DELETE FROM http_cache")
        http_dir = self._cache_root / "http"
        if http_dir.is_dir():
            shutil.rmtree(http_dir, ignore_errors=True)

    # ---- persistent HTTP/disk cache ------------------------------------
    def _http_body_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self._cache_root / "http" / f"{digest}.bin"

    def _http_row(self, key: str) -> sqlite3.Row | None:
        with self._lock, self._connection() as conn:
            return conn.execute("SELECT * FROM http_cache WHERE key = ?", (key,)).fetchone()

    def cached_get(
        self,
        key: str,
        url: str,
        *,
        ttl: float = 900.0,
        session: Any = None,
        offline: bool = False,
        headers: dict[str, str] | None = None,
        allow_stale: bool = True,
        now: datetime | None = None,
        timeout: float = 10.0,
        params: dict[str, Any] | None = None,
    ) -> CacheResult:
        """Conditional HTTP GET with disk body cache, TTL metadata and stale fallback.

        Online requests validate with ETag / If-Modified-Since. A 304 refreshes
        the stored fetch time. Offline mode and failed refreshes return the
        cached body with ``stale=True`` and the original fetch timestamp.
        """
        stamp = to_utc(now or utcnow())
        row = self._http_row(key)
        body: bytes | None = None
        if row is not None:
            body_path = Path(row["body_file"]) if row["body_file"] else self._http_body_path(key)
            if not body_path.is_absolute():
                body_path = self._cache_root / body_path
            try:
                if body_path.exists():
                    body = body_path.read_bytes()
            except OSError:
                body = None
        fetched_at = parse_time(row["fetched_at"]) if row is not None else None

        def _cached_result(*, stale: bool, from_cache: bool, status: int, error: str = "") -> CacheResult:
            return CacheResult(
                key=key, url=url, body=body, fetched_at=fetched_at, stale=stale,
                from_cache=from_cache, status=status, error=error,
            )

        if offline:
            if body is not None:
                return _cached_result(stale=True, from_cache=True, status=int(row["status"]) if row is not None else 200,
                                      error="Offline mode")
            return CacheResult(key=key, url=url, body=None, fetched_at=fetched_at, stale=True,
                               from_cache=False, status=0,
                               error="Offline mode and no cached copy is available")

        sess = session
        owns_session = sess is None
        if sess is None:
            import requests
            sess = requests.Session()
        req_headers: dict[str, str] = {"Accept": "*/*"}
        if headers:
            req_headers.update({str(k): str(v) for k, v in headers.items()})
        if row is not None and body is not None:
            if row["etag"]:
                req_headers.setdefault("If-None-Match", row["etag"])
            if row["last_modified"]:
                req_headers.setdefault("If-Modified-Since", row["last_modified"])

        error = ""
        try:
            response = sess.get(url, headers=req_headers, timeout=timeout, params=params)
            status = int(getattr(response, "status_code", 200))
            if status == 304 and body is not None and row is not None:
                with self._lock, self._connection() as conn:
                    conn.execute("UPDATE http_cache SET fetched_at = ? WHERE key = ?", (stamp.isoformat(), key))
                fetched_at = stamp
                return _cached_result(stale=False, from_cache=True, status=304)
            if 200 <= status < 300:
                raw = getattr(response, "content", None)
                if raw is None:
                    text = getattr(response, "text", None)
                    raw = text.encode("utf-8") if isinstance(text, str) else json.dumps(
                        response.json(), ensure_ascii=False
                    ).encode("utf-8")
                if not isinstance(raw, (bytes, bytearray)):
                    raw = str(raw).encode("utf-8")
                content_bytes = bytes(raw)
                resp_headers = getattr(response, "headers", None) or {}
                try:
                    etag = str(resp_headers.get("ETag") or resp_headers.get("etag") or "")
                    last_mod = str(resp_headers.get("Last-Modified") or resp_headers.get("last-modified") or "")
                    content_type = str(resp_headers.get("Content-Type") or resp_headers.get("content-type") or "")
                except Exception:
                    etag = last_mod = content_type = ""
                target = self._http_body_path(key)
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(content_bytes)
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.replace(tmp_name, target)
                except Exception:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
                    raise
                with self._lock, self._connection() as conn:
                    conn.execute(
                        "INSERT INTO http_cache(key, url, fetched_at, etag, last_modified, status, content_type, body_file) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET url=excluded.url, fetched_at=excluded.fetched_at, "
                        "etag=excluded.etag, last_modified=excluded.last_modified, status=excluded.status, "
                        "content_type=excluded.content_type, body_file=excluded.body_file",
                        (key, url, stamp.isoformat(), etag, last_mod, status, content_type, str(target)),
                    )
                body = content_bytes
                fetched_at = stamp
                self._prune_http_cache()
                return _cached_result(stale=False, from_cache=False, status=status)
            error = f"HTTP {status} from {url}"
        except Exception as exc:  # noqa: BLE001 - network and fake-session errors
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if owns_session:
                try:
                    sess.close()
                except Exception:
                    pass

        if body is not None and allow_stale:
            return _cached_result(stale=True, from_cache=True, status=int(row["status"]) if row is not None else 200,
                                  error=error)
        return CacheResult(key=key, url=url, body=None, fetched_at=fetched_at, stale=True,
                           from_cache=False, status=0, error=error)

    def _prune_http_cache(self) -> None:
        """Keep the HTTP body cache bounded by entry count and total bytes."""
        removed_paths: list[Path] = []
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT key, body_file FROM http_cache ORDER BY fetched_at DESC"
            ).fetchall()
            kept = 0
            kept_bytes = 0
            drop_keys: list[str] = []
            for row in rows:
                path = Path(row["body_file"]) if row["body_file"] else self._http_body_path(row["key"])
                if not path.is_absolute():
                    path = self._cache_root / path
                try:
                    size = path.stat().st_size if path.exists() else 0
                except OSError:
                    size = 0
                if kept < self._max_http_entries and (kept == 0 or kept_bytes + size <= self._max_http_bytes):
                    kept += 1
                    kept_bytes += size
                else:
                    drop_keys.append(row["key"])
                    removed_paths.append(path)
            for key in drop_keys:
                conn.execute("DELETE FROM http_cache WHERE key = ?", (key,))
        for path in removed_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def http_cache_stats(self) -> dict[str, Any]:
        with self._lock, self._connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM http_cache").fetchone()
        total_bytes = 0
        http_dir = self._cache_root / "http"
        if http_dir.is_dir():
            for path in http_dir.glob("*.bin"):
                try:
                    total_bytes += path.stat().st_size
                except OSError:
                    pass
        return {"entries": int(row["n"] if row is not None else 0), "bytes": total_bytes,
                "cache_dir": str(self._cache_root)}

    def cache_stats(self) -> dict[str, Any]:
        with self._lock, self._connection() as conn:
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
        with self._lock, self._connection() as conn:
            cur = conn.execute(
                "DELETE FROM cache WHERE kind = ? AND key NOT IN ("
                "SELECT key FROM cache WHERE kind = ? ORDER BY fetched_at DESC LIMIT ?)",
                (kind, kind, keep),
            )
            return int(cur.rowcount or 0)

    # ---- settings ------------------------------------------------------
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock, self._connection() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except (TypeError, ValueError):
            return default

    def set_setting(self, key: str, value: Any) -> None:
        text = json.dumps(value, ensure_ascii=False)
        with self._lock, self._connection() as conn:
            conn.execute(
                "INSERT INTO settings(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, text),
            )

    def all_settings(self) -> dict[str, Any]:
        with self._lock, self._connection() as conn:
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
        with self._lock, self._connection() as conn:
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
        with self._lock, self._connection() as conn:
            conn.execute(
                "INSERT INTO favorites(id, name, region, lat, lon, timezone, created_at) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET name=excluded.name, region=excluded.region, lat=excluded.lat, "
                "lon=excluded.lon, timezone=excluded.timezone",
                (place.id, place.name, place.region, place.lat, place.lon, place.timezone, utcnow().isoformat()),
            )

    def remove_favorite(self, place_id: str) -> None:
        with self._lock, self._connection() as conn:
            conn.execute("DELETE FROM favorites WHERE id = ?", (place_id,))
