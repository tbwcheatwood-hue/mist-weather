"""Keyless lightning stream, rolling 15-minute buffer and flash pulse decay.

The live feed is a public Blitzortung WebSocket endpoint read with a tiny
stdlib TLS/WebSocket client so no extra dependency is needed. The network loop
runs on a daemon thread, reconnects with exponential backoff and never blocks
or raises into the UI when the socket is unreachable.

Live strikes are only ever recorded from the real stream. In ``AppMode.REPLAY``
the feed ignores live payloads and can instead generate deterministic
discharge markers from >= 55 dBZ convective cores so historical replays show
lightning illumination without pretending they are live observations.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import random
import socket
import ssl
import struct
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from ..contracts import AppMode, DerivedVolume, LightningStrike, QUALITY_NONE

NM_PER_KM = 0.539956803
KM_PER_NM = 1.852
MPH_TO_KNOTS = 0.868976
LIGHTNING_WINDOW_SECONDS = 900.0
FLASH_DECAY_SECONDS = 0.45
DEFAULT_RANGE_NM = 150.0
REPLAY_MIN_DBZ = 55.0
BLITZORTUNG_URLS = (
    "wss://blitzortung.org:443/",
    "wss://ws1.blitzortung.org:443/",
)

# Public keyless lightning feeds (Blitzortung network). User-Agent is required
# for polite use; it is deliberately generic and does not identify a person.
USER_AGENT = "MIST-weather/0.2 (Linux desktop weather workstation; lightning)"


# ---------------------------------------------------------------------------
# Geo helpers
# ---------------------------------------------------------------------------
def haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in nautical miles."""
    r_nm = 3440.065
    p1 = math.radians(float(lat1))
    p2 = math.radians(float(lat2))
    dp = p2 - p1
    dl = math.radians(float(lon2) - float(lon1))
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * r_nm * math.asin(min(1.0, math.sqrt(max(0.0, a)))))


def _utc_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        sec = float(value)
        # Milliseconds since epoch are normalised to seconds.
        if sec > 1e11:
            sec /= 1000.0
        try:
            return datetime.fromtimestamp(sec, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return _utc_timestamp(float(text))
        except ValueError:
            pass
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    return None


def _epoch(value: Any) -> float | None:
    dt = _utc_timestamp(value)
    return dt.timestamp() if dt is not None else None


# ---------------------------------------------------------------------------
# Rolling buffer + flash pulse decay
# ---------------------------------------------------------------------------
class LightningBuffer:
    """Thread-safe rolling 15-minute ring buffer of recent strikes.

    One buffer is cheap to snapshot; ``active_flashes`` derives exponentially
    decaying pulse intensities (~450 ms half-life) used by the GL shader and
    the 2D overlays to flash illuminated storms.
    """

    def __init__(
        self,
        *,
        range_nm: float = DEFAULT_RANGE_NM,
        window_seconds: float = LIGHTNING_WINDOW_SECONDS,
        decay_seconds: float = FLASH_DECAY_SECONDS,
        center_lat: float | None = None,
        center_lon: float | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.range_nm = float(range_nm)
        self.window_seconds = float(window_seconds)
        self.decay_seconds = max(1e-3, float(decay_seconds))
        self.center_lat = center_lat
        self.center_lon = center_lon
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._entries: list[tuple[float, LightningStrike]] = []
        self._seq = 0

    # -- configuration --------------------------------------------------
    def set_center(self, lat: float | None, lon: float | None, *, range_nm: float | None = None) -> None:
        with self._lock:
            self.center_lat = None if lat is None else float(lat)
            self.center_lon = None if lon is None else float(lon)
            if range_nm is not None:
                self.range_nm = float(range_nm)
            self._prune(self._clock())

    def set_range(self, range_nm: float) -> None:
        with self._lock:
            self.range_nm = float(range_nm)
            self._prune(self._clock())

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            self._prune(self._clock())
            return len(self._entries)

    # -- internals ------------------------------------------------------
    def _within_range(self, lat: float, lon: float) -> bool:
        if self.center_lat is None or self.center_lon is None:
            return True
        return haversine_nm(self.center_lat, self.center_lon, lat, lon) <= self.range_nm

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        kept: list[tuple[float, LightningStrike]] = []
        for ts, strike in self._entries:
            if ts < cutoff or ts > now + 5.0:
                continue
            if not self._within_range(strike.lat, strike.lon):
                continue
            strike.age_seconds = max(0.0, now - ts)
            kept.append((ts, strike))
        self._entries = kept
        # Guard against an unbounded burst; keep the newest 4000 strikes.
        if len(self._entries) > 4000:
            self._entries = self._entries[-4000:]

    def add_strike(
        self,
        lat: float,
        lon: float,
        timestamp_utc: datetime | Any = None,
        strike_id: str = "",
        *,
        is_replay: bool = False,
        now: float | None = None,
    ) -> LightningStrike | None:
        """Add one strike if it is inside range and the rolling window."""
        try:
            lat_f = float(lat)
            lon_f = float(lon)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
            return None
        if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
            return None
        now_f = float(self._clock() if now is None else now)
        ts = _epoch(timestamp_utc)
        if ts is None:
            ts = now_f
        if ts > now_f + 5.0:
            ts = now_f
        if now_f - ts > self.window_seconds:
            return None
        with self._lock:
            if not self._within_range(lat_f, lon_f):
                return None
            self._seq += 1
            sid = str(strike_id or f"ltg-{int(ts * 1000)}-{self._seq}")
            when = _utc_timestamp(ts)
            strike = LightningStrike(
                strike_id=sid,
                lat=lat_f,
                lon=lon_f,
                timestamp_utc=when,
                age_seconds=max(0.0, now_f - ts),
                is_replay=bool(is_replay),
            )
            self._entries.append((ts, strike))
            self._prune(now_f)
            return strike

    # -- snapshots ------------------------------------------------------
    def snapshot(
        self,
        now: float | None = None,
        *,
        max_age_seconds: float | None = None,
        include_replay: bool = True,
    ) -> list[LightningStrike]:
        """Return strikes inside the window, oldest first, as fresh copies."""
        now_f = float(self._clock() if now is None else now)
        with self._lock:
            self._prune(now_f)
            out: list[LightningStrike] = []
            for ts, strike in self._entries:
                age = max(0.0, now_f - ts)
                if max_age_seconds is not None and age > float(max_age_seconds):
                    continue
                if not include_replay and strike.is_replay:
                    continue
                out.append(
                    LightningStrike(
                        strike_id=strike.strike_id,
                        lat=strike.lat,
                        lon=strike.lon,
                        timestamp_utc=strike.timestamp_utc,
                        age_seconds=age,
                        is_replay=strike.is_replay,
                    )
                )
            out.sort(key=lambda s: s.age_seconds, reverse=True)
            return out

    def active_flashes(
        self,
        now: float | None = None,
        *,
        max_items: int = 8,
        include_replay: bool = True,
    ) -> list[tuple[float, float, float]]:
        """Return ``(lat, lon, intensity)`` for recent strikes, brightest first.

        Intensity decays exponentially with age over ``decay_seconds``. Strikes
        older than ~6 decay constants are dropped.
        """
        now_f = float(self._clock() if now is None else now)
        cutoff = max(self.decay_seconds * 6.0, 1.0)
        flashes: list[tuple[float, float, float]] = []
        with self._lock:
            self._prune(now_f)
            for ts, strike in self._entries:
                age = max(0.0, now_f - ts)
                if age > cutoff:
                    continue
                if not include_replay and strike.is_replay:
                    continue
                intensity = math.exp(-age / self.decay_seconds)
                if intensity >= 0.02:
                    flashes.append((strike.lat, strike.lon, float(intensity)))
        flashes.sort(key=lambda item: item[2], reverse=True)
        return flashes[: max(1, int(max_items))]

    def count(self, now: float | None = None, *, max_age_seconds: float | None = None) -> int:
        return len(self.snapshot(now, max_age_seconds=max_age_seconds))


# ---------------------------------------------------------------------------
# Replay-only convective discharge triggers (>= 55 dBZ cores)
# ---------------------------------------------------------------------------
def _grid_cores(volume: DerivedVolume, min_dbz: float = REPLAY_MIN_DBZ, max_cores: int = 8):
    """Find peak cells in a volume for deterministic replay discharge."""
    grid = getattr(volume, "composite_dbz", None)
    if grid is None:
        try:
            grid = np.nanmax(volume.dbz, axis=0)
        except Exception:
            return []
    grid = np.asarray(grid, dtype=np.float32)
    if grid.ndim != 2 or grid.size == 0:
        return []
    ny, nx = grid.shape
    work = np.where(np.isfinite(grid) & (grid >= float(min_dbz)), grid, -np.inf)
    cores: list[tuple[float, float, float, float]] = []  # dbz, lat, lon, weight
    for _ in range(max(1, int(max_cores))):
        idx = int(np.argmax(work))
        iy, ix = divmod(idx, nx)
        peak = float(work[iy, ix])
        if not math.isfinite(peak):
            break
        lat = float(volume.lat_min + (iy / max(1, ny - 1)) * (volume.lat_max - volume.lat_min))
        lon = float(volume.lon_min + (ix / max(1, nx - 1)) * (volume.lon_max - volume.lon_min))
        cores.append((peak, lat, lon, peak))
        # Suppress a neighbourhood so the next peak is a distinct core.
        r = 3
        y0, y1 = max(0, iy - r), min(ny, iy + r + 1)
        x0, x1 = max(0, ix - r), min(nx, ix + r + 1)
        work[y0:y1, x0:x1] = -np.inf
    return cores


def replay_discharges(
    volume: DerivedVolume | None,
    radar_id: str = "KTLX",
    *,
    now: float | None = None,
    min_dbz: float = REPLAY_MIN_DBZ,
    max_strikes: int = 12,
) -> list[LightningStrike]:
    """Deterministic replay-only strikes near >= 55 dBZ cores.

    The output depends only on the volume contents, radar id and ``now`` so a
    replay frame always shows the same discharge pattern.
    """
    if volume is None:
        return []
    now_f = float(time.time() if now is None else now)
    cores = _grid_cores(volume, min_dbz=min_dbz, max_cores=6)
    if not cores:
        return []
    station = (radar_id or "KTLX").strip().upper()
    out: list[LightningStrike] = []
    for ci, (peak, lat, lon, _w) in enumerate(cores):
        seed = f"{station}:{volume.frame_id}:{ci}:{peak:.1f}"
        rng = random.Random(hashlib.sha256(seed.encode("utf-8")).hexdigest())
        n = max(1, min(4, int(round((peak - 45.0) / 10.0)) + 1))
        for j in range(n):
            if len(out) >= max_strikes:
                return out
            # Jitter inside a small convective footprint (~4 NM).
            d_lat = (rng.random() - 0.5) * 0.07
            d_lon = (rng.random() - 0.5) * 0.09
            age = 0.02 + 0.11 * ((ci + j) % 4) + rng.random() * 0.05
            when = max(0.0, now_f - age)
            out.append(
                LightningStrike(
                    strike_id=f"replay-{station}-{ci + 1:02d}-{j + 1}",
                    lat=lat + d_lat,
                    lon=lon + d_lon,
                    timestamp_utc=_utc_timestamp(when),
                    age_seconds=age,
                    is_replay=True,
                )
            )
    return out


def apply_replay_discharges(
    buffer: LightningBuffer,
    volume: DerivedVolume | None,
    radar_id: str = "KTLX",
    *,
    now: float | None = None,
) -> list[LightningStrike]:
    """Replace the buffer with deterministic replay-only strikes."""
    strikes = replay_discharges(volume, radar_id, now=now)
    with buffer._lock:  # noqa: SLF001 - same module, atomic swap
        buffer._entries.clear()  # noqa: SLF001
        now_f = float(time.time() if now is None else now)
        for strike in strikes:
            ts = _epoch(strike.timestamp_utc) or now_f
            buffer._entries.append((ts, strike))  # noqa: SLF001
        buffer._prune(now_f)  # noqa: SLF001
    return strikes


# ---------------------------------------------------------------------------
# Payload parsing
# ---------------------------------------------------------------------------
def parse_feed_payload(payload: Any) -> list[dict[str, Any]]:
    """Parse one Blitzortung message into normalised strike dicts.

    Accepts JSON objects/arrays (``lat``/``latitude``, ``lon``/``lng``,
    ``time``/``t``, ``id``) and simple whitespace-separated lines of
    ``time lat lon id`` or ``lat lon time id``. Unknown payloads yield ``[]``.
    """
    if payload is None:
        return []
    if isinstance(payload, (bytes, bytearray)):
        try:
            payload = bytes(payload).decode("utf-8", "ignore")
        except Exception:
            return []
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return []
        if text[0] in "[{":
            try:
                parsed = json.loads(text)
            except (ValueError, TypeError):
                return []
            return parse_feed_payload(parsed)
        # Simple text protocol: "time lat lon id" or "lat lon time id".
        parts = text.replace(",", " ").split()
        if len(parts) < 3:
            return []
        try:
            nums = [float(p) for p in parts[:4]]
        except ValueError:
            return []
        t0, t1, t2 = nums[0], nums[1], nums[2]
        if abs(t0) > 1000.0 and abs(t1) <= 90.0 and abs(t2) <= 180.0:
            lat, lon, ts = t1, t2, t0
        elif abs(t0) <= 90.0 and abs(t1) <= 180.0:
            lat, lon, ts = t0, t1, t2
        else:
            return []
        sid = parts[3] if len(parts) > 3 else ""
        return [{"lat": lat, "lon": lon, "time": ts, "id": sid}]
    if isinstance(payload, dict):
        # A batch may be wrapped as {"strikes": [...]} or {"data": [...]}.
        for key in ("strikes", "data", "events", "strikes_list"):
            inner = payload.get(key)
            if isinstance(inner, (list, tuple)):
                return parse_feed_payload(inner)
        lat = payload.get("lat", payload.get("latitude", payload.get("y")))
        lon = payload.get("lon", payload.get("lng", payload.get("longitude", payload.get("x"))))
        if lat is None or lon is None:
            return []
        try:
            lat_f, lon_f = float(lat), float(lon)
        except (TypeError, ValueError):
            return []
        if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
            return []
        if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
            return []
        ts = payload.get("time", payload.get("t", payload.get("timestamp")))
        sid = payload.get("id", payload.get("strike_id", ""))
        return [{"lat": lat_f, "lon": lon_f, "time": ts, "id": sid}]
    if isinstance(payload, (list, tuple)):
        out: list[dict[str, Any]] = []
        for item in payload:
            out.extend(parse_feed_payload(item))
        return out
    return []


# ---------------------------------------------------------------------------
# Minimal stdlib WebSocket client (wss:// only)
# ---------------------------------------------------------------------------
class _WebSocketError(RuntimeError):
    pass


class StdlibWebSocket:
    """Tiny RFC 6455 text client used for the public lightning stream."""

    def __init__(self, url: str, *, timeout: float = 8.0):
        self.url = url
        self.timeout = float(timeout)
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self._connect()

    def _connect(self) -> None:
        from urllib.parse import urlparse

        parsed = urlparse(self.url)
        if parsed.scheme not in {"ws", "wss"} or not parsed.hostname:
            raise _WebSocketError(f"Unsupported lightning feed URL: {self.url}")
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        raw = socket.create_connection((host, port), timeout=self.timeout)
        try:
            if parsed.scheme == "wss":
                ctx = ssl.create_default_context()
                raw = ctx.wrap_socket(raw, server_hostname=host)
            raw.settimeout(self.timeout)
            self._sock = raw
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                f"User-Agent: {USER_AGENT}\r\n"
                "\r\n"
            )
            raw.sendall(req.encode("ascii"))
            header = b""
            while b"\r\n\r\n" not in header:
                chunk = raw.recv(4096)
                if not chunk:
                    raise _WebSocketError("Lightning feed closed during handshake")
                header += chunk
                if len(header) > 16384:
                    raise _WebSocketError("Lightning feed handshake too large")
        except Exception as exc:
            # Never leak a socket when the TLS/WebSocket handshake fails.
            try:
                raw.close()
            except Exception:
                pass
            self._sock = None
            if isinstance(exc, _WebSocketError):
                raise
            raise _WebSocketError(str(exc)) from exc
        head, _, rest = header.partition(b"\r\n\r\n")
        first = head.split(b"\r\n", 1)[0].decode("latin-1", "ignore")
        if " 101 " not in first:
            raise _WebSocketError(f"Lightning feed handshake rejected: {first}")
        self._buf.extend(rest)

    def _read_exact(self, n: int) -> bytes:
        if self._sock is None:
            raise _WebSocketError("socket closed")
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise _WebSocketError("lightning feed disconnected")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes = b"") -> None:
        if self._sock is None:
            raise _WebSocketError("socket closed")
        mask = os.urandom(4)
        header = bytearray([0x80 | (opcode & 0x0F)])
        n = len(payload)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def recv_text(self) -> str | None:
        """Read one text message. Returns None for non-text control frames."""
        fragments: list[bytes] = []
        while True:
            b1, b2 = self._read_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            if length > 4_000_000:
                raise _WebSocketError("lightning frame too large")
            mask = self._read_exact(4) if masked else b""
            payload = self._read_exact(length) if length else b""
            if masked:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 0x9:  # ping
                try:
                    self._send_frame(0xA, payload)
                except Exception:
                    pass
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                raise _WebSocketError("lightning feed closed by server")
            if opcode in (0x1, 0x2, 0x0):
                fragments.append(payload)
                if fin:
                    return b"".join(fragments).decode("utf-8", "ignore")
                continue
            return None

    def close(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                self._send_frame(0x8)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Background feed with reconnect/backoff
# ---------------------------------------------------------------------------
def _default_connector(url: str, timeout: float = 8.0) -> Iterator[Any]:
    sock = StdlibWebSocket(url, timeout=timeout)
    try:
        while True:
            msg = sock.recv_text()
            if msg is not None:
                yield msg
    finally:
        sock.close()


class LightningFeed:
    """Non-blocking background lightning feed feeding a ``LightningBuffer``.

    ``connector`` is a callable ``(url) -> iterable of raw payloads``. Tests
    inject a fake connector; the production default uses the keyless public
    Blitzortung WebSocket endpoint.
    """

    def __init__(
        self,
        buffer: LightningBuffer | None = None,
        *,
        urls: Iterable[str] = BLITZORTUNG_URLS,
        connector: Callable[[str], Iterable[Any]] | None = None,
        center_lat: float | None = None,
        center_lon: float | None = None,
        range_nm: float = DEFAULT_RANGE_NM,
        clock: Callable[[], float] | None = None,
        mode: AppMode | str = AppMode.LIVE,
        enabled: bool = True,
    ):
        self.clock = clock or time.time
        self.buffer = buffer or LightningBuffer(
            range_nm=range_nm,
            center_lat=center_lat,
            center_lon=center_lon,
            clock=self.clock,
        )
        self.urls = tuple(urls) or BLITZORTUNG_URLS
        self._connector = connector or _default_connector
        self.enabled = bool(enabled)
        self.mode = mode
        self.status = "idle"  # idle | connecting | streaming | backoff | replay | disabled | stopped
        self.last_error = ""
        self.reconnect_count = 0
        self._backoff = 1.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._radar_id = "KTLX"

    # -- mode / configuration ------------------------------------------
    def set_mode(self, mode: AppMode | str) -> None:
        value = getattr(mode, "value", mode)
        self.mode = AppMode.REPLAY if str(value).lower() == "replay" else AppMode.LIVE
        if self.is_replay():
            self.status = "replay"
            with self.buffer._lock:  # noqa: SLF001
                self.buffer._entries.clear()  # noqa: SLF001
        else:
            # Replay-only discharges never bleed into LIVE mode.
            with self.buffer._lock:  # noqa: SLF001
                self.buffer._entries = [  # noqa: SLF001
                    (ts, s) for ts, s in self.buffer._entries if not s.is_replay  # noqa: SLF001
                ]
            if self.status == "replay":
                self.status = "idle"

    def is_replay(self) -> bool:
        return self.mode == AppMode.REPLAY or getattr(self.mode, "value", None) == "replay"

    def set_center(self, lat: float | None, lon: float | None, *, range_nm: float | None = None) -> None:
        self.buffer.set_center(lat, lon, range_nm=range_nm)

    def set_radar_id(self, radar_id: str) -> None:
        self._radar_id = (radar_id or "KTLX").strip().upper()

    def set_replay_volume(self, volume: DerivedVolume | None, *, now: float | None = None) -> list[LightningStrike]:
        """In replay mode only: replace buffer with deterministic discharges."""
        if not self.is_replay():
            return []
        with self.buffer._lock:  # noqa: SLF001
            self.buffer._entries.clear()  # noqa: SLF001
        if volume is None:
            return []
        now_f = float(self.clock() if now is None else now)
        return apply_replay_discharges(self.buffer, volume, self._radar_id, now=now_f)

    # -- lifecycle ------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        if not self.enabled:
            self.status = "disabled"
            return False
        if self.is_running:
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="mist-lightning", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout: float = 1.5) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout)
        self._thread = None
        if self.status not in {"replay", "disabled"}:
            self.status = "stopped"

    def _wait(self, seconds: float) -> bool:
        """Wait on the stop event; returns True if stop was requested."""
        return self._stop.wait(seconds)

    def _ingest(self, payload: Any) -> int:
        if self.is_replay():
            return 0
        added = 0
        now_f = float(self.clock())
        for item in parse_feed_payload(payload):
            ts = item.get("time")
            when = _epoch(ts)
            if when is None:
                when = now_f
            strike = self.buffer.add_strike(
                item["lat"], item["lon"], when, str(item.get("id") or ""),
                is_replay=False, now=now_f,
            )
            if strike is not None:
                added += 1
        return added

    def _run(self) -> None:
        idx = 0
        backoff = 1.0
        while not self._stop.is_set():
            if not self.enabled:
                self.status = "disabled"
                return
            if self.is_replay():
                self.status = "replay"
                self._wait(0.5)
                continue
            url = self.urls[idx % len(self.urls)]
            idx += 1
            self.status = "connecting"
            delivered = False
            try:
                stream = self._connector(url)
                for payload in stream:
                    if self._stop.is_set():
                        break
                    if self.is_replay():
                        continue
                    n = self._ingest(payload)
                    if n:
                        delivered = True
                        backoff = 1.0
                        self._backoff = 1.0
                        self.status = "streaming"
                        self.last_error = ""
                    elif self.status != "streaming":
                        self.status = "streaming"
            except Exception as exc:  # noqa: BLE001 - keep the UI alive on any socket failure
                if self._stop.is_set():
                    break
                self.last_error = str(exc) or exc.__class__.__name__
                self.reconnect_count += 1
                self.status = "backoff"
                # Exponential backoff capped at 30 s, cancellable on stop.
                if self._wait(backoff):
                    break
                backoff = min(30.0, backoff * 2.0)
                self._backoff = backoff
                continue
            if self._stop.is_set():
                break
            if delivered:
                backoff = 1.0
            # The stream ended cleanly: brief pause then reconnect.
            self.status = "backoff"
            self.reconnect_count += 1
            if self._wait(min(5.0, backoff)):
                break
            backoff = min(30.0, backoff * 2.0)
            self._backoff = backoff
        if self.status not in {"replay", "disabled"}:
            self.status = "stopped"

    # -- convenience snapshots -----------------------------------------
    def snapshot(self, now: float | None = None, **kwargs) -> list[LightningStrike]:
        return self.buffer.snapshot(now=now, **kwargs)

    def active_flashes(self, now: float | None = None, **kwargs) -> list[tuple[float, float, float]]:
        return self.buffer.active_flashes(now=now, **kwargs)

    def count(self, now: float | None = None, **kwargs) -> int:
        return self.buffer.count(now=now, **kwargs)


__all__ = [
    "BLITZORTUNG_URLS",
    "DEFAULT_RANGE_NM",
    "FLASH_DECAY_SECONDS",
    "LIGHTNING_WINDOW_SECONDS",
    "REPLAY_MIN_DBZ",
    "LightningBuffer",
    "LightningFeed",
    "StdlibWebSocket",
    "apply_replay_discharges",
    "detect_lightning_jumps",
    "poll_glm",
    "strike_density_grid",
    "strikes_within_radius",
    "haversine_nm",
    "parse_feed_payload",
    "replay_discharges",
]


# ---------------------------------------------------------------------------
# v0.3.0: GOES-19 GLM ingestion, strike density and lightning-jump detection
# ---------------------------------------------------------------------------
def _strike_time(strike: LightningStrike, now_f: float) -> float:
    if strike.timestamp_utc is not None:
        ts = strike.timestamp_utc
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.timestamp()
    return now_f - float(getattr(strike, "age_seconds", 0.0) or 0.0)


def strike_density_grid(
    strikes: Iterable[LightningStrike],
    *,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    nx: int = 64,
    ny: int = 64,
) -> np.ndarray:
    """Count strikes per grid cell for the given bounds (float32 [ny, nx]).

    Strikes outside the bounds are ignored; no smoothing or interpolation is
    performed so the density reflects measured strike locations only.
    """
    grid = np.zeros((max(1, int(ny)), max(1, int(nx))), dtype=np.float32)
    if lat_max <= lat_min or lon_max <= lon_min:
        return grid
    for s in strikes:
        lat, lon = float(s.lat), float(s.lon)
        if not (np.isfinite(lat) and np.isfinite(lon)):
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        ix = min(nx - 1, max(0, int((lon - lon_min) / (lon_max - lon_min) * nx)))
        iy = min(ny - 1, max(0, int((lat - lat_min) / (lat_max - lat_min) * ny)))
        grid[iy, ix] += 1.0
    return grid


def strikes_within_radius(
    strikes: Iterable[LightningStrike],
    lat: float,
    lon: float,
    radius_nm: float,
) -> list[LightningStrike]:
    """Return strikes within ``radius_nm`` nautical miles of a point."""
    r = max(0.0, float(radius_nm))
    return [s for s in strikes if haversine_nm(lat, lon, s.lat, s.lon) <= r]


class LightningJumpDetector:
    """Rolling lightning-jump detector for one storm cell or watch radius.

    A jump is flagged when the recent flash rate (strikes per minute over
    ``window_minutes``) rises by at least ``ratio`` over the preceding
    ``baseline_minutes`` baseline and exceeds ``min_rate`` flashes per minute.
    Rates come only from real strike timestamps; missing data never flags.
    """

    def __init__(
        self,
        *,
        window_minutes: float = 6.0,
        baseline_minutes: float = 30.0,
        ratio: float = 2.0,
        min_rate: float = 5.0,
    ):
        self.window_seconds = max(1.0, float(window_minutes) * 60.0)
        self.baseline_seconds = max(self.window_seconds, float(baseline_minutes) * 60.0)
        self.ratio = max(1.0, float(ratio))
        self.min_rate = max(0.0, float(min_rate))
        self.history: list[tuple[float, float]] = []  # (time, rate_per_min)

    def evaluate(self, strike_times: Iterable[float], now_f: float) -> dict[str, float | bool]:
        """Compute current rate, baseline and jump flag from strike epochs."""
        times = [float(t) for t in strike_times if np.isfinite(t) and t <= now_f + 1.0]
        recent_start = now_f - self.window_seconds
        baseline_start = now_f - self.baseline_seconds
        recent = sum(1 for t in times if recent_start < t <= now_f + 1.0)
        base = sum(1 for t in times if baseline_start < t <= recent_start)
        rate = recent / (self.window_seconds / 60.0)
        base_window = max(60.0, self.baseline_seconds - self.window_seconds)
        baseline_rate = base / (base_window / 60.0)
        ratio = rate / baseline_rate if baseline_rate > 0.05 else (rate / 0.05 if rate > 0 else 0.0)
        spike = bool(rate >= self.min_rate and (baseline_rate <= 0.05 or ratio >= self.ratio) and recent > 0)
        result: dict[str, float | bool] = {
            "rate_per_min": round(rate, 3),
            "baseline_per_min": round(baseline_rate, 3),
            "ratio": round(ratio, 3),
            "jump": spike,
            "recent_count": float(recent),
        }
        self.history.append((now_f, float(rate)))
        if len(self.history) > 240:
            self.history = self.history[-240:]
        return result


def detect_lightning_jumps(
    strikes: Iterable[LightningStrike],
    cells: Iterable[Any],
    *,
    now: datetime | None = None,
    window_minutes: float = 6.0,
    baseline_minutes: float = 30.0,
    ratio: float = 2.0,
    min_rate: float = 5.0,
    cell_radius_nm: float = 12.0,
    watch_points: Iterable[Any] = (),
    watch_radius_nm: float = 25.0,
) -> dict[str, dict[str, Any]]:
    """Evaluate lightning jumps for tracked cells and watch-list points.

    ``cells`` provides ``cell_id``, ``centroid_lat``/``centroid_lon`` or
    ``lat``/``lon``. ``watch_points`` provides ``id``/``latitude``/``longitude``
    or ``lat``/``lon``. Returns ``{cell_id: {...}}`` with jump metrics and
    watch-radius counts. Only strikes inside each radius are counted.
    """
    now_dt = now or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_f = now_dt.timestamp()
    all_strikes = list(strikes)
    watches = []
    for w in watch_points:
        wlat = getattr(w, "latitude", getattr(w, "lat", None))
        wlon = getattr(w, "longitude", getattr(w, "lon", None))
        if wlat is None or wlon is None:
            continue
        watches.append((str(getattr(w, "id", "")), float(wlat), float(wlon)))
    out: dict[str, dict[str, Any]] = {}
    # Watch-radius counts depend only on the watch points, not the cell: compute once.
    watch_counts: dict[str, int] = {}
    for wid, wlat, wlon in watches:
        watch_counts[wid] = len(strikes_within_radius(all_strikes, wlat, wlon, watch_radius_nm))
    for cell in cells:
        cid = str(getattr(cell, "cell_id", "") or "")
        if not cid:
            continue
        clat = getattr(cell, "centroid_lat", getattr(cell, "lat", None))
        clon = getattr(cell, "centroid_lon", getattr(cell, "lon", None))
        if clat is None or clon is None:
            continue
        try:
            clat_f, clon_f = float(clat), float(clon)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(clat_f) and math.isfinite(clon_f)):
            continue
        local = strikes_within_radius(all_strikes, clat_f, clon_f, cell_radius_nm)
        times = [_strike_time(s, now_f) for s in local]
        det = LightningJumpDetector(
            window_minutes=window_minutes, baseline_minutes=baseline_minutes,
            ratio=ratio, min_rate=min_rate,
        )
        metrics = det.evaluate(times, now_f)
        metrics["watch_radius_counts"] = dict(watch_counts)
        metrics["cell_strikes"] = int(len(local))
        out[cid] = metrics
    return out


def poll_glm(
    feed: LightningFeed,
    *,
    now: datetime | None = None,
    session: Any = None,
    timeout: float = 20.0,
    decoder: Any = None,
) -> int:
    """Fetch one GOES-19 GLM granule and add its strikes to a live buffer.

    Only runs in LIVE mode. Returns the number of strikes added. Exceptions
    from the satellite module propagate as explicit unavailable errors; the
    caller decides how to show them. No network on the UI thread.
    """
    if feed.is_replay():
        return 0
    from .satellite import fetch_glm_strikes

    strikes = fetch_glm_strikes(now=now, session=session, timeout=timeout, decoder=decoder)
    ref = now or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    now_f = ref.timestamp()
    added = 0
    for s in strikes:
        when = _strike_time(s, now_f)
        strike = feed.buffer.add_strike(
            s.lat, s.lon, when, s.strike_id or "", is_replay=False, now=now_f,
        )
        if strike is not None:
            added += 1
    return added
