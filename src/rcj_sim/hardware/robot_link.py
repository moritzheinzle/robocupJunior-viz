"""RobotLink: honest, UI-free HTTP pollers for the two on-robot endpoints (plan sections 1.1 / 1.4).

* ``vision``: the C++ streamer (``/result.json`` telemetry, ``/frame.jpg`` annotated frames, port ``vision_port``).
* ``calib``: the Pi calibration server (``/status`` telemetry, ``/frame.jpg``, port ``calib_port``).

Rules the class keeps:

* Nothing happens until :meth:`connect` is called (explicitly, per endpoint). No UI state, no GL, no engine access.
* One daemon thread per connected endpoint, stopped by :meth:`disconnect` / :meth:`close` (an ``Event`` wakes the
  sleeping poller at once; every request has a bounded timeout, so a join is bounded too).
* Frames are only downloaded while ``frames_wanted(endpoint)`` is true (the server passes "has stream subscribers");
  telemetry is polled while connected. Failures back off exponentially (``backoff_base_s`` .. ``backoff_max_s``).
* Status is honest: ``connecting`` (first attempt pending), ``connected`` (last request succeeded and is fresh),
  ``disconnected`` (not polling, or polling but failing, with ``last_error``). Telemetry is only reported while
  connected and fresh; ``last_seen`` keeps the time of the last successful response.
* The host comes from ``config()`` on every iteration (a settings change retargets the poller and drops old data);
  it is never taken from anywhere else.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .cm5_transport import AsyncHostResolver, PersistentHttpClient
from .robot_config import InvalidRobotConfig, LinkConfig, validate_host

log = logging.getLogger(__name__)

ENDPOINTS = ("vision", "calib")
STATE_CONNECTING, STATE_CONNECTED, STATE_DISCONNECTED = "connecting", "connected", "disconnected"


class LinkError(RuntimeError):
    """connect() refused (no/invalid host, unknown endpoint)."""


@dataclass(frozen=True)
class EndpointSnapshot:
    endpoint: str
    state: str
    polling: bool
    host: str
    port: int
    last_error: str
    last_seen: float | None  # epoch seconds of the last successful response
    age_s: float | None  # seconds since last_seen (at snapshot time)
    stale: bool  # polling, was connected, but the data is older than stale_s
    failures: int  # consecutive failures
    retry_in_s: float | None
    telemetry: dict[str, Any] | None  # only while connected and fresh
    frames: int
    last_frame_at: float | None
    frame_error: str


FrameSink = Callable[[str, bytes, int, int, dict[str, Any]], None]
StatusSink = Callable[[dict[str, EndpointSnapshot]], None]


@dataclass
class _Run:
    """One poller thread generation; zombie threads of an older generation never write state."""

    stop: threading.Event
    thread: threading.Thread | None = None


@dataclass
class _EpState:
    state: str = STATE_DISCONNECTED
    host: str = ""
    port: int = 0
    last_error: str = ""
    last_seen: float | None = None
    failures: int = 0
    retry_at: float | None = None  # monotonic
    telemetry: dict[str, Any] | None = None
    frames: int = 0
    last_frame_at: float | None = None
    frame_error: str = ""
    run: _Run | None = None
    last_emit: float = 0.0


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from the first SOFn marker, without decoding."""
    if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    i = 2
    n = len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7 or marker == 0xFF:
            i += 1 if marker == 0xFF else 2
            continue
        seglen = (data[i + 2] << 8) | data[i + 3]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return (data[i + 7] << 8) | data[i + 8], (data[i + 5] << 8) | data[i + 6]
        i += 2 + seglen
    return None


_CB_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
_CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.001)


def detect_corners(jpeg: bytes, cols: int, rows: int) -> tuple[int, int, list[list[float]] | None] | None:
    """Decode ``jpeg`` and look for the inner-corner checkerboard. Returns ``(w, h, corners|None)`` or None when
    the image cannot be decoded. The original JPEG is forwarded untouched; this is only for the overlay meta."""
    bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, (int(cols), int(rows)), _CB_FLAGS)
    if not found or corners is None:
        return w, h, None
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), _CRIT)
    return w, h, [[round(float(x), 2), round(float(y), 2)] for x, y in corners.reshape(-1, 2)]


class RobotLink:
    def __init__(
        self,
        config: Callable[[], LinkConfig],
        *,
        frames_wanted: Callable[[str], bool] | None = None,
        on_frame: FrameSink | None = None,
        on_status: StatusSink | None = None,
        http_factory: Callable[[], PersistentHttpClient] = PersistentHttpClient,
        request_timeout_s: float = 1.5,
        telemetry_interval_s: float = 0.25,
        frame_interval_s: float = 0.05,
        backoff_base_s: float = 0.5,
        backoff_max_s: float = 10.0,
        stale_s: float = 3.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._frames_wanted = frames_wanted or (lambda _ep: False)
        self._on_frame = on_frame
        self._on_status = on_status
        self._http_factory = http_factory
        self.request_timeout_s = request_timeout_s
        self.telemetry_interval_s = telemetry_interval_s
        self.frame_interval_s = frame_interval_s
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.stale_s = stale_s
        self._clock = clock
        self._lock = threading.RLock()
        self._eps = {ep: _EpState() for ep in ENDPOINTS}
        self._closed = False

    # -- public ------------------------------------------------------------------------------

    def connect(self, endpoint: str) -> None:
        """Start polling ``endpoint`` (no-op when already polling). Raises :class:`LinkError` without a valid host."""
        self._check_ep(endpoint)
        cfg = self._config()
        try:
            host = validate_host(cfg.host, allow_empty=False)
        except InvalidRobotConfig as exc:
            raise LinkError(str(exc)) from None
        with self._lock:
            if self._closed:
                raise LinkError("link is closed")
            st = self._eps[endpoint]
            if st.run is not None and not st.run.stop.is_set():
                return
            run = _Run(threading.Event())
            self._reset(st, STATE_CONNECTING, host, cfg.port(endpoint))
            st.run = run
            run.thread = threading.Thread(target=self._poll, args=(endpoint, run), name=f"robot-link-{endpoint}", daemon=True)
            run.thread.start()
        self._emit(force=True)

    def disconnect(self, endpoint: str) -> None:
        """Stop polling ``endpoint`` and wait (bounded) for its thread. Status becomes ``disconnected``."""
        self._check_ep(endpoint)
        with self._lock:
            st = self._eps[endpoint]
            run, st.run = st.run, None
            self._reset(st, STATE_DISCONNECTED, st.host, st.port, keep_seen=True)
        if run is not None:
            run.stop.set()
            if run.thread is not None and run.thread is not threading.current_thread():
                run.thread.join(self.request_timeout_s + 2.0)
        self._emit(force=True)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        for ep in ENDPOINTS:
            self.disconnect(ep)

    def active_threads(self) -> int:
        with self._lock:
            runs = [s.run for s in self._eps.values() if s.run is not None]
        return sum(1 for r in runs if r.thread is not None and r.thread.is_alive())

    def status(self) -> dict[str, EndpointSnapshot]:
        now_m, now_w = time.monotonic(), self._clock()
        with self._lock:
            return {ep: self._snapshot(ep, st, now_m, now_w) for ep, st in self._eps.items()}

    # -- snapshots / emit --------------------------------------------------------------------

    def _snapshot(self, ep: str, st: _EpState, now_m: float, now_w: float) -> EndpointSnapshot:
        polling = st.run is not None and not st.run.stop.is_set()
        age = None if st.last_seen is None else max(0.0, now_w - st.last_seen)
        state, err, telemetry = st.state, st.last_error, st.telemetry
        stale = False
        if state == STATE_CONNECTED and age is not None and age > self.stale_s:
            state, stale, telemetry = STATE_DISCONNECTED, True, None
            err = err or f"no response for {age:.1f} s"
        if state != STATE_CONNECTED:
            telemetry = None
        retry = None if st.retry_at is None or not polling else max(0.0, st.retry_at - now_m)
        return EndpointSnapshot(
            ep, state, polling, st.host, st.port, err, st.last_seen, age, stale, st.failures, retry, telemetry,
            st.frames, st.last_frame_at, st.frame_error,
        )

    def _emit(self, force: bool = False) -> None:
        sink = self._on_status
        if sink is None:
            return
        now = time.monotonic()
        with self._lock:
            if not force and now - max(s.last_emit for s in self._eps.values()) < 0.1:
                return
            for s in self._eps.values():
                s.last_emit = now
            snap = self.status()
        try:
            sink(snap)
        except Exception:  # noqa: BLE001
            log.exception("robot status sink failed")

    # -- state transitions (poller thread) ---------------------------------------------------

    @staticmethod
    def _check_ep(endpoint: str) -> None:
        if endpoint not in ENDPOINTS:
            raise LinkError(f"unknown endpoint {endpoint!r}")

    @staticmethod
    def _reset(st: _EpState, state: str, host: str, port: int, keep_seen: bool = False) -> None:
        st.state, st.host, st.port = state, host, port
        st.last_error = ""
        st.failures = 0
        st.retry_at = None
        st.telemetry = None
        st.frame_error = ""
        if not keep_seen:
            st.last_seen = None
            st.frames = 0
            st.last_frame_at = None

    def _current(self, ep: str, run: _Run) -> _EpState | None:
        st = self._eps[ep]
        return st if st.run is run and not run.stop.is_set() else None

    def _ok(self, ep: str, run: _Run, telemetry: dict[str, Any]) -> None:
        changed = False
        with self._lock:
            st = self._current(ep, run)
            if st is None:
                return
            changed = st.state != STATE_CONNECTED
            st.state, st.last_error, st.failures, st.retry_at = STATE_CONNECTED, "", 0, None
            st.last_seen = self._clock()
            st.telemetry = telemetry
        self._emit(force=changed)

    def _fail(self, ep: str, run: _Run, exc: BaseException) -> float:
        """Record a failed request; returns the backoff delay."""
        with self._lock:
            st = self._current(ep, run)
            if st is None:
                return 0.0
            st.failures += 1
            delay = min(self.backoff_max_s, self.backoff_base_s * (2 ** (st.failures - 1)))
            st.state, st.telemetry = STATE_DISCONNECTED, None
            st.last_error = f"{type(exc).__name__}: {exc}"[:300]
            st.retry_at = time.monotonic() + delay
        self._emit(force=True)
        return delay

    def _frame_done(self, ep: str, run: _Run, error: str = "") -> None:
        with self._lock:
            st = self._current(ep, run)
            if st is None:
                return
            st.frame_error = error
            if not error:
                st.frames += 1
                st.last_frame_at = self._clock()

    # -- the poller --------------------------------------------------------------------------

    def _poll(self, endpoint: str, run: _Run) -> None:
        client = self._http_factory()
        resolver = AsyncHostResolver()
        target: tuple[str, int] | None = None
        last_seq: Any = object()
        frame_retry_at = 0.0
        try:
            while not run.stop.is_set():
                cfg = self._config()
                port = cfg.port(endpoint)
                try:
                    host = validate_host(cfg.host, allow_empty=False)
                except InvalidRobotConfig as exc:
                    delay = self._fail(endpoint, run, exc)
                    run.stop.wait(max(delay, 0.5))
                    continue
                if target != (host, port):
                    with self._lock:
                        st = self._current(endpoint, run)
                        if st is None:
                            return
                        if target is not None:  # retarget: nothing from the old host may look live
                            self._reset(st, STATE_CONNECTING, host, port)
                        st.host, st.port = host, port
                    target, last_seq = (host, port), object()
                eff = resolver.resolve(host)
                try:
                    delay, last_seq, frame_retry_at = self._poll_once(endpoint, run, client, eff, port, cfg, last_seq, frame_retry_at)
                except Exception as exc:  # noqa: BLE001 - any transport/parse error is a failed poll
                    if run.stop.is_set():
                        return
                    delay = self._fail(endpoint, run, exc)
                run.stop.wait(max(0.0, delay))
        finally:
            client.close()

    def _poll_once(
        self,
        endpoint: str,
        run: _Run,
        client: PersistentHttpClient,
        host: str,
        port: int,
        cfg: LinkConfig,
        last_seq: Any,
        frame_retry_at: float,
    ) -> tuple[float, Any, float]:
        t = self.request_timeout_s
        path = "/result.json" if endpoint == "vision" else "/status"
        data, _ = client.get_json(host, port, path, timeout=t)
        if not isinstance(data, dict):
            raise ValueError(f"{path} did not return a JSON object")
        telemetry = _vision_telemetry(data) if endpoint == "vision" else _calib_telemetry(data)
        self._ok(endpoint, run, telemetry)

        if not self._frames_wanted(endpoint) or run.stop.is_set():
            return self.telemetry_interval_s, last_seq, frame_retry_at
        seq = telemetry.get("seq") if endpoint == "vision" else None
        now = time.monotonic()
        if (seq is not None and seq == last_seq) or now < frame_retry_at:
            return self.frame_interval_s, last_seq, frame_retry_at
        try:
            jpg, _ = client.get_bytes(host, port, "/frame.jpg", timeout=t)
            if not jpg:
                raise ValueError("empty /frame.jpg")
            self._deliver_frame(endpoint, run, jpg, telemetry, cfg)
            self._frame_done(endpoint, run)
            return self.frame_interval_s, seq, frame_retry_at
        except (OSError, ValueError, RuntimeError) as exc:
            # a frame problem (e.g. streamer in json mode: HTTP 404) does not make the link disconnected
            self._frame_done(endpoint, run, f"{type(exc).__name__}: {exc}"[:200])
            return self.telemetry_interval_s, last_seq, time.monotonic() + 1.0

    def _deliver_frame(self, endpoint: str, run: _Run, jpg: bytes, telemetry: dict[str, Any], cfg: LinkConfig) -> None:
        sink = self._on_frame
        if sink is None or run.stop.is_set():
            return
        meta: dict[str, Any] = {"endpoint": endpoint, "captured_ms": self._clock() * 1000.0}
        size = jpeg_size(jpg)
        if endpoint == "vision":
            meta["seq"] = telemetry.get("seq")
        else:
            try:
                det = detect_corners(jpg, cfg.board_cols, cfg.board_rows)
            except cv2.error:
                det = None
            meta["board"] = [cfg.board_cols, cfg.board_rows]
            if det is not None:
                size = (det[0], det[1])
                meta["found"] = det[2] is not None
                meta["corners"] = det[2] or []
        if size is None:
            raise ValueError("not a JPEG")
        sink(endpoint, jpg, size[0], size[1], meta)


def _f(d: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(d.get(key, default))
    except (TypeError, ValueError):
        return default


def _vision_telemetry(d: dict[str, Any]) -> dict[str, Any]:
    seq = d.get("seq")
    return {
        "seq": int(seq) if isinstance(seq, (int, float)) and not isinstance(seq, bool) else None,
        "has_victim": bool(d.get("has_victim", False)),
        "cnn": str(d.get("cnn", "")),
        "cog": str(d.get("cog", "")),
        "proc_ms": _f(d, "proc_ms"),
        "fps": _f(d, "fps"),
    }


def _calib_telemetry(d: dict[str, Any]) -> dict[str, Any]:
    temp = d.get("cpu_temp_c")
    return {
        "cpu_temp_c": None if temp is None else _f(d, "cpu_temp_c"),
        "cpu_percent": _f(d, "cpu_percent"),
        "cpu_load_1m": _f(d, "cpu_load_1m"),
        "mem_used_mb": int(_f(d, "mem_used_mb")),
        "mem_total_mb": int(_f(d, "mem_total_mb")),
        "stream_fps": _f(d, "stream_fps"),
        "error": str(d["error"]) if d.get("error") else "",
    }
