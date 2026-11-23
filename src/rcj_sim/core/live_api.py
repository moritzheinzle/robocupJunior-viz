"""Thread-safe local HTTP REST API for live robot runs, telemetry, discovered tiles & camera streams."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np


@dataclass
class LiveRunState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    pose: dict[str, Any] | None = None
    discovered_tiles: list[dict[str, Any]] = field(default_factory=list)
    left_cam_bgr: np.ndarray | None = None
    right_cam_bgr: np.ndarray | None = None
    left_cam_seq: int = 0
    right_cam_seq: int = 0
    left_cam_t: float = 0.0  # time.monotonic() when the frame arrived (0: never); lets consumers tell stale from live
    right_cam_t: float = 0.0
    packet_count: int = 0
    pose_seq: int = 0  # bumped on every accepted pose POST (lets a consumer detect a fresh pose cheaply)

    def get_latest_frames_if_new(
        self,
        last_seq: int | tuple[int, int] = 0,
        last_right_seq: int | None = None,
    ) -> tuple[np.ndarray | None, int, np.ndarray | None, int]:
        """Thread-safely return (left_bgr_or_None, left_seq, right_bgr_or_None, right_seq) when newer."""
        if isinstance(last_seq, tuple):
            l_prev, r_prev = int(last_seq[0]), int(last_seq[1])
        else:
            l_prev = int(last_seq)
            r_prev = l_prev if last_right_seq is None else int(last_right_seq)

        with self.lock:
            l_seq = self.left_cam_seq
            r_seq = self.right_cam_seq
            l_img = self.left_cam_bgr if (self.left_cam_bgr is not None and l_seq != l_prev) else None
            r_img = self.right_cam_bgr if (self.right_cam_bgr is not None and r_seq != r_prev) else None
            return l_img, l_seq, r_img, r_seq

    def snapshot_cams(self) -> tuple[tuple[np.ndarray | None, int, float], tuple[np.ndarray | None, int, float]]:
        """``((left, seq, arrived), (right, seq, arrived))`` under the lock. The arrays are the stored references (the
        handlers replace them, never write into them), so a reader may use them without copying."""
        with self.lock:
            return (self.left_cam_bgr, self.left_cam_seq, self.left_cam_t), (
                self.right_cam_bgr, self.right_cam_seq, self.right_cam_t)

    def get_pose_copy(self) -> dict[str, Any] | None:
        """Return a thread-safe shallow copy of the latest pose dict."""
        with self.lock:
            return dict(self.pose) if self.pose is not None else None

    def snapshot_health(self) -> dict[str, Any]:
        """Return a thread-safe health summary."""
        with self.lock:
            return {
                "ok": True,
                "packets": self.packet_count,
                "tiles": len(self.discovered_tiles),
                "has_left": self.left_cam_bgr is not None,
                "has_right": self.right_cam_bgr is not None,
            }


class _TrackingServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that remembers open client sockets so ``stop`` can abort stalled ones at once."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._conns: set[socket.socket] = set()
        self._conns_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def process_request(self, request: Any, client_address: Any) -> None:
        with self._conns_lock:
            self._conns.add(request)
        super().process_request(request, client_address)

    def shutdown_request(self, request: Any) -> None:
        with self._conns_lock:
            self._conns.discard(request)
        super().shutdown_request(request)

    def abort_connections(self) -> None:
        with self._conns_lock:
            conns = list(self._conns)
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class LiveRunServer:
    """Background ThreadingHTTPServer receiving live robot telemetry and camera frames."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        request_timeout: float = 5.0,
        on_update: Callable[[], None] | None = None,
    ) -> None:
        self.host = host
        self.port = port
        # Called (best effort, never raises) after every accepted POST, e.g. to wake a consumer loop.
        self.on_update = on_update
        self.request_timeout = float(request_timeout)
        self.state = LiveRunState()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._server is not None

    def start(self) -> int:
        if self._server is not None:
            return self.port
        state = self.state
        req_timeout = self.request_timeout
        owner = self

        class Handler(BaseHTTPRequestHandler):
            timeout = req_timeout

            def log_message(self, format: str, *args: Any) -> None:
                return  # Keep console clean

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/api/health":
                    self._send_json(200, state.snapshot_health())
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                try:
                    n_bytes = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"error": "invalid Content-Length"})
                    return
                if n_bytes < 0 or n_bytes > 16 * 1024 * 1024:
                    self._send_json(413, {"error": "payload too large"})
                    return
                raw = self.rfile.read(n_bytes) if n_bytes > 0 else b""

                try:
                    if self.path == "/api/run/pose":
                        data = json.loads(raw.decode("utf-8"))
                        if not isinstance(data, dict):
                            raise ValueError("pose must be a JSON object")
                        with state.lock:
                            state.pose = data
                            state.pose_seq += 1
                            state.packet_count += 1
                        self._send_json(200, {"ok": True})
                        owner._notify()
                        return

                    if self.path == "/api/run/tiles":
                        data = json.loads(raw.decode("utf-8"))
                        tiles = data.get("tiles", [data] if isinstance(data, dict) and "col" in data else [])
                        if not isinstance(tiles, list):
                            raise ValueError("tiles must be a list")
                        with state.lock:
                            state.discovered_tiles.extend(tiles)
                            if len(state.discovered_tiles) > 5000:
                                state.discovered_tiles = state.discovered_tiles[-5000:]
                            state.packet_count += 1
                            total_t = len(state.discovered_tiles)
                        self._send_json(200, {"ok": True, "total_tiles": total_t})
                        owner._notify()
                        return

                    if self.path in ("/api/run/cam/left", "/api/run/cam/right"):
                        img_bytes = raw
                        ctype = self.headers.get("Content-Type", "")
                        if "application/json" in ctype:
                            payload = json.loads(raw.decode("utf-8"))
                            img_bytes = base64.b64decode(payload["image_b64"])
                        arr = np.frombuffer(img_bytes, dtype=np.uint8)
                        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if bgr is None:
                            self._send_json(400, {"error": "invalid image"})
                            return
                        with state.lock:
                            if self.path.endswith("/left"):
                                state.left_cam_bgr = bgr
                                state.left_cam_seq += 1
                                state.left_cam_t = time.monotonic()
                            else:
                                state.right_cam_bgr = bgr
                                state.right_cam_seq += 1
                                state.right_cam_t = time.monotonic()
                            state.packet_count += 1
                        self._send_json(200, {"ok": True, "shape": list(bgr.shape)})
                        owner._notify()
                        return
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return

                self._send_json(404, {"error": "unknown endpoint"})

        self._server = _TrackingServer((self.host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def _notify(self) -> None:
        cb = self.on_update
        if cb is not None:
            try:
                cb()
            except Exception:  # noqa: BLE001 - a consumer hook must never break the HTTP reply
                pass

    def stop(self) -> None:
        if self._server is not None:
            self._server.abort_connections()  # unblock handlers stuck on a stalled client
            self._server.shutdown()
            self._server.server_close()
            if self._thread is not None:
                self._thread.join(timeout=1.0)
            self._server = None
            self._thread = None
