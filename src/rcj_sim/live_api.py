"""Thread-safe local HTTP REST API for live robot runs, telemetry, discovered tiles & camera streams."""

from __future__ import annotations
import base64
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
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
    packet_count: int = 0


class LiveRunServer:
    """Background ThreadingHTTPServer receiving live robot telemetry and camera frames."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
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

        class Handler(BaseHTTPRequestHandler):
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
                    with state.lock:
                        self._send_json(200, {
                            "ok": True,
                            "packets": state.packet_count,
                            "tiles": len(state.discovered_tiles),
                            "has_left": state.left_cam_bgr is not None,
                            "has_right": state.right_cam_bgr is not None,
                        })
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                n_bytes = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n_bytes) if n_bytes > 0 else b""

                if self.path == "/api/run/pose":
                    data = json.loads(raw.decode("utf-8"))
                    with state.lock:
                        state.pose = data
                        state.packet_count += 1
                    self._send_json(200, {"ok": True})
                    return

                if self.path == "/api/run/tiles":
                    data = json.loads(raw.decode("utf-8"))
                    tiles = data.get("tiles", [data] if "col" in data else [])
                    with state.lock:
                        state.discovered_tiles.extend(tiles)
                        state.packet_count += 1
                    self._send_json(200, {"ok": True, "total_tiles": len(state.discovered_tiles)})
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
                        else:
                            state.right_cam_bgr = bgr
                            state.right_cam_seq += 1
                        state.packet_count += 1
                    self._send_json(200, {"ok": True, "shape": list(bgr.shape)})
                    return

                self._send_json(404, {"error": "unknown endpoint"})

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
            self._thread = None
