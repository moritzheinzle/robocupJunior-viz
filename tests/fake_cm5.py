"""A fake CM5 on 127.0.0.1 (never any other host): serves the streamer and calibration-server HTTP endpoints."""

from __future__ import annotations

import json
import socket
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


def make_jpeg(w: int = 160, h: int = 120, shade: int = 90) -> bytes:
    img = np.full((h, w, 3), shade, np.uint8)
    cv2.putText(img, "fake", (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 77])
    assert ok
    return buf.tobytes()


def make_board_jpeg(cols: int = 9, rows: int = 6, sq: int = 40) -> bytes:
    """A clean checkerboard with ``cols x rows`` inner corners (white margin around it)."""
    w, h = (cols + 1) * sq + 2 * sq, (rows + 1) * sq + 2 * sq
    img = np.full((h, w, 3), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x, y = sq + c * sq, sq + r * sq
                img[y : y + sq, x : x + sq] = 0
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


class FakeCM5:
    """One HTTP server standing in for either endpoint (vision streamer or calib server)."""

    def __init__(self, jpeg: bytes | None = None, frame_status: int = 200) -> None:
        self.jpeg = jpeg or make_jpeg()
        self.frame_status = frame_status
        self.yuv: tuple[int, int, bytes] | None = None  # (w, h, raw I420) served zlib-compressed at /frame.yuv
        self.posts: list[tuple[str, dict]] = []  # (path, json body) of every POST (/config, /system, ...): recorded, never executed
        self.counts: dict[str, int] = {}
        self.conns: list[socket.socket] = []
        self.seq = 0
        self.lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a) -> None:  # noqa: D401
                pass

            def setup(self) -> None:
                super().setup()
                with outer.lock:
                    outer.conns.append(self.request)

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                with outer.lock:
                    outer.counts[path] = outer.counts.get(path, 0) + 1
                    if self.path.startswith("/config"):
                        outer.last_config = self.path
                if path == "/result.json":
                    with outer.lock:
                        outer.seq += 1
                        seq = outer.seq
                    body = json.dumps(
                        {"seq": seq, "has_victim": seq % 2 == 0, "cnn": "H", "cog": "none", "proc_ms": 3.5, "fps": 29.5}
                    )
                    self._send(200, body.encode(), "application/json")
                elif path == "/status":
                    body = json.dumps(
                        {"cpu_temp_c": 51.5, "cpu_percent": 12.0, "cpu_load_1m": 0.4, "mem_used_mb": 700,
                         "mem_total_mb": 8000, "stream_fps": 14.0}
                    )
                    self._send(200, body.encode(), "application/json")
                elif path == "/frame.yuv":
                    if outer.yuv is None:
                        self._send(404, b"no yuv", "text/plain")
                    else:
                        w, h, raw = outer.yuv
                        body = zlib.compress(raw, 1)
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("X-Width", str(w))
                        self.send_header("X-Height", str(h))
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                elif path == "/frame.jpg":
                    if outer.frame_status != 200:
                        self._send(outer.frame_status, b"no frame", "text/plain")
                    else:
                        self._send(200, outer.jpeg, "image/jpeg")
                elif path == "/config":
                    self._send(200, b'{"ok":true}', "application/json")
                else:
                    self._send(404, b"nope", "text/plain")

        def do_post(self) -> None:  # noqa: ANN001
            n = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(n) if n else b"{}"
            try:
                body = json.loads(raw.decode())
            except ValueError:
                body = {}
            path = self.path.split("?", 1)[0]
            with outer.lock:
                outer.counts["POST " + path] = outer.counts.get("POST " + path, 0) + 1
                outer.posts.append((path, body))
            self._send(200, b'{"ok":true}', "application/json")

        Handler.do_POST = do_post  # type: ignore[attr-defined]
        self.last_config = ""
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True, name="fake-cm5")
        self.thread.start()

    def count(self, path: str) -> int:
        with self.lock:
            return self.counts.get(path, 0)

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        with self.lock:  # keep-alive handlers would otherwise keep answering
            conns, self.conns = self.conns, []
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def __enter__(self) -> FakeCM5:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


def closed_port() -> int:
    """A localhost port nothing listens on."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class SilentServer:
    """Accepts TCP connections on localhost and never answers (an unresponsive robot)."""

    def __init__(self) -> None:
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.conns: list[socket.socket] = []
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            self.conns.append(c)

    def stop(self) -> None:
        self.sock.close()
        for c in self.conns:
            c.close()
