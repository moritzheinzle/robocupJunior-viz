"""Shared SSH/SCP transport, persistent keep-alive HTTP client, and ImGui aspect-fit helpers."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess
import threading
from typing import Any

from imgui_bundle import imgui


def resolve_ssh_host(host: str) -> str:
    """Resolve an SSH config alias (e.g. 'robobert') to its IP/hostname."""
    h = host.strip()
    if not h or h in ("127.0.0.1", "localhost"):
        return h
    try:
        res = subprocess.run(
            ["ssh", "-G", "--", h],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if line.startswith("hostname "):
                    resolved = line.split(" ", 1)[1].strip()
                    if resolved:
                        return resolved
    except Exception:
        pass
    return h


class AsyncHostResolver:
    """Non-blocking SSH config alias resolver shared by CM5/Pi hubs."""

    def __init__(self) -> None:
        self._resolved_host: str = ""
        self._resolved_for: str = ""

    def resolve(self, host: str) -> str:
        h = host.strip()
        if self._resolved_for != h:
            self._resolved_for = h
            self._resolved_host = h
            if h and h not in ("127.0.0.1", "localhost"):
                def _bg(target: str = h) -> None:
                    res = resolve_ssh_host(target)
                    if self._resolved_for == target:
                        self._resolved_host = res

                threading.Thread(target=_bg, daemon=True).start()
        return self._resolved_host or h


class PersistentHttpClient:
    """Keep-alive HTTP/1.1 client over http.client.HTTPConnection with automatic reconnect."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None
        self._target: tuple[str, int] | None = None

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
                self._target = None

    def _ensure_conn(self, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
        target = (host, int(port))
        if self._conn is None or self._target != target:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
            self._conn = http.client.HTTPConnection(host, int(port), timeout=timeout)
            self._target = target
        else:
            self._conn.timeout = timeout
            if self._conn.sock is not None:
                try:
                    self._conn.sock.settimeout(timeout)
                except OSError:
                    pass
        return self._conn

    def request(
        self,
        host: str,
        port: int,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 1.5,
    ) -> tuple[int, bytes, dict[str, str]]:
        req_headers = {"Connection": "keep-alive"}
        if headers:
            req_headers.update(headers)
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                conn = self._ensure_conn(host, port, timeout)
                try:
                    conn.request(method, path, body=body, headers=req_headers)
                    resp = conn.getresponse()
                    data = resp.read()
                    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                    status = resp.status
                    if resp.will_close:
                        conn.close()
                        self._conn = None
                    if status >= 400:
                        raise RuntimeError(f"HTTP {status} on {path}")
                    return status, data, resp_headers
                except (http.client.HTTPException, OSError) as exc:
                    last_exc = exc
                    try:
                        conn.close()
                    except Exception:
                        pass
                    self._conn = None
                    if attempt == 1:
                        raise
            assert last_exc is not None
            raise last_exc

    def get_bytes(self, host: str, port: int, path: str, timeout: float = 1.5) -> tuple[bytes, dict[str, str]]:
        _, data, headers = self.request(host, port, "GET", path, timeout=timeout)
        return data, headers

    def get_json(self, host: str, port: int, path: str, timeout: float = 1.5) -> tuple[dict[str, Any], str]:
        data, _ = self.get_bytes(host, port, path, timeout=timeout)
        raw = data.decode("utf-8", errors="replace")
        return json.loads(raw), raw

    def post_json(
        self,
        host: str,
        port: int,
        path: str,
        payload: dict[str, Any],
        timeout: float = 2.5,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        _, data, _ = self.request(
            host,
            port,
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
        raw = data.decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}


def ssh_run(
    host: str,
    remote_cmd: str,
    *,
    timeout: float = 15.0,
    connect_timeout: int = 5,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a command over SSH with standard ConnectTimeout options."""
    return subprocess.run(
        ["ssh", "-o", f"ConnectTimeout={int(connect_timeout)}", "--", host.strip(), remote_cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def scp_files(
    host: str,
    local_paths: list[Path | str],
    remote_dest: str,
    *,
    timeout: float = 30.0,
    connect_timeout: int = 5,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Copy one or more local files to a remote host via SCP."""
    return subprocess.run(
        [
            "scp",
            "-o",
            f"ConnectTimeout={int(connect_timeout)}",
            "--",
            *[str(p) for p in local_paths],
            f"{host.strip()}:{remote_dest}",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def draw_aspect_fit_image(
    tex_id: int,
    aspect: float,
    uv0: tuple[float, float] = (0.0, 1.0),
    uv1: tuple[float, float] = (1.0, 0.0),
) -> None:
    """Draw a centered, aspect-ratio-preserving ImGui image filling available region."""
    avail = imgui.get_content_region_avail()
    aw = max(64.0, avail.x)
    ah = max(64.0, avail.y)
    safe_aspect = max(0.05, float(aspect))
    if aw / ah > safe_aspect:
        img_h = ah
        img_w = img_h * safe_aspect
    else:
        img_w = aw
        img_h = img_w / safe_aspect
    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + (aw - img_w) * 0.5)
    imgui.image(imgui.ImTextureRef(tex_id), (img_w, img_h), uv0=uv0, uv1=uv1)
