"""Shared SSH/SCP transport and persistent keep-alive HTTP client (no UI imports)."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any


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
    batch_mode: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run a command over SSH with standard ConnectTimeout options (``batch_mode``: never prompt for a password)."""
    opts = ["-o", f"ConnectTimeout={int(connect_timeout)}"]
    if batch_mode:
        opts += ["-o", "BatchMode=yes"]
    return subprocess.run(
        ["ssh", *opts, "--", host.strip(), remote_cmd],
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


CANCEL_GRACE_S = 2.0
MAX_LINE_CHARS = 2000
TAIL_LINES = 40


def run_streaming(
    argv: list[str],
    *,
    timeout: float,
    on_line: Callable[[str], None] | None = None,
    cancel: threading.Event | None = None,
    poll_s: float = 0.05,
) -> subprocess.CompletedProcess[str]:
    """Run ``argv`` (stdout+stderr merged) and hand every output line to ``on_line`` as it arrives.

    Memory is bounded: lines are cut at :data:`MAX_LINE_CHARS` and only the last :data:`TAIL_LINES` are kept for the
    returned ``stdout``. When ``cancel`` is set the process is terminated (killed after :data:`CANCEL_GRACE_S`) and the
    call returns with a negative return code. Raises :class:`subprocess.TimeoutExpired` after ``timeout`` seconds.
    """
    proc = subprocess.Popen(
        argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1
    )
    tail: deque[str] = deque(maxlen=TAIL_LINES)

    def pump() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")[:MAX_LINE_CHARS]
            tail.append(line)
            if on_line is not None:
                try:
                    on_line(line)
                except Exception:  # noqa: BLE001 - a broken logger must not kill the transfer
                    pass

    reader = threading.Thread(target=pump, name="stream-reader", daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                proc.wait(timeout=poll_s)
                break
            except subprocess.TimeoutExpired:
                pass
            if cancel is not None and cancel.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=CANCEL_GRACE_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                break
            if time.monotonic() >= deadline:
                proc.kill()
                proc.wait()
                reader.join(1.0)
                raise subprocess.TimeoutExpired(argv, timeout, output="\n".join(tail))
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        raise
    reader.join(2.0)
    return subprocess.CompletedProcess(argv, proc.returncode, "\n".join(tail), "")


def ssh_stream(
    target: str,
    remote_cmd: str,
    *,
    timeout: float = 15.0,
    on_line: Callable[[str], None] | None = None,
    cancel: threading.Event | None = None,
) -> subprocess.CompletedProcess[str]:
    """The real deploy transport for ssh: never prompts, streams output, honours ``cancel``."""
    argv = ["ssh", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", "--", target.strip(), remote_cmd]
    return run_streaming(argv, timeout=timeout, on_line=on_line, cancel=cancel)


def scp_stream(
    target: str,
    local_paths: list[Path | str],
    remote_dest: str,
    *,
    timeout: float = 30.0,
    on_line: Callable[[str], None] | None = None,
    cancel: threading.Event | None = None,
) -> subprocess.CompletedProcess[str]:
    """The real deploy transport for scp (``remote_dest`` is relative to the remote home or absolute)."""
    argv = [
        "scp", "-o", "ConnectTimeout=5", "-o", "BatchMode=yes", "--",
        *[str(p) for p in local_paths], f"{target.strip()}:{remote_dest}",
    ]
    return run_streaming(argv, timeout=timeout, on_line=on_line, cancel=cancel)
