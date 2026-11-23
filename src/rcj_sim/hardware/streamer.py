"""Remote control of the C++ ``rcj_vision_stream`` process over SSH (no UI state, no threads).

Every function takes the connection values explicitly and an injectable ``ssh`` transport
(``ssh(target, remote_cmd, *, timeout) -> CompletedProcess``), so callers decide which host is contacted and tests
never need a network. The host is validated (:mod:`robot_config`) and all remote paths are quoted.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from .cm5_transport import ssh_run
from .robot_config import remote_path, ssh_target, validate_host

STREAM_MODES = ("json", "image", "both")
RES_PRESETS = {"640x480": (640, 480), "1296x972": (1296, 972), "320x240": (320, 240)}

SshTransport = Callable[..., "subprocess.CompletedProcess[str]"]


def ssh_batch(target: str, remote_cmd: str, *, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    """The real transport: ``ssh`` that never prompts (the server has no tty)."""
    return ssh_run(target, remote_cmd, timeout=timeout, batch_mode=True)

_KILL_OLD = (
    "killall rcj_vision_stream rpicam-vid 2>/dev/null || true; sleep 0.2; "
    "killall -9 rcj_vision_stream 2>/dev/null || true; "
    "ps -eo pid,args | awk '/pi_libcamera_calib\\.py/ && !/awk/ {print $1}' | xargs -r kill 2>/dev/null || true; "
    "sleep 0.2; "
)


@dataclass(frozen=True)
class StreamerOptions:
    port: int = 8090
    cam_idx: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    mode: str = "both"
    use_v4l2: bool = False


@dataclass(frozen=True)
class StreamerResult:
    ok: bool
    running: bool | None
    message: str
    output: str = ""
    log: str = ""


def build_start_command(remote_dir: str, o: StreamerOptions) -> str:
    if o.mode not in STREAM_MODES:
        raise ValueError(f"mode must be one of {STREAM_MODES}")
    v4l2 = " --v4l2" if o.use_v4l2 else ""
    return (
        f"{_KILL_OLD}cd {remote_path(remote_dir)}; "
        f"nohup ./rcj_vision_stream --mode {o.mode} --port {int(o.port)} "
        f"--cam {int(o.cam_idx)} --width {int(o.width)} --height {int(o.height)} --fps {int(o.fps)}{v4l2} "
        f"> rcj_vision_stream.log 2>&1 < /dev/null & sleep 1.0; pidof rcj_vision_stream || true"
    )


def build_status_command(remote_dir: str) -> str:
    return (
        "pidof rcj_vision_stream || echo '__NOT_RUNNING__'; "
        f"echo '--- LOG ---'; tail -n 25 {remote_path(remote_dir)}/rcj_vision_stream.log 2>/dev/null || true"
    )


STOP_COMMAND = "killall rcj_vision_stream 2>/dev/null || true"


def _has_pid(text: str) -> bool:
    """``pidof`` output only: the last line is all PIDs, so numbers inside an error message never count."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return bool(lines) and all(t.isdigit() for t in lines[-1].split())


def start_streamer(
    host: str, user: str, remote_dir: str, opts: StreamerOptions, *, ssh: SshTransport = ssh_batch, timeout: float = 15.0
) -> StreamerResult:
    target = ssh_target(validate_host(host, allow_empty=False), user)
    res = ssh(target, build_start_command(remote_dir, opts), timeout=timeout)
    stdout = (res.stdout or "").strip()
    out = stdout or (res.stderr or "").strip()
    running = res.returncode == 0 and _has_pid(stdout)
    return StreamerResult(
        running,
        running,
        f"Started rcj_vision_stream (PID {out})." if running else f"Start failed: {out or 'no PID reported'}",
        out,
    )


def stop_streamer(host: str, user: str, *, ssh: SshTransport = ssh_batch, timeout: float = 10.0) -> StreamerResult:
    target = ssh_target(validate_host(host, allow_empty=False), user)
    res = ssh(target, STOP_COMMAND, timeout=timeout)
    if res.returncode == 0:
        return StreamerResult(True, False, "Stopped rcj_vision_stream.")
    err = (res.stderr or "").strip()
    return StreamerResult(False, None, f"Stop failed: {err}", err)


def refresh_streamer(
    host: str, user: str, remote_dir: str, *, ssh: SshTransport = ssh_batch, timeout: float = 10.0
) -> StreamerResult:
    target = ssh_target(validate_host(host, allow_empty=False), user)
    res = ssh(target, build_status_command(remote_dir), timeout=timeout)
    if res.returncode != 0:  # the remote command always exits 0, so this is ssh itself: the state is unknown
        err = (res.stderr or "").strip()
        return StreamerResult(False, None, f"Status check failed: {err or f'ssh exit {res.returncode}'}", err)
    parts =(res.stdout or "").strip().split("--- LOG ---", 1)
    running = _has_pid(parts[0])
    return StreamerResult(
        True,
        running,
        "Process running." if running else "Process not running.",
        parts[0].strip(),
        parts[1].strip() if len(parts) > 1 else "",
    )
