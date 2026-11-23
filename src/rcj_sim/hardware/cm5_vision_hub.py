"""CM5 C++20 Vision Streamer (rcj_vision_stream) hub state and SSH/HTTP control (ImGui drawing lives in ui/panels/robot_imgui.py)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import shlex
import threading
import time

import cv2
import numpy as np

from ..vision.cpp_export import deploy_vision_cpp_to_cm5
from ..vision.graph import VisionGraph
from .cm5_transport import (
    AsyncHostResolver,
    PersistentHttpClient,
    resolve_ssh_host,
    ssh_run,
)

STREAM_MODES = ("json", "image", "both")
STREAM_MODE_LABELS = [
    "json (Zero-JPEG, Results Only)",
    "image (Annotated MJPEG/JPEG Only)",
    "both (JSON + Annotated Image)",
]
RES_PRESETS = [(640, 480), (1296, 972), (320, 240)]
RES_LABELS = ["640 x 480", "1296 x 972", "320 x 240"]


@dataclass
class CM5VisionState:
    host: str = "robobert"
    port: int = 8090
    remote_dir: str = "~/rcj-vision"
    cam_idx: int = 0
    res_idx: int = 0
    fps: int = 30
    use_v4l2: bool = False
    mode_idx: int = 2  # 0=json, 1=image, 2=both

    connected: bool = False
    remote_running: bool | None = None
    seq: int = 0
    has_victim: bool = False
    cnn_label: str = ""
    cog_result: str = ""
    proc_ms: float = 0.0
    stream_fps: float = 0.0
    last_json_raw: str = ""
    remote_log: str = ""
    status_msg: str = "Ready. Deploy current Vision graph or Start/Connect."
    busy: bool = False

    stream_glo: int = 0
    stream_aspect: float = 4.0 / 3.0

    _host_resolver: AsyncHostResolver = field(default_factory=AsyncHostResolver, repr=False)
    _http: PersistentHttpClient = field(default_factory=PersistentHttpClient, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _latest_rgb: np.ndarray | None = field(default=None, repr=False)
    _frame_dirty: bool = field(default=False, repr=False)
    _polling: bool = field(default=False, repr=False)
    _poll_thread: threading.Thread | None = field(default=None, repr=False)

    @property
    def effective_host(self) -> str:
        return self._host_resolver.resolve(self.host)

    @property
    def base_url(self) -> str:
        return f"http://{self.effective_host}:{self.port}"

    def pop_latest_rgb(self) -> np.ndarray | None:
        with self._lock:
            if not self._frame_dirty or self._latest_rgb is None:
                return None
            self._frame_dirty = False
            return self._latest_rgb.copy()


def _run_bg(state: CM5VisionState, label: str, fn) -> None:
    if state.busy:
        return
    state.busy = True
    state.status_msg = label

    def _worker() -> None:
        try:
            fn()
        except Exception as exc:
            state.status_msg = f"Error: {exc}"
        finally:
            state.busy = False

    threading.Thread(target=_worker, daemon=True).start()


def deploy_and_compile_cm5_vision(state: CM5VisionState, graph: VisionGraph, root_dir: Path) -> None:
    def _task() -> None:
        msg = deploy_vision_cpp_to_cm5(graph, root_dir, host=state.host, remote_dir=state.remote_dir)
        state.status_msg = msg

    _run_bg(state, f"Deploying & compiling C++ pipeline on {state.host}...", _task)


def start_remote_cm5_vision(state: CM5VisionState) -> None:
    w, h = RES_PRESETS[state.res_idx % len(RES_PRESETS)]
    mode = STREAM_MODES[state.mode_idx % len(STREAM_MODES)]
    v4l2_flag = " --v4l2" if state.use_v4l2 else ""
    q_rdir = shlex.quote(state.remote_dir.strip())

    def _task() -> None:
        cmd = (
            f"killall rcj_vision_stream rpicam-vid 2>/dev/null || true; sleep 0.2; "
            f"killall -9 rcj_vision_stream 2>/dev/null || true; "
            f"ps -eo pid,args | awk '/pi_libcamera_calib\\.py/ && !/awk/ {{print $1}}' | xargs -r kill 2>/dev/null || true; "
            f"sleep 0.2; cd {q_rdir}; "
            f"nohup ./rcj_vision_stream --mode {mode} --port {int(state.port)} "
            f"--cam {int(state.cam_idx)} --width {int(w)} --height {int(h)} --fps {int(state.fps)}{v4l2_flag} "
            f"> rcj_vision_stream.log 2>&1 < /dev/null & sleep 1.0; pidof rcj_vision_stream || true"
        )
        res = ssh_run(state.host, cmd, timeout=15)
        out = (res.stdout or res.stderr).strip()
        state.remote_running = any(tok.isdigit() for tok in out.split())
        state.status_msg = f"Started rcj_vision_stream (PID {out})." if state.remote_running else f"Start failed: {out}"

    _run_bg(state, f"Starting rcj_vision_stream ({mode}) on {state.host}...", _task)


def stop_remote_cm5_vision(state: CM5VisionState) -> None:
    def _task() -> None:
        res = ssh_run(state.host, "killall rcj_vision_stream 2>/dev/null || true", timeout=10)
        if res.returncode == 0:
            state.remote_running = False
            state.connected = False
            state.status_msg = "Stopped rcj_vision_stream on CM5."
        else:
            state.status_msg = f"Stop err: {res.stderr.strip()}"

    _run_bg(state, f"Stopping rcj_vision_stream on {state.host}...", _task)


def refresh_remote_cm5_status(state: CM5VisionState) -> None:
    q_rdir = shlex.quote(state.remote_dir.strip())

    def _task() -> None:
        cmd = (
            f"pidof rcj_vision_stream || echo '__NOT_RUNNING__'; "
            f"echo '--- LOG ---'; tail -n 25 {q_rdir}/rcj_vision_stream.log 2>/dev/null || true"
        )
        res = ssh_run(state.host, cmd, timeout=10)
        txt = res.stdout.strip()
        parts = txt.split("--- LOG ---", 1)
        proc_part = parts[0].strip()
        state.remote_running = "__NOT_RUNNING__" not in proc_part and any(t.isdigit() for t in proc_part.split())
        state.remote_log = parts[1].strip() if len(parts) > 1 else ""
        state.status_msg = "Process running on CM5." if state.remote_running else "Process not running on CM5."

    _run_bg(state, f"Checking process & log on {state.host}...", _task)


def push_cm5_vision_mode(state: CM5VisionState) -> None:
    mode = STREAM_MODES[state.mode_idx % len(STREAM_MODES)]
    host = state.effective_host
    port = int(state.port)

    def _task() -> None:
        client = PersistentHttpClient()
        try:
            body_b, _ = client.get_bytes(host, port, f"/config?mode={mode}", timeout=2.0)
            body = body_b.decode("utf-8", errors="replace")
            state.status_msg = f"Mode -> {mode} ({body.strip()})"
        except Exception as exc:
            state.status_msg = f"Mode switch err: {exc}"
        finally:
            client.close()

    threading.Thread(target=_task, daemon=True).start()


def start_cm5_vision_polling(state: CM5VisionState) -> None:
    if state._polling:
        return
    state._polling = True
    state.status_msg = f"Connecting to {state.base_url}..."

    def _poll() -> None:
        http_client = state._http
        while state._polling:
            host = state.effective_host
            port = int(state.port)
            base = f"http://{host}:{port}"
            try:
                data, raw = http_client.get_json(host, port, "/result.json", timeout=1.5)
                state.connected = True
                state.last_json_raw = raw.strip()
                state.seq = int(data.get("seq", state.seq))
                state.has_victim = bool(data.get("has_victim", False))
                state.cnn_label = str(data.get("cnn", ""))
                state.cog_result = str(data.get("cog", ""))
                state.proc_ms = float(data.get("proc_ms", 0.0))
                state.stream_fps = float(data.get("fps", 0.0))

                if state.mode_idx != 0:
                    jbytes, _ = http_client.get_bytes(host, port, "/frame.jpg", timeout=1.5)
                    if jbytes:
                        arr = np.frombuffer(jbytes, dtype=np.uint8)
                        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if bgr is not None:
                            rgb = cv2.cvtColor(cv2.flip(bgr, 0), cv2.COLOR_BGR2RGB)
                            h, w = rgb.shape[:2]
                            with state._lock:
                                state._latest_rgb = rgb
                                state._frame_dirty = True
                                state.stream_aspect = w / max(1.0, float(h))
                time.sleep(0.03)
            except Exception as exc:
                state.connected = False
                state.status_msg = f"Waiting for {base}: {exc}"
                time.sleep(0.6)
        http_client.close()

    state._poll_thread = threading.Thread(target=_poll, daemon=True)
    state._poll_thread.start()


def stop_cm5_vision_polling(state: CM5VisionState) -> None:
    state._polling = False
    state.connected = False
    if state._poll_thread is not None and state._poll_thread.is_alive():
        state._poll_thread.join(timeout=1.0)
    state._poll_thread = None
    state._http.close()


__all__ = [
    "CM5VisionState",
    "RES_LABELS",
    "RES_PRESETS",
    "STREAM_MODES",
    "STREAM_MODE_LABELS",
    "deploy_and_compile_cm5_vision",
    "push_cm5_vision_mode",
    "refresh_remote_cm5_status",
    "resolve_ssh_host",
    "start_cm5_vision_polling",
    "start_remote_cm5_vision",
    "stop_cm5_vision_polling",
    "stop_remote_cm5_vision",
]
