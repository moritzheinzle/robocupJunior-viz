"""CM5 C++20 Vision Streamer (rcj_vision_stream) hub state, SSH/HTTP control & ImGui UI."""

from __future__ import annotations
from dataclasses import dataclass, field
import json
from pathlib import Path
import shlex
import subprocess
import threading
import time
import urllib.request

import cv2
import numpy as np
from imgui_bundle import imgui

from .pi_calib_hub import resolve_ssh_host
from .vision_cpp_export import deploy_vision_cpp_to_cm5
from .vision_pipeline import VisionGraph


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

    _resolved_host: str = field(default="", repr=False)
    _resolved_for: str = field(default="", repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _latest_rgb: np.ndarray | None = field(default=None, repr=False)
    _frame_dirty: bool = field(default=False, repr=False)
    _polling: bool = field(default=False, repr=False)
    _poll_thread: threading.Thread | None = field(default=None, repr=False)

    @property
    def effective_host(self) -> str:
        h = self.host.strip()
        if self._resolved_for != h:
            self._resolved_for = h
            self._resolved_host = h
            if h and h not in ("127.0.0.1", "localhost"):
                def _bg(target=h) -> None:
                    res = resolve_ssh_host(target)
                    if self._resolved_for == target:
                        self._resolved_host = res
                threading.Thread(target=_bg, daemon=True).start()
        return self._resolved_host or h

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
        res = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=5", "--", state.host.strip(), cmd],
            capture_output=True, text=True, timeout=15,
        )
        out = (res.stdout or res.stderr).strip()
        state.remote_running = any(tok.isdigit() for tok in out.split())
        state.status_msg = f"Started rcj_vision_stream (PID {out})." if state.remote_running else f"Start failed: {out}"

    _run_bg(state, f"Starting rcj_vision_stream ({mode}) on {state.host}...", _task)


def stop_remote_cm5_vision(state: CM5VisionState) -> None:
    def _task() -> None:
        res = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=5", "--", state.host.strip(), "killall rcj_vision_stream 2>/dev/null || true"],
            capture_output=True, text=True, timeout=10,
        )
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
        res = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=5", "--", state.host.strip(), cmd],
            capture_output=True, text=True, timeout=10,
        )
        txt = res.stdout.strip()
        parts = txt.split("--- LOG ---", 1)
        proc_part = parts[0].strip()
        state.remote_running = "__NOT_RUNNING__" not in proc_part and any(t.isdigit() for t in proc_part.split())
        state.remote_log = parts[1].strip() if len(parts) > 1 else ""
        state.status_msg = "Process running on CM5." if state.remote_running else "Process not running on CM5."

    _run_bg(state, f"Checking process & log on {state.host}...", _task)


def push_cm5_vision_mode(state: CM5VisionState) -> None:
    mode = STREAM_MODES[state.mode_idx % len(STREAM_MODES)]
    url = f"{state.base_url}/config?mode={mode}"

    def _task() -> None:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            state.status_msg = f"Mode -> {mode} ({body.strip()})"
        except Exception as exc:
            state.status_msg = f"Mode switch err: {exc}"

    threading.Thread(target=_task, daemon=True).start()


def start_cm5_vision_polling(state: CM5VisionState) -> None:
    if state._polling:
        return
    state._polling = True
    state.status_msg = f"Connecting to {state.base_url}..."

    def _poll() -> None:
        while state._polling:
            base = state.base_url
            try:
                with urllib.request.urlopen(f"{base}/result.json", timeout=1.5) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw)
                state.connected = True
                state.last_json_raw = raw.strip()
                state.seq = int(data.get("seq", state.seq))
                state.has_victim = bool(data.get("has_victim", False))
                state.cnn_label = str(data.get("cnn", ""))
                state.cog_result = str(data.get("cog", ""))
                state.proc_ms = float(data.get("proc_ms", 0.0))
                state.stream_fps = float(data.get("fps", 0.0))

                if state.mode_idx != 0:
                    with urllib.request.urlopen(f"{base}/frame.jpg", timeout=1.5) as jresp:
                        jbytes = jresp.read()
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

    state._poll_thread = threading.Thread(target=_poll, daemon=True)
    state._poll_thread.start()


def stop_cm5_vision_polling(state: CM5VisionState) -> None:
    state._polling = False
    state.connected = False
    if state._poll_thread is not None and state._poll_thread.is_alive():
        state._poll_thread.join(timeout=1.0)
    state._poll_thread = None


def draw_cm5_vision_panel(
    state: CM5VisionState,
    vision_graph: VisionGraph,
    root_dir: Path,
) -> None:
    """Render the C++20 Vision Streamer (port 8090) management & telemetry UI."""
    avail = imgui.get_content_region_avail()
    left_w = min(400.0, max(310.0, avail.x * 0.33))

    imgui.begin_child("##CM5VisLeft", (left_w, 0.0), imgui.ChildFlags_.borders)
    imgui.text("C++20 Vision Streamer (rcj_vision_stream)")
    imgui.separator()

    _, state.host = imgui.input_text("SSH / Host##cm5v", state.host)
    _, state.port = imgui.input_int("HTTP Port##cm5v", state.port)
    _, state.remote_dir = imgui.input_text("Remote Dir##cm5v", state.remote_dir)

    imgui.separator()
    imgui.text("Deploy & Process Control")
    imgui.begin_disabled(state.busy)
    if imgui.button("Deploy & Compile Vision Graph", (-1, 28.0)):
        deploy_and_compile_cm5_vision(state, vision_graph, root_dir)

    half_w = (imgui.get_content_region_avail().x - 8.0) * 0.5
    imgui.push_style_color(imgui.Col_.button, (0.14, 0.58, 0.34, 1.0))
    imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
    if imgui.button("Start Streamer##cm5v", (half_w, 26.0)):
        start_remote_cm5_vision(state)
    imgui.pop_style_color(2)
    imgui.same_line()
    imgui.push_style_color(imgui.Col_.button, (0.76, 0.20, 0.20, 1.0))
    imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
    if imgui.button("Stop Streamer##cm5v", (half_w, 26.0)):
        stop_remote_cm5_vision(state)
    imgui.pop_style_color(2)

    if imgui.button("Refresh Process & Log##cm5v", (-1, 24.0)):
        refresh_remote_cm5_status(state)
    imgui.end_disabled()

    imgui.separator()
    imgui.text("Stream Mode & Camera Args")
    c_mode, state.mode_idx = imgui.combo("Mode##cm5v", state.mode_idx, STREAM_MODE_LABELS)
    if c_mode and state.connected:
        push_cm5_vision_mode(state)
    _, state.cam_idx = imgui.input_int("Cam Index##cm5v", state.cam_idx)
    _, state.res_idx = imgui.combo("Resolution##cm5v", state.res_idx, RES_LABELS)
    _, state.fps = imgui.slider_int("FPS##cm5v", int(state.fps), 5, 60, "%d fps")
    _, state.use_v4l2 = imgui.checkbox("Force V4L2 (--v4l2)##cm5v", state.use_v4l2)

    imgui.separator()
    if not state._polling:
        if imgui.button("Connect Telemetry & Feed##cm5v", (-1, 28.0)):
            start_cm5_vision_polling(state)
    else:
        if imgui.button("Disconnect Telemetry##cm5v", (-1, 28.0)):
            stop_cm5_vision_polling(state)

    imgui.separator()
    badge_col = (0.18, 0.78, 0.45, 1.0) if state.connected else (0.75, 0.55, 0.15, 1.0)
    imgui.text_colored(badge_col, "HTTP: ONLINE" if state.connected else "HTTP: Offline")
    if state.remote_running is not None:
        imgui.same_line()
        rcol = (0.18, 0.78, 0.45, 1.0) if state.remote_running else (0.85, 0.30, 0.30, 1.0)
        imgui.text_colored(rcol, "| Proc: RUNNING" if state.remote_running else "| Proc: STOPPED")

    imgui.text(f"FPS: {state.stream_fps:.1f}   |   Infer: {state.proc_ms:.2f} ms   |   Seq: {state.seq}")
    v_col = (0.20, 0.90, 0.45, 1.0) if state.has_victim else (0.65, 0.65, 0.65, 1.0)
    imgui.text_colored(v_col, f"Victim: {'YES' if state.has_victim else 'NO'}")
    imgui.text(f"CNN: {state.cnn_label or '-'}")
    imgui.text(f"Cognitive: {state.cog_result or '-'}")
    imgui.separator()
    imgui.text_wrapped(state.status_msg)
    imgui.end_child()

    imgui.same_line()

    imgui.begin_child("##CM5VisRight", (0.0, 0.0), imgui.ChildFlags_.borders)
    imgui.text(f"CM5 Vision Output ({state.base_url})")
    imgui.separator()
    ravail = imgui.get_content_region_avail()
    log_h = 150.0
    feed_h = max(120.0, ravail.y - log_h - 10.0)

    imgui.begin_child("##CM5VisFeed", (0.0, feed_h), imgui.ChildFlags_.none)
    if state.mode_idx == 0:
        imgui.text_disabled("Mode is 'json' (zero-JPEG overhead). Switch to 'image' or 'both' to preview frames.")
    elif state.stream_glo == 0:
        imgui.text_disabled("Waiting for /frame.jpg... Click 'Connect Telemetry & Feed'.")
    else:
        aw = max(64.0, imgui.get_content_region_avail().x)
        ah = max(64.0, imgui.get_content_region_avail().y)
        aspect = state.stream_aspect
        if aw / ah > aspect:
            img_h = ah
            img_w = img_h * aspect
        else:
            img_w = aw
            img_h = img_w / aspect
        imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + (aw - img_w) * 0.5)
        imgui.image(imgui.ImTextureRef(state.stream_glo), (img_w, img_h), uv0=(0, 1), uv1=(1, 0))
    imgui.end_child()

    imgui.separator()
    imgui.text("Latest /result.json & Remote Log:")
    if state.last_json_raw:
        imgui.text_wrapped(state.last_json_raw)
    if state.remote_log:
        imgui.begin_child("##CM5VisLog", (0.0, 0.0), imgui.ChildFlags_.borders)
        imgui.text_unformatted(state.remote_log)
        imgui.end_child()
    imgui.end_child()
