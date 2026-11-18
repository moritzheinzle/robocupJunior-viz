"""Hub client & GUI workspace for live Raspberry Pi libcamera calibration."""

from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from imgui_bundle import imgui

from .fisheye_rig import FisheyeParams


@dataclass
class PiCalibState:
    host: str = "robobert"
    port: int = 8766
    remote_dir: str = "~/rcj-calib"
    camera: int = 0
    res_idx: int = 0  # 0=640x480, 1=800x600, 2=1280x720
    cols: int = 9
    rows: int = 6
    square_mm: float = 25.0
    model_idx: int = 0  # 0=fisheye, 1=pinhole
    detect_overlay: bool = True
    auto_capture: bool = False
    auto_interval_s: float = 1.5

    connected: bool = False
    captured_count: int = 0
    last_detected: bool = False
    last_rms: float | None = None
    last_fov: float | None = None
    status_msg: str = "Not connected. Deploy or Connect to robobert."
    stream_glo: int = 0
    stream_aspect: float = 4.0 / 3.0

    # Thread-safe frame handoff to OpenGL render thread
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _latest_rgb: np.ndarray | None = field(default=None, repr=False)
    _frame_dirty: bool = field(default=False, repr=False)
    _polling: bool = field(default=False, repr=False)
    _poll_thread: threading.Thread | None = field(default=None, repr=False)
    _last_auto_ts: float = field(default=0.0, repr=False)

    @property
    def base_url(self) -> str:
        return f"http://{self.host.strip()}:{int(self.port)}"

    @property
    def resolution(self) -> tuple[int, int]:
        return ((640, 480), (800, 600), (1280, 720))[max(0, min(2, self.res_idx))]

    @property
    def model_name(self) -> str:
        return "fisheye" if self.model_idx == 0 else "pinhole"

    def pop_latest_rgb(self) -> np.ndarray | None:
        with self._lock:
            if not self._frame_dirty or self._latest_rgb is None:
                return None
            self._frame_dirty = False
            return self._latest_rgb


def _http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 2.5) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def push_pi_config(state: PiCalibState) -> None:
    """Send current GUI camera/checkerboard settings to the Pi server."""
    w, h = state.resolution
    payload = {
        "camera": int(state.camera),
        "width": w,
        "height": h,
        "cols": int(state.cols),
        "rows": int(state.rows),
        "square_mm": float(state.square_mm),
        "model": state.model_name,
        "detect_overlay": bool(state.detect_overlay),
    }

    def _worker() -> None:
        try:
            _http_json(f"{state.base_url}/config", method="POST", payload=payload, timeout=2.0)
        except Exception as exc:
            state.status_msg = f"Config sync err: {exc}"

    threading.Thread(target=_worker, daemon=True).start()


def capture_pi_frame(state: PiCalibState, force: bool = False) -> None:
    def _worker() -> None:
        try:
            res = _http_json(f"{state.base_url}/capture", method="POST", payload={"force": force}, timeout=2.5)
            state.captured_count = int(res.get("captured_count", state.captured_count))
            state.status_msg = f"Captured {res.get('file', '')} ({state.captured_count} total)"
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            state.status_msg = f"Capture skipped: {body or exc.reason}"
        except Exception as exc:
            state.status_msg = f"Capture err: {exc}"

    threading.Thread(target=_worker, daemon=True).start()


def clear_pi_frames(state: PiCalibState) -> None:
    def _worker() -> None:
        try:
            res = _http_json(f"{state.base_url}/clear", method="POST", payload={}, timeout=2.5)
            state.captured_count = int(res.get("captured_count", 0))
            state.status_msg = f"Cleared {res.get('removed', 0)} frames"
        except Exception as exc:
            state.status_msg = f"Clear err: {exc}"

    threading.Thread(target=_worker, daemon=True).start()


def calibrate_and_apply_pi(
    state: PiCalibState,
    fisheye: FisheyeParams,
    save_json_path: Path,
) -> None:
    def _worker() -> None:
        try:
            state.status_msg = "Calibrating on Pi..."
            res = _http_json(f"{state.base_url}/calibrate", method="POST", payload={}, timeout=30.0)
            cal = res.get("calibration")
            if not res.get("ok") or not cal:
                state.status_msg = f"Calib failed: {res.get('error', 'unknown')}"
                return
            save_json_path.parent.mkdir(parents=True, exist_ok=True)
            save_json_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
            fisheye.load_calibration_json(save_json_path)
            state.last_rms = float(cal.get("rms_px", 0.0))
            state.last_fov = float(cal.get("fov_deg", fisheye.fov_deg))
            state.status_msg = (
                f"Applied! RMS={state.last_rms:.3f} px, FOV={state.last_fov:.1f} deg -> {save_json_path}"
            )
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            state.status_msg = f"Calib err: {body or exc.reason}"
        except Exception as exc:
            state.status_msg = f"Calib err: {exc}"

    threading.Thread(target=_worker, daemon=True).start()


def start_pi_stream_polling(state: PiCalibState) -> None:
    if state._polling:
        return
    state._polling = True
    state.status_msg = f"Connecting to {state.base_url}..."

    def _poll() -> None:
        last_status_t = 0.0
        while state._polling:
            now = time.monotonic()
            if now - last_status_t >= 0.35:
                last_status_t = now
                try:
                    st = _http_json(f"{state.base_url}/status", method="GET", timeout=1.5)
                    state.connected = True
                    state.captured_count = int(st.get("captured_count", 0))
                    state.last_detected = bool(st.get("last_detected", False))
                    if st.get("last_rms") is not None:
                        state.last_rms = float(st["last_rms"])
                    if st.get("error"):
                        state.status_msg = f"Pi cam error: {st['error']}"
                    elif state.status_msg.startswith("Connecting"):
                        state.status_msg = f"Connected to {state.base_url}"

                    if (
                        state.auto_capture
                        and state.last_detected
                        and (now - state._last_auto_ts) >= max(0.5, state.auto_interval_s)
                    ):
                        state._last_auto_ts = now
                        capture_pi_frame(state, force=False)
                except Exception as exc:
                    state.connected = False
                    state.status_msg = f"Disconnected ({exc})"
                    time.sleep(0.6)
                    continue

            try:
                req = urllib.request.Request(f"{state.base_url}/frame.jpg", method="GET")
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    jpg = resp.read()
                arr = np.frombuffer(jpg, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    rgb = np.ascontiguousarray(np.flipud(rgb))
                    with state._lock:
                        state._latest_rgb = rgb
                        state._frame_dirty = True
                        state.stream_aspect = rgb.shape[1] / max(float(rgb.shape[0]), 1.0)
            except Exception:
                pass
            time.sleep(0.05)

    t = threading.Thread(target=_poll, daemon=True)
    state._poll_thread = t
    t.start()


def stop_pi_stream_polling(state: PiCalibState) -> None:
    state._polling = False
    state.connected = False
    state.status_msg = "Disconnected."


def deploy_and_start_on_pi(state: PiCalibState, root_dir: Path) -> None:
    """Run deploy.sh and start pi_libcamera_calib.py --serve over SSH, then start polling."""
    deploy_sh = root_dir / "deploy.sh"
    host = state.host.strip()
    rdir = state.remote_dir.strip()
    port = int(state.port)
    w, h = state.resolution

    def _worker() -> None:
        try:
            state.status_msg = f"Deploying to {host}..."
            subprocess.run(["bash", str(deploy_sh), host, rdir], check=True, capture_output=True, text=True)
            state.status_msg = f"Starting libcamera stream on {host}:{port}..."
            remote_cmd = (
                f"pkill -f pi_libcamera_calib.py || true; "
                f"nohup python3 {rdir}/pi_libcamera_calib.py --serve --port {port} "
                f"--camera {state.camera} --width {w} --height {h} "
                f"--cols {state.cols} --rows {state.rows} --square-mm {state.square_mm} "
                f"--model {state.model_name} --board-dir {rdir}/calib_boards "
                f"--out {rdir}/fisheye_calib.json > {rdir}/calib_server.log 2>&1 < /dev/null &"
            )
            subprocess.run(["ssh", "-o", "ConnectTimeout=5", host, remote_cmd], check=True, capture_output=True, text=True)
            time.sleep(0.8)
            start_pi_stream_polling(state)
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or exc.stdout or str(exc)).strip()
            state.status_msg = f"SSH/Deploy failed: {err}"
        except Exception as exc:
            state.status_msg = f"Deploy err: {exc}"

    threading.Thread(target=_worker, daemon=True).start()


def draw_pi_calib_tab(
    state: PiCalibState,
    fisheye: FisheyeParams,
    calib_json_path: str,
    root_dir: Path,
) -> None:
    """Render the Pi Calib workspace (controls on left, live libcamera stream on right)."""
    avail = imgui.get_content_region_avail()
    left_w = min(380.0, max(300.0, avail.x * 0.30))

    imgui.begin_child("##PiCalibLeft", (left_w, 0.0), imgui.ChildFlags_.borders)
    imgui.text("Raspberry Pi libcamera Calibration")
    imgui.separator()

    _, state.host = imgui.input_text("SSH / Host##pi", state.host)
    _, state.port = imgui.input_int("Stream Port##pi", state.port)
    _, state.remote_dir = imgui.input_text("Remote Dir##pi", state.remote_dir)

    if imgui.button("Deploy & Start on Pi", (-1, 28.0)):
        deploy_and_start_on_pi(state, root_dir)

    btn_w = (imgui.get_content_region_avail().x - 8.0) * 0.5
    if not state._polling:
        if imgui.button("Connect Stream", (btn_w, 26.0)):
            start_pi_stream_polling(state)
    else:
        if imgui.button("Disconnect", (btn_w, 26.0)):
            stop_pi_stream_polling(state)
    imgui.same_line()
    if imgui.button("Push Settings", (btn_w, 26.0)):
        push_pi_config(state)

    imgui.separator()
    imgui.text("Camera & Checkerboard Settings")
    changed = False
    c_cam, state.camera = imgui.combo("Camera##pi", state.camera, ["Camera 0", "Camera 1"])
    changed |= c_cam
    c_res, state.res_idx = imgui.combo("Resolution##pi", state.res_idx, ["640 x 480", "800 x 600", "1280 x 720"])
    changed |= c_res
    c_col, state.cols = imgui.slider_int("Inner Cols##pi", state.cols, 4, 15)
    changed |= c_col
    c_row, state.rows = imgui.slider_int("Inner Rows##pi", state.rows, 3, 12)
    changed |= c_row
    c_sq, state.square_mm = imgui.slider_float("Square Size##pi", state.square_mm, 5.0, 60.0, "%.1f mm")
    changed |= c_sq
    c_mod, state.model_idx = imgui.combo("Lens Model##pi", state.model_idx, ["Fisheye (Kannala-Brandt)", "Pinhole"])
    changed |= c_mod
    c_ov, state.detect_overlay = imgui.checkbox("Live Corner Overlay##pi", state.detect_overlay)
    changed |= c_ov

    if changed and state.connected:
        push_pi_config(state)

    imgui.separator()
    imgui.text("Capture & Calibrate")
    badge_col = (0.18, 0.78, 0.45, 1.0) if state.last_detected else (0.75, 0.55, 0.15, 1.0)
    imgui.text_colored(
        badge_col,
        f"Corners: {'FOUND' if state.last_detected else 'Searching...'}  |  Saved: {state.captured_count}",
    )

    if imgui.button("Capture Frame (Space)", (-1, 30.0)):
        capture_pi_frame(state, force=False)
    if not imgui.get_io().want_capture_keyboard and imgui.is_key_pressed(imgui.Key.space, False):
        capture_pi_frame(state, force=False)

    _, state.auto_capture = imgui.checkbox("Auto-Capture when detected", state.auto_capture)
    if state.auto_capture:
        _, state.auto_interval_s = imgui.slider_float("Interval##pi", state.auto_interval_s, 0.5, 5.0, "%.1f s")

    if imgui.button("Force Capture", (btn_w, 24.0)):
        capture_pi_frame(state, force=True)
    imgui.same_line()
    if imgui.button("Clear Frames", (btn_w, 24.0)):
        clear_pi_frames(state)

    imgui.spacing()
    imgui.push_style_color(imgui.Col_.button, (0.01, 0.52, 0.78, 1.0))
    if imgui.button("Calibrate & Apply to Sim", (-1, 34.0)):
        calibrate_and_apply_pi(state, fisheye, root_dir / calib_json_path.strip())
    imgui.pop_style_color()

    if state.last_rms is not None:
        imgui.text(f"Last RMS: {state.last_rms:.4f} px")
    if state.last_fov is not None:
        imgui.text(f"Calibrated FOV: {state.last_fov:.1f} deg")
    imgui.text_wrapped(state.status_msg)
    imgui.end_child()

    imgui.same_line()

    imgui.begin_child("##PiCalibRight", (0.0, 0.0), imgui.ChildFlags_.borders)
    imgui.text(f"Pi libcamera Livestream ({state.base_url})")
    imgui.separator()
    if state.stream_glo == 0:
        imgui.text_disabled("Waiting for stream frames... Click 'Deploy & Start on Pi' or 'Connect Stream'.")
    else:
        ravail = imgui.get_content_region_avail()
        aw = max(64.0, ravail.x)
        ah = max(64.0, ravail.y)
        aspect = state.stream_aspect
        if aw / ah > aspect:
            img_h = ah
            img_w = img_h * aspect
        else:
            img_w = aw
            img_h = img_w / aspect
        cur_x = imgui.get_cursor_pos_x()
        imgui.set_cursor_pos_x(cur_x + (aw - img_w) * 0.5)
        imgui.image(imgui.ImTextureRef(state.stream_glo), (img_w, img_h), uv0=(0, 1), uv1=(1, 0))
    imgui.end_child()
