"""Hub client & GUI workspace for live Raspberry Pi libcamera calibration."""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import threading
import time
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from imgui_bundle import imgui

from .fisheye_rig import FisheyeParams, calibrate_fisheye_from_checkerboards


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


@dataclass
class PiCalibState:
    host: str = "robobert"
    port: int = 8766
    remote_dir: str = "~/rcj-calib"
    camera: int = 0
    res_idx: int = 0  # 0=640x480, 1=1296x972, 2=2592x1944
    target_fps: int = 15
    stream_fmt_idx: int = 0  # 0=YUV420 (Lossless), 1=MJPEG (Q=95)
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
    local_board_root: str = "assets/checkerboards"
    cpu_temp_c: float | None = None
    cpu_percent: float = 0.0
    cpu_load_1m: float = 0.0
    mem_used_mb: int = 0
    mem_total_mb: int = 0
    stream_fps: float = 0.0
    _confirm_power: str = ""

    _resolved_host: str = field(default="", repr=False)
    _resolved_for: str = field(default="", repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _latest_rgb: np.ndarray | None = field(default=None, repr=False)
    _latest_bgr: np.ndarray | None = field(default=None, repr=False)
    _frame_dirty: bool = field(default=False, repr=False)
    _frame_seq: int = field(default=0, repr=False)
    _polling: bool = field(default=False, repr=False)
    _poll_thread: threading.Thread | None = field(default=None, repr=False)
    _last_auto_ts: float = field(default=0.0, repr=False)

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
        return f"http://{self.effective_host}:{int(self.port)}"

    @property
    def resolution(self) -> tuple[int, int]:
        return ((640, 480), (1296, 972), (2592, 1944))[max(0, min(2, self.res_idx))]

    @property
    def model_name(self) -> str:
        return "fisheye" if self.model_idx == 0 else "pinhole"

    def board_dir(self, root_dir: Path) -> Path:
        d = root_dir / self.local_board_root / f"cam{self.camera}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def refresh_captured_count(self, root_dir: Path) -> int:
        d = self.board_dir(root_dir)
        cnt = sum(1 for p in d.iterdir() if p.is_file() and p.name.startswith("board_") and p.suffix == ".png")
        self.captured_count = cnt
        return cnt

    def pop_latest_rgb(self) -> np.ndarray | None:
        with self._lock:
            if not self._frame_dirty or self._latest_rgb is None:
                return None
            self._frame_dirty = False
            return self._latest_rgb

    def latest_bgr(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            if self._latest_bgr is None:
                return None, self._frame_seq
            return self._latest_bgr.copy(), self._frame_seq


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
        "fps": max(1, min(60, int(state.target_fps))),
        "format": "yuv420" if state.stream_fmt_idx == 0 else "mjpeg",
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


def capture_pi_frame(state: PiCalibState, root_dir: Path | None = None, force: bool = False) -> bool:
    """Save the latest decoded frame locally on the Hub for calibration."""
    with state._lock:
        bgr = None if state._latest_bgr is None else state._latest_bgr.copy()
        detected = state.last_detected
    if bgr is None:
        state.status_msg = "Capture skipped: no stream frame yet."
        return False
    if not detected and not force:
        state.status_msg = "Capture skipped: checkerboard not detected."
        return False
    base = root_dir if root_dir is not None else Path.cwd()
    bdir = state.board_dir(base)
    idx = state.refresh_captured_count(base)
    fname = bdir / f"board_{idx:03d}.png"
    cv2.imwrite(str(fname), bgr)
    state.captured_count = idx + 1
    state.status_msg = f"Captured {fname.name} ({state.captured_count} total)"
    return True


def clear_pi_frames(state: PiCalibState, root_dir: Path | None = None) -> None:
    base = root_dir if root_dir is not None else Path.cwd()
    bdir = state.board_dir(base)
    removed = 0
    for p in bdir.glob("board_*.png"):
        p.unlink(missing_ok=True)
        removed += 1
    state.captured_count = 0
    state.status_msg = f"Cleared {removed} frames."


def calibrate_and_apply_pi(
    state: PiCalibState,
    fisheye: FisheyeParams,
    save_json_path: Path,
    root_dir: Path | None = None,
) -> None:
    """Calibrate locally from saved Pi frames and apply to FisheyeParams."""
    base = root_dir if root_dir is not None else Path.cwd()
    bdir = state.board_dir(base)

    def _worker() -> None:
        try:
            state.status_msg = "Calibrating..."
            if state.model_idx == 0:
                res = calibrate_fisheye_from_checkerboards(
                    bdir,
                    int(state.cols),
                    int(state.rows),
                    float(state.square_mm) * 0.001,
                    fisheye,
                )
                w, h = state.resolution
                fisheye.save_calibration_json(save_json_path, w, h)
                state.last_rms = float(res["rms"])
                state.last_fov = float(fisheye.fov_deg)
            else:
                exts = {".png", ".jpg", ".jpeg", ".bmp"}
                paths = sorted(p for p in bdir.iterdir() if p.is_file() and p.suffix.lower() in exts)
                objp = np.zeros((state.cols * state.rows, 3), np.float32)
                objp[:, :2] = np.mgrid[0 : state.cols, 0 : state.rows].T.reshape(-1, 2) * (state.square_mm * 0.001)
                obj_pts, img_pts, img_size = [], [], None
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                for p in paths:
                    img = cv2.imread(str(p))
                    if img is None:
                        continue
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    img_size = (gray.shape[1], gray.shape[0])
                    ok, corners = cv2.findChessboardCorners(gray, (state.cols, state.rows))
                    if ok and corners is not None:
                        obj_pts.append(objp)
                        img_pts.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit))
                if len(obj_pts) < 3 or img_size is None:
                    raise RuntimeError(f"Need at least 3 valid views, found {len(obj_pts)}.")
                rms, k_mat, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, img_size, None, None)
                d_flat = dist.reshape(-1)
                fov_deg = float(math.degrees(2.0 * math.atan((img_size[1] * 0.5) / max(float(k_mat[1, 1]), 1.0))))
                payload = {
                    "fov_deg": round(fov_deg, 3),
                    "image_size": [int(img_size[0]), int(img_size[1])],
                    "K": k_mat.tolist(),
                    "D": [float(d_flat[i]) if i < len(d_flat) else 0.0 for i in range(4)],
                    "rms_px": round(float(rms), 4),
                }
                save_json_path.parent.mkdir(parents=True, exist_ok=True)
                save_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                fisheye.load_calibration_json(save_json_path)
                state.last_rms = float(rms)
                state.last_fov = float(fisheye.fov_deg)
            state.status_msg = (
                f"Applied! RMS={state.last_rms:.3f} px, FOV={state.last_fov:.1f} deg -> {save_json_path}"
            )
        except Exception as exc:
            state.status_msg = f"Calib err: {exc}"

    threading.Thread(target=_worker, daemon=True).start()


def start_pi_stream_polling(state: PiCalibState, root_dir: Path | None = None) -> None:
    if state._polling:
        return
    base = root_dir if root_dir is not None else Path.cwd()
    state.refresh_captured_count(base)
    state._polling = True
    state.status_msg = f"Connecting to {state.base_url}..."

    def _poll() -> None:
        last_status_t = 0.0
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.001)
        cb_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
        while state._polling:
            now = time.monotonic()
            if now - last_status_t >= 0.4:
                last_status_t = now
                try:
                    st = _http_json(f"{state.base_url}/status", method="GET", timeout=1.5)
                    state.connected = True
                    state.cpu_temp_c = None if st.get("cpu_temp_c") is None else float(st["cpu_temp_c"])
                    state.cpu_percent = float(st.get("cpu_percent", 0.0))
                    state.cpu_load_1m = float(st.get("cpu_load_1m", 0.0))
                    state.mem_used_mb = int(st.get("mem_used_mb", 0))
                    state.mem_total_mb = int(st.get("mem_total_mb", 0))
                    state.stream_fps = float(st.get("stream_fps", 0.0))
                    if st.get("error"):
                        state.status_msg = f"Pi cam error: {st['error']}"
                    elif state.status_msg.startswith(("Connecting", "Disconnected")):
                        state.status_msg = f"Connected to {state.base_url}"
                except Exception as exc:
                    state.connected = False
                    state.status_msg = f"Disconnected ({exc})"
                    time.sleep(0.6)
                    continue

            try:
                bgr = None
                if state.stream_fmt_idx == 0:
                    try:
                        req_y = urllib.request.Request(f"{state.base_url}/frame.yuv", method="GET")
                        with urllib.request.urlopen(req_y, timeout=1.5) as resp_y:
                            yw = int(resp_y.headers.get("X-Width", "640"))
                            yh = int(resp_y.headers.get("X-Height", "480"))
                            raw_yuv = zlib.decompress(resp_y.read())
                            yuv_mat = np.frombuffer(raw_yuv, dtype=np.uint8).reshape((yh * 3 // 2, yw))
                            bgr = cv2.cvtColor(yuv_mat, cv2.COLOR_YUV2BGR_I420)
                    except Exception:
                        bgr = None
                if bgr is None:
                    req = urllib.request.Request(f"{state.base_url}/frame.jpg", method="GET")
                    with urllib.request.urlopen(req, timeout=1.5) as resp:
                        jpg = resp.read()
                    arr = np.frombuffer(jpg, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is not None:
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    found, corners = cv2.findChessboardCorners(gray, (state.cols, state.rows), cb_flags)
                    vis = bgr.copy()
                    if found and corners is not None:
                        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
                        if state.detect_overlay:
                            cv2.drawChessboardCorners(vis, (state.cols, state.rows), corners, found)
                    state.last_detected = bool(found)

                    if (
                        state.auto_capture
                        and found
                        and (now - state._last_auto_ts) >= max(0.5, state.auto_interval_s)
                    ):
                        state._last_auto_ts = now
                        with state._lock:
                            state._latest_bgr = bgr
                        capture_pi_frame(state, root_dir=base, force=False)

                    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                    rgb = np.ascontiguousarray(np.flipud(rgb))
                    with state._lock:
                        state._latest_bgr = bgr
                        state._latest_rgb = rgb
                        state._frame_dirty = True
                        state._frame_seq += 1
                        state.stream_aspect = rgb.shape[1] / max(float(rgb.shape[0]), 1.0)
            except Exception:
                pass
            time.sleep(1.0 / max(1, min(60, int(state.target_fps))))

    t = threading.Thread(target=_poll, daemon=True)
    state._poll_thread = t
    t.start()


def stop_pi_stream_polling(state: PiCalibState) -> None:
    state._polling = False
    state.connected = False
    if state._poll_thread is not None and state._poll_thread.is_alive():
        state._poll_thread.join(timeout=1.0)
    state._poll_thread = None
    state.status_msg = "Disconnected."


def send_cm5_system_action(state: PiCalibState, action: str) -> None:
    """Send reboot, shutdown, or restart_stream to CM5 via HTTP /system (with SSH fallback)."""
    host = state.host.strip()

    def _worker() -> None:
        try:
            if state.connected:
                _http_json(f"{state.base_url}/system", method="POST", payload={"action": action}, timeout=3.0)
                state.status_msg = f"Sent '{action}' to CM5."
                if action in ("reboot", "shutdown"):
                    state.connected = False
                return
        except Exception:
            pass
        if action in ("reboot", "shutdown"):
            cmd = "sudo -n reboot" if action == "reboot" else "sudo -n poweroff"
            try:
                subprocess.run(["ssh", "-o", "ConnectTimeout=5", "--", host, cmd], check=True, capture_output=True, text=True, timeout=10)
                state.status_msg = f"Sent '{action}' via SSH to {host}."
                state.connected = False
            except Exception as exc:
                state.status_msg = f"{action} failed: {exc}"

    threading.Thread(target=_worker, daemon=True).start()


def deploy_and_start_on_pi(state: PiCalibState, root_dir: Path) -> None:
    """Run deploy.sh and start pi_libcamera_calib.py --serve over SSH, then start polling."""
    deploy_sh = root_dir / "deploy.sh"
    host = state.host.strip()
    rdir = state.remote_dir.strip()
    q_rdir = shlex.quote(rdir)
    port = int(state.port)
    w, h = state.resolution

    def _worker() -> None:
        try:
            state.status_msg = f"Deploying to {host}..."
            subprocess.run(["bash", str(deploy_sh), host, rdir], check=True, capture_output=True, text=True, timeout=60)
            state.status_msg = f"Starting libcamera stream on {host}:{port}..."
            # Stop previous server via PID file (never pkill -f, which can match the ssh bash -c line)
            remote_cmd = (
                f"if [ -f {q_rdir}/calib_server.pid ]; then kill $(cat {q_rdir}/calib_server.pid) 2>/dev/null || true; fi; "
                f"sleep 0.2; "
                f"setsid python3 {q_rdir}/pi_libcamera_calib.py --serve --port {port} "
                f"--camera {int(state.camera)} --width {int(w)} --height {int(h)} --fps {max(1, min(60, int(state.target_fps)))} "
                f"--format {'yuv420' if state.stream_fmt_idx == 0 else 'mjpeg'} "
                f"--cols {int(state.cols)} --rows {int(state.rows)} --square-mm {float(state.square_mm)} "
                f"--model {shlex.quote(state.model_name)} --board-dir {q_rdir}/calib_boards "
                f"--out {q_rdir}/fisheye_calib.json > {q_rdir}/calib_server.log 2>&1 < /dev/null & "
                f"echo $! > {q_rdir}/calib_server.pid"
            )
            subprocess.run(["ssh", "-o", "ConnectTimeout=5", "--", host, remote_cmd], check=True, capture_output=True, text=True, timeout=20)
            time.sleep(0.9)
            start_pi_stream_polling(state, root_dir=root_dir)
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or exc.stdout or str(exc)).strip()
            state.status_msg = f"SSH/Deploy failed: {err}"
        except Exception as exc:
            state.status_msg = f"Deploy err: {exc}"

    threading.Thread(target=_worker, daemon=True).start()


def draw_cm5_lens_calib_controls(
    state: PiCalibState,
    fisheye: FisheyeParams,
    calib_json_path: str,
    root_dir: Path,
) -> None:
    """Render live CM5 checkerboard calibration controls inside the 3D Simulator Lens tab."""
    imgui.separator()
    imgui.text("CM5 Live Checkerboard Calibration")
    if not state.connected:
        imgui.text_disabled("CM5 not connected. Connect in the CM5 tab first.")
        return

    badge_col = (0.18, 0.78, 0.45, 1.0) if state.last_detected else (0.75, 0.55, 0.15, 1.0)
    imgui.text_colored(
        badge_col,
        f"Corners: {'FOUND' if state.last_detected else 'Searching...'}  |  Saved: {state.captured_count}",
    )
    _, state.cols = imgui.slider_int("Inner Cols##cm5l", state.cols, 4, 15)
    _, state.rows = imgui.slider_int("Inner Rows##cm5l", state.rows, 3, 12)
    _, state.square_mm = imgui.slider_float("Square##cm5l", state.square_mm, 5.0, 60.0, "%.1f mm")
    _, state.model_idx = imgui.combo("Model##cm5l", state.model_idx, ["Fisheye (Kannala-Brandt)", "Pinhole"])
    _, state.detect_overlay = imgui.checkbox("Corner Overlay##cm5l", state.detect_overlay)

    if imgui.button("Capture CM5 Frame", (-1, 26.0)):
        capture_pi_frame(state, root_dir=root_dir, force=False)
    _, state.auto_capture = imgui.checkbox("Auto-Capture##cm5l", state.auto_capture)
    if state.auto_capture:
        _, state.auto_interval_s = imgui.slider_float("Interval##cm5l", state.auto_interval_s, 0.5, 5.0, "%.1f s")

    btn_w = (imgui.get_content_region_avail().x - 8.0) * 0.5
    if imgui.button("Force Capture##cm5l", (btn_w, 24.0)):
        capture_pi_frame(state, root_dir=root_dir, force=True)
    imgui.same_line()
    if imgui.button("Clear Frames##cm5l", (btn_w, 24.0)):
        clear_pi_frames(state, root_dir=root_dir)

    if imgui.button("Calibrate & Apply from CM5", (-1, 28.0)):
        calibrate_and_apply_pi(state, fisheye, root_dir / calib_json_path.strip(), root_dir=root_dir)
    if state.last_rms is not None:
        imgui.text(f"CM5 Calib RMS: {state.last_rms:.4f} px")
    if state.status_msg:
        imgui.text_wrapped(state.status_msg)


def draw_cm5_tab(state: PiCalibState, root_dir: Path) -> None:
    """Render the CM5 workspace (connection/camera settings on left, live stream on right)."""
    avail = imgui.get_content_region_avail()
    left_w = min(380.0, max(300.0, avail.x * 0.30))

    imgui.begin_child("##CM5Left", (left_w, 0.0), imgui.ChildFlags_.borders)
    imgui.text("CM5 Connection & Camera Settings")
    imgui.separator()

    _, state.host = imgui.input_text("SSH / Host##cm5", state.host)
    _, state.port = imgui.input_int("Stream Port##cm5", state.port)
    _, state.remote_dir = imgui.input_text("Remote Dir##cm5", state.remote_dir)

    if imgui.button("Deploy & Start on CM5", (-1, 28.0)):
        deploy_and_start_on_pi(state, root_dir)

    btn_w = (imgui.get_content_region_avail().x - 8.0) * 0.5
    if not state._polling:
        imgui.push_style_color(imgui.Col_.button, (0.14, 0.58, 0.34, 1.0))
        imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
        if imgui.button("Connect Stream", (btn_w, 26.0)):
            start_pi_stream_polling(state, root_dir=root_dir)
        imgui.pop_style_color(2)
    else:
        imgui.push_style_color(imgui.Col_.button, (0.76, 0.20, 0.20, 1.0))
        imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
        if imgui.button("Disconnect", (btn_w, 26.0)):
            stop_pi_stream_polling(state)
        imgui.pop_style_color(2)
    imgui.same_line()
    if imgui.button("Push Settings", (btn_w, 26.0)):
        push_pi_config(state)

    imgui.separator()
    imgui.text("Camera Settings")
    changed = False
    c_cam, state.camera = imgui.combo("Camera##cm5", state.camera, ["Camera 0", "Camera 1"])
    changed |= c_cam
    c_res, state.res_idx = imgui.combo(
        "Resolution##cm5",
        state.res_idx,
        ["640 x 480 (4:3 Full)", "1296 x 972 (4:3 Full)", "2592 x 1944 (4:3 Max)"],
    )
    changed |= c_res
    c_fps, state.target_fps = imgui.slider_int("Target FPS##cm5", int(state.target_fps), 1, 60, "%d fps")
    changed |= c_fps
    c_fmt, state.stream_fmt_idx = imgui.combo(
        "Stream Format##cm5",
        state.stream_fmt_idx,
        ["YUV420 (Lossless)", "MJPEG (Q=95)"],
    )
    changed |= c_fmt
    c_ov, state.detect_overlay = imgui.checkbox("Corner Overlay##cm5", state.detect_overlay)
    changed |= c_ov

    if changed:
        state.refresh_captured_count(root_dir)
        if state.connected:
            push_pi_config(state)

    imgui.separator()
    badge_col = (0.18, 0.78, 0.45, 1.0) if state.connected else (0.75, 0.55, 0.15, 1.0)
    imgui.text_colored(badge_col, "Status: CONNECTED" if state.connected else "Status: Disconnected")

    if state.connected:
        imgui.separator()
        imgui.text("CM5 Performance & Health")
        if state.cpu_temp_c is not None:
            tcol = (
                (0.18, 0.78, 0.45, 1.0)
                if state.cpu_temp_c < 65.0
                else ((0.95, 0.65, 0.12, 1.0) if state.cpu_temp_c < 78.0 else (0.90, 0.25, 0.25, 1.0))
            )
            imgui.text_colored(tcol, f"CPU Temp: {state.cpu_temp_c:.1f} C")
        imgui.text(f"CPU: {state.cpu_percent:.1f}%  |  Load (1m): {state.cpu_load_1m:.2f}")
        if state.mem_total_mb > 0:
            imgui.text(f"RAM: {state.mem_used_mb} / {state.mem_total_mb} MB")
        imgui.text(f"Stream FPS: {state.stream_fps:.1f} fps")

    imgui.separator()
    imgui.text("CM5 Power & Service")
    if imgui.button("Restart Stream##cm5", (-1, 24.0)):
        send_cm5_system_action(state, "restart_stream")
    pbtn_w = (imgui.get_content_region_avail().x - 8.0) * 0.5
    if state._confirm_power == "reboot":
        imgui.push_style_color(imgui.Col_.button, (0.85, 0.45, 0.10, 1.0))
        if imgui.button("Confirm Reboot?##cm5", (pbtn_w, 26.0)):
            state._confirm_power = ""
            send_cm5_system_action(state, "reboot")
        imgui.pop_style_color()
    else:
        if imgui.button("Reboot CM5##cm5", (pbtn_w, 26.0)):
            state._confirm_power = "reboot"
    imgui.same_line()
    if state._confirm_power == "shutdown":
        imgui.push_style_color(imgui.Col_.button, (0.82, 0.18, 0.18, 1.0))
        if imgui.button("Confirm Shutdown?##cm5", (pbtn_w, 26.0)):
            state._confirm_power = ""
            send_cm5_system_action(state, "shutdown")
        imgui.pop_style_color()
    else:
        if imgui.button("Shutdown CM5##cm5", (pbtn_w, 26.0)):
            state._confirm_power = "shutdown"

    imgui.text_disabled("Once connected, calibrate in 3D Simulator -> Lens,\nor select 'CM5 Cam Left' in Vision -> Source.")
    imgui.text_wrapped(state.status_msg)
    imgui.end_child()

    imgui.same_line()

    imgui.begin_child("##CM5Right", (0.0, 0.0), imgui.ChildFlags_.borders)
    imgui.text(f"CM5 Live Camera Feed ({state.base_url})")
    imgui.separator()
    if state.stream_glo == 0:
        imgui.text_disabled("Waiting for stream frames... Click 'Deploy & Start on CM5' or 'Connect Stream'.")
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
