#!/usr/bin/env python3
"""Raspberry Pi libcamera checkerboard capture, livestream server & calibration.

Streams live MJPEG/JPEG frames via `rpicam-vid` / `rpicam-still` / `libcamera-still`
using only Python stdlib when `--serve` is used (no OpenCV required on the Pi).
When OpenCV (`cv2`) is available, also supports local corner detection and
fisheye/pinhole calibration.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    import cv2  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    _HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    _HAS_CV2 = False


def _find_cli(*candidates: str) -> str | None:
    for cmd in candidates:
        found = shutil.which(cmd)
        if found:
            return found
    return None


def detect_corners(gray: Any, cols: int, rows: int) -> tuple[bool, Any | None]:
    """Detect and subpixel-refine checkerboard inner corners."""
    if not _HAS_CV2:
        return False, None
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if not found or corners is None:
        return False, None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
    return True, refined


def calibrate_from_directory(
    image_dir: Path,
    cols: int,
    rows: int,
    square_size_m: float,
    model: str = "fisheye",
) -> dict[str, Any]:
    """Run fisheye or pinhole calibration on saved checkerboard frames."""
    if not _HAS_CV2:
        raise RuntimeError("OpenCV (cv2) is not installed on this host.")

    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise ValueError(f"No checkerboard images found in {image_dir}")

    objp = np.zeros((1, cols * rows, 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)

    obj_pts: list[Any] = []
    img_pts: list[Any] = []
    img_size: tuple[int, int] | None = None

    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])
        found, corners = detect_corners(gray, cols, rows)
        if found and corners is not None:
            obj_pts.append(objp.copy())
            img_pts.append(corners.reshape(1, -1, 2) if model == "fisheye" else corners)

    if len(obj_pts) < 3 or img_size is None:
        raise RuntimeError(f"Need at least 3 valid checkerboard views, found {len(obj_pts)}.")

    w, h = img_size
    if model == "fisheye":
        k_mat = np.zeros((3, 3), dtype=np.float64)
        d_vec = np.zeros((4, 1), dtype=np.float64)
        flags = (
            cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
            | cv2.fisheye.CALIB_CHECK_COND
            | cv2.fisheye.CALIB_FIX_SKEW
        )
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-6)
        try:
            rms, k_mat, d_vec, _, _ = cv2.fisheye.calibrate(
                obj_pts, img_pts, img_size, k_mat, d_vec, None, None, flags, crit
            )
        except cv2.error:
            k_mat = np.zeros((3, 3), dtype=np.float64)
            d_vec = np.zeros((4, 1), dtype=np.float64)
            rms, k_mat, d_vec, _, _ = cv2.fisheye.calibrate(
                obj_pts,
                img_pts,
                img_size,
                k_mat,
                d_vec,
                None,
                None,
                cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW,
                crit,
            )
        d_list = [float(x) for x in d_vec.reshape(-1)[:4]]
        fy = max(float(k_mat[1, 1]), 1.0)
        fov_deg = float(math.degrees(2.0 * math.atan((h * 0.5) / fy)) * 1.45)
        fov_deg = max(70.0, min(200.0, fov_deg))
    else:
        obj_std = [o.reshape(-1, 3) for o in obj_pts]
        rms, k_mat, dist, _, _ = cv2.calibrateCamera(obj_std, img_pts, img_size, None, None)
        d_flat = dist.reshape(-1)
        d_list = [float(d_flat[i]) if i < len(d_flat) else 0.0 for i in range(4)]
        fy = max(float(k_mat[1, 1]), 1.0)
        fov_deg = float(math.degrees(2.0 * math.atan((h * 0.5) / fy)))

    return {
        "fov_deg": round(fov_deg, 3),
        "image_size": [int(w), int(h)],
        "K": [[float(v) for v in row] for row in k_mat.tolist()],
        "D": d_list,
        "rms_px": round(float(rms), 4),
        "used_frames": len(obj_pts),
        "total_frames": len(paths),
        "model": model,
        "checkerboard": {"cols": cols, "rows": rows, "square_size_m": square_size_m},
    }


class _PiCalibServerState:
    """Thread-safe MJPEG/JPEG livestream state (stdlib-only on Pi)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.lock = threading.Lock()
        self.camera: int = int(args.camera)
        self.width: int = int(args.width)
        self.height: int = int(args.height)
        self.fps: int = max(1, min(60, int(getattr(args, "fps", 15))))
        self.stream_fmt: str = str(getattr(args, "format", "yuv420"))
        self.cols: int = int(args.cols)
        self.rows: int = int(args.rows)
        self.square_mm: float = float(args.square_mm)
        self.model: str = str(args.model)
        self.detect_overlay: bool = True
        self.board_root = Path(args.board_dir)
        self.out_path = Path(args.out)
        self.demo_dir = Path(args.input_dir) if args.input_dir else None
        self._demo_paths: list[Path] = []
        self._demo_idx = 0
        if self.demo_dir and self.demo_dir.exists():
            exts = {".png", ".jpg", ".jpeg", ".bmp"}
            self._demo_paths = sorted(p for p in self.demo_dir.iterdir() if p.suffix.lower() in exts)

        self.running = True
        self.last_jpeg: bytes = b""
        self.last_yuv: tuple[int, int, bytes] | None = None
        self.last_detected = False
        self.last_rms: float | None = None
        self.last_error: str = ""
        self.stream_fps: float = 0.0
        self._fps_count: int = 0
        self._fps_t0: float = time.monotonic()
        self._prev_cpu_tot: int = 0
        self._prev_cpu_idle: int = 0
        self._vid_proc: subprocess.Popen[bytes] | None = None
        self._cfg_dirty = False
        self._vid_cli = _find_cli("rpicam-vid", "libcamera-vid")
        self._still_cli = _find_cli("rpicam-still", "libcamera-still")

    def current_board_dir(self) -> Path:
        d = self.board_root / f"cam{self.camera}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def captured_count(self) -> int:
        d = self.current_board_dir()
        return sum(1 for p in d.iterdir() if p.is_file() and p.name.startswith("board_") and p.suffix == ".png")

    def _stop_vid(self) -> None:
        if self._vid_proc is not None:
            try:
                self._vid_proc.terminate()
                self._vid_proc.wait(timeout=2)
            except Exception:
                try:
                    self._vid_proc.kill()
                except Exception:
                    pass
            self._vid_proc = None

    def _publish_jpeg(self, jpg: bytes) -> None:
        detected = False
        if _HAS_CV2 and jpg:
            arr = np.frombuffer(jpg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                with self.lock:
                    cols, rows = self.cols, self.rows
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detected, _ = detect_corners(gray, cols, rows)
        with self.lock:
            self.last_jpeg = jpg
            self.last_detected = bool(detected)
            self.last_error = ""
            self._fps_count += 1
            dt = time.monotonic() - self._fps_t0
            if dt >= 1.0:
                self.stream_fps = round(self._fps_count / dt, 1)
                self._fps_count = 0
                self._fps_t0 = time.monotonic()

    def read_telemetry(self) -> dict[str, Any]:
        cpu_temp_c: float | None = None
        try:
            raw_t = Path("/sys/class/thermal/thermal_zone0/temp").read_text(encoding="utf-8").strip()
            cpu_temp_c = round(float(raw_t) / 1000.0, 1)
        except Exception:
            pass

        cpu_pct = 0.0
        try:
            parts = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()[1:]
            vals = [int(x) for x in parts[:8]]
            tot = sum(vals)
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            dt = tot - self._prev_cpu_tot
            di = idle - self._prev_cpu_idle
            if self._prev_cpu_tot > 0 and dt > 0:
                cpu_pct = round(max(0.0, min(100.0, 100.0 * (1.0 - di / dt))), 1)
            self._prev_cpu_tot = tot
            self._prev_cpu_idle = idle
        except Exception:
            pass

        load_1m = 0.0
        try:
            load_1m = round(float(os.getloadavg()[0]), 2)
        except Exception:
            pass

        mem_used_mb = 0
        mem_total_mb = 0
        try:
            info: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                k, v = line.split(":", 1)
                info[k] = int(v.strip().split()[0])
            tot_kb = info.get("MemTotal", 0)
            avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
            mem_total_mb = tot_kb // 1024
            mem_used_mb = max(0, (tot_kb - avail_kb) // 1024)
        except Exception:
            pass

        return {
            "cpu_temp_c": cpu_temp_c,
            "cpu_percent": cpu_pct,
            "cpu_load_1m": load_1m,
            "mem_used_mb": mem_used_mb,
            "mem_total_mb": mem_total_mb,
            "stream_fps": self.stream_fps,
        }

    def _run_demo_loop(self) -> None:
        while self.running:
            p = self._demo_paths[self._demo_idx % len(self._demo_paths)]
            self._demo_idx += 1
            if _HAS_CV2:
                img = cv2.imread(str(p))
                if img is not None:
                    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if ok:
                        self._publish_jpeg(buf.tobytes())
            else:
                self._publish_jpeg(p.read_bytes())
            with self.lock:
                fps = max(1, min(60, self.fps))
            time.sleep(1.0 / fps)

    def _run_mjpeg_vid_loop(self) -> None:
        assert self._vid_cli is not None
        while self.running:
            with self.lock:
                cam, w, h, fps = self.camera, self.width, self.height, max(1, min(60, self.fps))
                fmt = self.stream_fmt
                self._cfg_dirty = False
            if fmt != "mjpeg":
                return
            cmd = [
                self._vid_cli,
                "--camera",
                str(cam),
                "--width",
                str(w),
                "--height",
                str(h),
                "--framerate",
                str(fps),
                "--codec",
                "mjpeg",
                "--quality",
                "95",
                "-t",
                "0",
                "-n",
                "-o",
                "-",
            ]
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                self._vid_proc = proc
                buf = bytearray()
                assert proc.stdout is not None
                while self.running and not self._cfg_dirty:
                    chunk = proc.stdout.read(32768)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi < 0:
                            buf.clear()
                            break
                        if soi > 0:
                            del buf[:soi]
                        eoi = buf.find(b"\xff\xd9", 2)
                        if eoi < 0:
                            break
                        jpg = bytes(buf[: eoi + 2])
                        del buf[: eoi + 2]
                        self._publish_jpeg(jpg)
                rc = proc.poll()
                if rc is not None and rc != 0 and not self._cfg_dirty:
                    err_txt = proc.stderr.read().decode("utf-8", errors="ignore").strip() if proc.stderr else ""
                    with self.lock:
                        self.last_error = err_txt or f"{self._vid_cli} exited with code {rc}"
                    time.sleep(1.0)
            except Exception as exc:
                with self.lock:
                    self.last_error = str(exc)
                time.sleep(0.8)
            finally:
                self._stop_vid()

    def _run_yuv420_vid_loop(self) -> None:
        assert self._vid_cli is not None
        while self.running:
            with self.lock:
                cam, w, h, fps = self.camera, self.width, self.height, max(1, min(60, self.fps))
                fmt = self.stream_fmt
                self._cfg_dirty = False
            if fmt != "yuv420":
                return
            frame_sz = (w * h * 3) // 2
            cmd = [
                self._vid_cli,
                "--camera",
                str(cam),
                "--width",
                str(w),
                "--height",
                str(h),
                "--framerate",
                str(fps),
                "--codec",
                "yuv420",
                "-t",
                "0",
                "-n",
                "-o",
                "-",
            ]
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                self._vid_proc = proc
                buf = bytearray()
                assert proc.stdout is not None
                while self.running and not self._cfg_dirty:
                    chunk = proc.stdout.read(max(65536, frame_sz - len(buf)))
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while len(buf) >= frame_sz:
                        raw = bytes(buf[:frame_sz])
                        del buf[:frame_sz]
                        with self.lock:
                            self.last_yuv = (w, h, raw)
                            self.last_error = ""
                            self._fps_count += 1
                            dt = time.monotonic() - self._fps_t0
                            if dt >= 1.0:
                                self.stream_fps = round(self._fps_count / dt, 1)
                                self._fps_count = 0
                                self._fps_t0 = time.monotonic()
                        if _HAS_CV2:
                            yuv_mat = np.frombuffer(raw, dtype=np.uint8).reshape((h * 3 // 2, w))
                            bgr = cv2.cvtColor(yuv_mat, cv2.COLOR_YUV2BGR_I420)
                            ok, jbuf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                            if ok:
                                self._publish_jpeg(jbuf.tobytes())
                rc = proc.poll()
                if rc is not None and rc != 0 and not self._cfg_dirty:
                    err_txt = proc.stderr.read().decode("utf-8", errors="ignore").strip() if proc.stderr else ""
                    with self.lock:
                        self.last_error = err_txt or f"{self._vid_cli} exited with code {rc}"
                    time.sleep(1.0)
            except Exception as exc:
                with self.lock:
                    self.last_error = str(exc)
                time.sleep(0.8)
            finally:
                self._stop_vid()

    def _run_still_loop(self) -> None:
        assert self._still_cli is not None
        while self.running:
            with self.lock:
                cam, w, h = self.camera, self.width, self.height
            cmd = [
                self._still_cli,
                "--camera",
                str(cam),
                "--width",
                str(w),
                "--height",
                str(h),
                "-n",
                "-t",
                "120",
                "-o",
                "-",
            ]
            try:
                res = subprocess.run(cmd, check=True, capture_output=True, timeout=5.0)
                if res.stdout:
                    self._publish_jpeg(res.stdout)
            except Exception as exc:
                with self.lock:
                    self.last_error = str(exc)
                time.sleep(0.6)

    def capture_loop(self) -> None:
        if self._demo_paths:
            self._run_demo_loop()
        elif self._vid_cli is not None:
            while self.running:
                with self.lock:
                    fmt = self.stream_fmt
                if fmt == "yuv420":
                    self._run_yuv420_vid_loop()
                else:
                    self._run_mjpeg_vid_loop()
        elif self._still_cli is not None:
            self._run_still_loop()
        else:
            with self.lock:
                self.last_error = "No rpicam-vid / rpicam-still / libcamera-* found."

    def stop(self) -> None:
        self.running = False
        self._stop_vid()


def _make_calib_handler(state: _PiCalibServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, payload: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.startswith("/status"):
                with state.lock:
                    payload = {
                        "running": state.running,
                        "camera": state.camera,
                        "width": state.width,
                        "height": state.height,
                        "fps": state.fps,
                        "format": state.stream_fmt,
                        "cols": state.cols,
                        "rows": state.rows,
                        "square_mm": state.square_mm,
                        "model": state.model,
                        "detect_overlay": state.detect_overlay,
                        "has_cv2": _HAS_CV2,
                        "captured_count": state.captured_count(),
                        "last_detected": state.last_detected,
                        "last_rms": state.last_rms,
                        "error": state.last_error,
                    }
                    payload.update(state.read_telemetry())
                self._send_json(payload)
                return

            if self.path.startswith("/frame.yuv"):
                with state.lock:
                    yuv = state.last_yuv
                if yuv is None:
                    self.send_error(503, "No YUV frame yet")
                    return
                yw, yh, raw = yuv
                comp = zlib.compress(raw, level=1)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-Width", str(yw))
                self.send_header("X-Height", str(yh))
                self.send_header("X-Encoding", "zlib-i420")
                self.send_header("Content-Length", str(len(comp)))
                self.end_headers()
                self.wfile.write(comp)
                return

            if self.path.startswith("/frame.jpg"):
                with state.lock:
                    jpg = state.last_jpeg
                if not jpg:
                    self.send_error(503, "No frame yet")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while state.running:
                        with state.lock:
                            jpg = state.last_jpeg
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.05)
                except Exception:
                    pass
                return

            self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                data = {}

            if self.path.startswith("/config"):
                with state.lock:
                    cam_changed = False
                    if "camera" in data and int(data["camera"]) != state.camera:
                        state.camera = int(data["camera"])
                        cam_changed = True
                    if "width" in data and max(160, int(data["width"])) != state.width:
                        state.width = max(160, int(data["width"]))
                        cam_changed = True
                    if "height" in data and max(120, int(data["height"])) != state.height:
                        state.height = max(120, int(data["height"]))
                        cam_changed = True
                    if "fps" in data and max(1, min(60, int(data["fps"]))) != state.fps:
                        state.fps = max(1, min(60, int(data["fps"])))
                        cam_changed = True
                    if "format" in data and data["format"] in ("yuv420", "mjpeg") and data["format"] != state.stream_fmt:
                        state.stream_fmt = str(data["format"])
                        cam_changed = True
                    if "cols" in data:
                        state.cols = max(3, int(data["cols"]))
                    if "rows" in data:
                        state.rows = max(3, int(data["rows"]))
                    if "square_mm" in data:
                        state.square_mm = max(1.0, float(data["square_mm"]))
                    if "model" in data and data["model"] in ("fisheye", "pinhole"):
                        state.model = str(data["model"])
                    if "detect_overlay" in data:
                        state.detect_overlay = bool(data["detect_overlay"])
                    if cam_changed:
                        state._cfg_dirty = True
                self._send_json({"ok": True})
                return

            if self.path.startswith("/system"):
                action = str(data.get("action", "")).strip().lower()
                if action == "restart_stream":
                    with state.lock:
                        state._cfg_dirty = True
                    self._send_json({"ok": True, "action": "restart_stream"})
                    return
                if action in ("reboot", "shutdown"):
                    cmd = ["sudo", "-n", "reboot"] if action == "reboot" else ["sudo", "-n", "poweroff"]
                    self._send_json({"ok": True, "action": action})
                    threading.Thread(
                        target=lambda: (time.sleep(0.25), subprocess.run(cmd, check=False)),
                        daemon=True,
                    ).start()
                    return
                self._send_json({"ok": False, "error": f"Unknown action: {action}"}, code=400)
                return

            if self.path.startswith("/capture"):
                if not _HAS_CV2:
                    self._send_json({"ok": False, "error": "Capture locally on Hub when cv2 is absent on Pi"}, code=501)
                    return
                force = bool(data.get("force", False))
                with state.lock:
                    jpg = state.last_jpeg
                    detected = state.last_detected
                    bdir = state.current_board_dir()
                if not jpg:
                    self._send_json({"ok": False, "error": "No frame available"}, code=400)
                    return
                if not detected and not force:
                    self._send_json({"ok": False, "error": "Checkerboard not detected"}, code=409)
                    return
                arr = np.frombuffer(jpg, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    self._send_json({"ok": False, "error": "JPEG decode failed"}, code=500)
                    return
                idx = state.captured_count()
                fname = bdir / f"board_{idx:03d}.png"
                cv2.imwrite(str(fname), frame)
                self._send_json({"ok": True, "file": fname.name, "captured_count": state.captured_count()})
                return

            if self.path.startswith("/clear"):
                bdir = state.current_board_dir()
                removed = 0
                for p in bdir.glob("board_*.png"):
                    p.unlink(missing_ok=True)
                    removed += 1
                self._send_json({"ok": True, "removed": removed, "captured_count": 0})
                return

            if self.path.startswith("/calibrate"):
                with state.lock:
                    bdir = state.current_board_dir()
                    cols, rows, sq_m = state.cols, state.rows, state.square_mm * 0.001
                    model = state.model
                    cam_idx = state.camera
                    out_p = state.out_path
                try:
                    res = calibrate_from_directory(bdir, cols, rows, sq_m, model=model)
                    res["camera_index"] = cam_idx
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
                    with state.lock:
                        state.last_rms = float(res["rms_px"])
                    self._send_json({"ok": True, "calibration": res})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, code=400)
                return

            self.send_error(404)

    return Handler


def run_calib_server(args: argparse.Namespace) -> None:
    state = _PiCalibServerState(args)
    worker = threading.Thread(target=state.capture_loop, daemon=True)
    worker.start()
    server = ThreadingHTTPServer((args.bind, int(args.port)), _make_calib_handler(state))
    print(f"[pi_libcamera_calib] Serving stream & API on http://{args.bind}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop()
        server.shutdown()
        server.server_close()


def capture_and_calibrate(args: argparse.Namespace) -> Path:
    if not _HAS_CV2:
        raise RuntimeError("Offline CLI calibration requires OpenCV (cv2); use --serve to stream to Hub.")
    board_dir = Path(args.board_dir) / f"cam{args.camera}"
    board_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out)

    if args.input_dir:
        calib_dir = Path(args.input_dir)
    else:
        still = _find_cli("rpicam-still", "libcamera-still")
        if still is None:
            raise RuntimeError("rpicam-still / libcamera-still not found on this host.")
        saved = 0
        print(f"[libcamera cam{args.camera}] Looking for {args.cols}x{args.rows} inner corners...")
        while saved < args.count:
            if args.manual:
                input(f"Position checkerboard and press Enter ({saved}/{args.count})...")
            snap = board_dir / "_tmp.png"
            subprocess.run(
                [still, "--camera", str(args.camera), "--width", str(args.width), "--height", str(args.height), "-n", "-t", "150", "-o", str(snap)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            frame = cv2.imread(str(snap))
            if frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found, _ = detect_corners(gray, args.cols, args.rows)
                if found:
                    fname = board_dir / f"board_{saved:03d}.png"
                    cv2.imwrite(str(fname), frame)
                    saved += 1
                    print(f"  [{saved}/{args.count}] Captured {fname.name}")
                    time.sleep(args.interval)
                    continue
            time.sleep(0.35)
        calib_dir = board_dir

    result = calibrate_from_directory(
        calib_dir, args.cols, args.rows, args.square_mm * 0.001, model=args.model
    )
    result["camera_index"] = int(args.camera)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"Calibration complete ({result['used_frames']} frames, RMS={result['rms_px']:.4f} px, "
        f"FOV~{result['fov_deg']:.1f} deg) -> {out_json}"
    )
    return out_json


def main() -> None:
    ap = argparse.ArgumentParser(description="Raspberry Pi libcamera checkerboard calibration")
    ap.add_argument("--camera", type=int, default=0, help="libcamera index (0 or 1)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--cols", type=int, default=9, help="Checkerboard inner corners (columns)")
    ap.add_argument("--rows", type=int, default=6, help="Checkerboard inner corners (rows)")
    ap.add_argument("--square-mm", type=float, default=25.0, help="Checkerboard square size in mm")
    ap.add_argument("--count", type=int, default=15, help="Number of valid frames to capture")
    ap.add_argument("--interval", type=float, default=1.2, help="Seconds between auto-captures")
    ap.add_argument("--manual", action="store_true", help="Wait for Enter before each capture")
    ap.add_argument("--model", choices=("fisheye", "pinhole"), default="fisheye")
    ap.add_argument("--board-dir", default="calib_boards", help="Directory to store captured PNGs")
    ap.add_argument("--input-dir", default="", help="Skip capture and calibrate from existing folder")
    ap.add_argument("--out", default="fisheye_calib.json", help="Output calibration JSON path")
    ap.add_argument("--serve", action="store_true", help="Run HTTP livestream & remote calibration server")
    ap.add_argument("--bind", default="0.0.0.0", help="Server bind address")
    ap.add_argument("--port", type=int, default=8766, help="Server HTTP port")
    ap.add_argument("--fps", type=int, default=15, help="Target stream framerate (1..60)")
    ap.add_argument("--format", choices=("yuv420", "mjpeg"), default="yuv420", help="Stream codec")
    args = ap.parse_args()
    if args.serve:
        run_calib_server(args)
    else:
        capture_and_calibrate(args)


if __name__ == "__main__":
    main()
