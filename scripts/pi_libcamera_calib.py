#!/usr/bin/env python3
"""Raspberry Pi libcamera checkerboard capture & fisheye/pinhole calibration.

Captures checkerboard frames using `picamera2` (if available) or
`rpicam-still` / `libcamera-still` CLI, detects inner corners with OpenCV,
and saves calibration JSON compatible with `rcj_sim.fisheye_rig.FisheyeParams`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np


def _find_libcamera_cli() -> str | None:
    for cmd in ("rpicam-still", "libcamera-still"):
        found = shutil.which(cmd)
        if found:
            return found
    return None


class LibcameraCapture:
    """Capture BGR frames from Raspberry Pi libcamera via Picamera2 or CLI."""

    def __init__(self, camera_idx: int, width: int, height: int, tmp_dir: Path) -> None:
        self.camera_idx = camera_idx
        self.width = width
        self.height = height
        self.tmp_dir = tmp_dir
        self._picam2 = None
        self._cli = _find_libcamera_cli()

        try:
            from picamera2 import Picamera2  # type: ignore[import-not-found]

            cam = Picamera2(camera_num=camera_idx)
            cfg = cam.create_still_configuration(main={"size": (width, height), "format": "RGB888"})
            cam.configure(cfg)
            cam.start()
            time.sleep(0.6)
            self._picam2 = cam
        except Exception:
            self._picam2 = None
            if self._cli is None:
                raise RuntimeError(
                    "Neither picamera2 nor rpicam-still/libcamera-still found on this host."
                )

    def grab_bgr(self) -> np.ndarray:
        if self._picam2 is not None:
            rgb = self._picam2.capture_array("main")
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        assert self._cli is not None
        snap = self.tmp_dir / "_libcamera_tmp.png"
        cmd = [
            self._cli,
            "--camera",
            str(self.camera_idx),
            "--width",
            str(self.width),
            "--height",
            str(self.height),
            "--nopreview",
            "-t",
            "150",
            "-o",
            str(snap),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        img = cv2.imread(str(snap))
        if img is None:
            raise RuntimeError(f"Failed to read captured image from {snap}")
        return img

    def close(self) -> None:
        if self._picam2 is not None:
            try:
                self._picam2.stop()
                self._picam2.close()
            except Exception:
                pass


def detect_corners(
    gray: np.ndarray, cols: int, rows: int
) -> tuple[bool, np.ndarray | None]:
    """Detect and subpixel-refine checkerboard inner corners."""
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
) -> dict:
    """Run fisheye or pinhole calibration on saved checkerboard frames."""
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise ValueError(f"No checkerboard images found in {image_dir}")

    objp = np.zeros((1, cols * rows, 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)

    obj_pts: list[np.ndarray] = []
    img_pts: list[np.ndarray] = []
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
        rms, k_mat, d_vec, _, _ = cv2.fisheye.calibrate(
            obj_pts, img_pts, img_size, k_mat, d_vec, None, None, flags, crit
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


def capture_and_calibrate(args: argparse.Namespace) -> Path:
    board_dir = Path(args.board_dir) / f"cam{args.camera}"
    board_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out)

    if args.input_dir:
        calib_dir = Path(args.input_dir)
    else:
        cam = LibcameraCapture(args.camera, args.width, args.height, board_dir)
        saved = 0
        print(f"[libcamera cam{args.camera}] Looking for {args.cols}x{args.rows} inner corners...")
        try:
            while saved < args.count:
                if args.manual:
                    input(f"Position checkerboard and press Enter ({saved}/{args.count})...")
                frame = cam.grab_bgr()
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found, _ = detect_corners(gray, args.cols, args.rows)
                if found:
                    fname = board_dir / f"board_{saved:03d}.png"
                    cv2.imwrite(str(fname), frame)
                    saved += 1
                    print(f"  [{saved}/{args.count}] Captured {fname.name}")
                    time.sleep(args.interval)
                else:
                    print("  No checkerboard detected, retrying...", end="\r", flush=True)
                    time.sleep(0.35)
        finally:
            cam.close()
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
    args = ap.parse_args()
    capture_and_calibrate(args)


if __name__ == "__main__":
    main()
