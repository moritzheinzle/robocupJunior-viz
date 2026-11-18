"""Tests for fisheye checkerboard calibration import and JSON roundtrip."""

from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np

from rcj_sim.fisheye_rig import FisheyeParams, calibrate_fisheye_from_checkerboards


def _render_synthetic_checkerboard(cols: int, rows: int, sq_px: int, tilt_x: float, tilt_y: float) -> np.ndarray:
    w_b, h_b = cols * sq_px + 80, rows * sq_px + 80
    board = np.full((h_b, w_b), 245, dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x0, y0 = 40 + c * sq_px, 40 + r * sq_px
                cv2.rectangle(board, (x0, y0), (x0 + sq_px, y0 + sq_px), 15, -1)
    src = np.float32([[0, 0], [w_b, 0], [w_b, h_b], [0, h_b]])
    dst = np.float32([
        [40 + tilt_x, 30 + tilt_y],
        [400 - tilt_x, 35 - tilt_y],
        [395 + tilt_x * 0.5, 290 + tilt_y * 0.5],
        [45 - tilt_x * 0.5, 285 - tilt_y * 0.5],
    ])
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(board, mat, (440, 320), borderValue=235)


def test_checkerboard_calibration_and_json_roundtrip(tmp_path: Path) -> None:
    board_dir = tmp_path / "boards"
    board_dir.mkdir()
    for i, (tx, ty) in enumerate([(0.0, 0.0), (22.0, 10.0), (-18.0, 14.0), (14.0, -16.0)]):
        img = _render_synthetic_checkerboard(7, 5, 34, tx, ty)
        cv2.imwrite(str(board_dir / f"b_{i}.png"), img)

    params = FisheyeParams()
    res = calibrate_fisheye_from_checkerboards(board_dir, cols=6, rows=4, square_size_m=0.025, params=params)
    assert res["used"] == 4
    assert res["rms"] < 5.0

    calib_json = tmp_path / "calib.json"
    params.save_calibration_json(calib_json, 440, 320)
    loaded = FisheyeParams()
    loaded.load_calibration_json(calib_json)
    assert abs(loaded.k1 - params.k1) < 1e-5
    assert abs(loaded.fov_deg - params.fov_deg) < 1e-3


def test_pi_libcamera_calib_cli_offline_roundtrip(tmp_path: Path) -> None:
    import subprocess
    import sys

    board_dir = tmp_path / "pi_boards"
    board_dir.mkdir()
    for i, (tx, ty) in enumerate([(0.0, 0.0), (20.0, 10.0), (-16.0, 12.0), (12.0, -14.0)]):
        img = _render_synthetic_checkerboard(7, 5, 34, tx, ty)
        cv2.imwrite(str(board_dir / f"board_{i:03d}.png"), img)

    out_json = tmp_path / "pi_calib.json"
    subprocess.run(
        [
            sys.executable,
            "scripts/pi_libcamera_calib.py",
            "--input-dir",
            str(board_dir),
            "--cols",
            "6",
            "--rows",
            "4",
            "--square-mm",
            "25",
            "--out",
            str(out_json),
        ],
        check=True,
    )
    assert out_json.exists()
    loaded = FisheyeParams()
    loaded.load_calibration_json(out_json)
    assert 70.0 <= loaded.fov_deg <= 200.0


def test_pi_calib_server_and_hub_client_roundtrip(tmp_path: Path) -> None:
    import socket
    import subprocess
    import sys
    import time

    from rcj_sim.pi_calib_hub import (
        PiCalibState,
        calibrate_and_apply_pi,
        capture_pi_frame,
        push_pi_config,
        start_pi_stream_polling,
        stop_pi_stream_polling,
    )

    in_dir = tmp_path / "demo_boards"
    in_dir.mkdir()
    for i, (tx, ty) in enumerate([(0.0, 0.0), (22.0, 10.0), (-18.0, 14.0), (14.0, -16.0)]):
        cv2.imwrite(str(in_dir / f"b_{i}.png"), _render_synthetic_checkerboard(7, 5, 34, tx, ty))

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    proc = subprocess.Popen(
        [
            sys.executable,
            "scripts/pi_libcamera_calib.py",
            "--serve",
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
            "--input-dir",
            str(in_dir),
            "--board-dir",
            str(tmp_path / "srv_boards"),
            "--out",
            str(tmp_path / "srv_calib.json"),
            "--cols",
            "6",
            "--rows",
            "4",
            "--square-mm",
            "25",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    state = PiCalibState(host="127.0.0.1", port=port, cols=6, rows=4, square_mm=25.0)
    try:
        start_pi_stream_polling(state, root_dir=tmp_path)
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and (not state.connected or state.pop_latest_rgb() is None):
            time.sleep(0.05)
        assert state.connected
        assert state.last_detected

        push_pi_config(state)
        for _ in range(4):
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and state.pop_latest_rgb() is None:
                time.sleep(0.02)
            capture_pi_frame(state, root_dir=tmp_path, force=False)
        assert state.captured_count >= 4

        fisheye = FisheyeParams()
        local_json = tmp_path / "applied_calib.json"
        calibrate_and_apply_pi(state, fisheye, local_json, root_dir=tmp_path)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not local_json.exists():
            time.sleep(0.05)
        assert local_json.exists(), state.status_msg
        assert state.last_rms is not None and state.last_rms < 5.0
    finally:
        stop_pi_stream_polling(state)
        proc.terminate()
        proc.wait(timeout=5)
