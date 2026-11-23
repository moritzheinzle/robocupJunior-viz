"""Tests for the Live Run REST API (pose, discovered tiles, and live camera streams)."""

from __future__ import annotations
import json
import urllib.request
import cv2
import numpy as np

from rcj_sim.core.live_api import LiveRunServer


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_live_run_rest_api_pose_tiles_and_cams() -> None:
    srv = LiveRunServer(host="127.0.0.1", port=0)
    port = srv.start()
    base = f"http://127.0.0.1:{port}"
    try:
        r1 = _post_json(f"{base}/api/run/pose", {"x": 0.42, "z": 0.71, "yaw_deg": 90.0})
        assert r1["ok"] is True

        r2 = _post_json(f"{base}/api/run/tiles", {"tiles": [{"col": 1, "row": 2, "level": 0}]})
        assert r2["total_tiles"] == 1

        img = np.full((120, 160, 3), 180, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", img)
        assert ok
        req = urllib.request.Request(
            f"{base}/api/run/cam/left",
            data=buf.tobytes(),
            headers={"Content-Type": "image/png"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            r3 = json.loads(resp.read().decode("utf-8"))
        assert r3["ok"] is True and r3["shape"] == [120, 160, 3]

        with urllib.request.urlopen(f"{base}/api/health", timeout=3) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True
        assert health["has_left"] is True
        assert health["tiles"] == 1
        assert srv.state.pose["x"] == 0.42
        assert srv.state.left_cam_bgr.shape == (120, 160, 3)
    finally:
        srv.stop()
