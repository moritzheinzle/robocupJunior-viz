"""The undistort fallback focal length must match the simulated lens (issue #137)."""

from __future__ import annotations

import cv2
import numpy as np

from rcj_sim.render.fisheye_rig import FisheyeParams, _build_fisheye_lut

W, H = 640, 480


def _project(params: FisheyeParams, rays: np.ndarray) -> np.ndarray:
    fx_n, fy_n = params.focal_norm(W / H)
    k = np.array([[fx_n * W, 0, params.cx_norm * W], [0, fy_n * H, params.cy_norm * H], [0, 0, 1]], np.float64)
    d = np.array([params.k1, params.k2, params.k3, params.k4], np.float64)
    pts, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3).astype(np.float64), np.zeros(3), np.zeros(3), k, d)
    return pts.reshape(-1, 2)


def test_focal_matches_renderer_lut() -> None:
    p = FisheyeParams()
    lut, _ = _build_fisheye_lut(W, H, p)
    ys, xs = np.mgrid[40:H:80, 40:W:80]
    rays = lut[ys, xs, :3].astype(np.float64).reshape(-1, 3)
    uv = _project(p, rays)
    expect = np.stack([xs.reshape(-1) + 0.5, ys.reshape(-1) + 0.5], axis=1)
    inside = rays[:, 2] > 0.2  # skip the extreme rim where the LUT clamps theta
    assert np.abs(uv[inside] - expect[inside]).max() < 1.5


def test_calibrated_focal_wins() -> None:
    p = FisheyeParams(fx_norm=0.4, fy_norm=0.5)
    assert p.focal_norm(4 / 3) == (0.4, 0.5)


def test_pinhole_formula_was_far_off() -> None:
    fx_n, fy_n = FisheyeParams().focal_norm(4 / 3)
    assert 0.35 < fy_n < 0.45  # ~187 px at 480 high; the old tan(fov/2) fallback gave ~56 px (0.12)


def test_cpp_emit_uses_sim_focal() -> None:
    from rcj_sim.vision.cpp_export import export_graph_to_cpp
    from rcj_sim.vision.graph import VisionGraph

    g = VisionGraph()
    g.active_calib = FisheyeParams()
    src = g.add_node("source", (0, 0))
    und = g.add_node("undistort", (1, 0))
    g.add_link(src.outputs[0].id, und.inputs[0].id)
    code = export_graph_to_cpp(g)
    fy_n = FisheyeParams().focal_norm(4 / 3)[1]
    assert f"{fy_n:.6f} * uh" in code
    assert "std::tan" not in code
