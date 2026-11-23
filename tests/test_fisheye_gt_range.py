"""GT projection uses the angle range the renderer really shows: past fov/2, up to the LUT clamp (issue #158)."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from rcj_sim.core.maze_schema import load_maze
from rcj_sim.core.robot_controller import RobotController
from rcj_sim.render.fisheye_rig import (
    LUT_THETA_CLAMP,
    FisheyeParams,
    _build_fisheye_lut,
    fisheye_render_theta_limit,
    project_world_point_fisheye,
)
from rcj_sim.render.mesh_builder import build_victim_mesh, victim_card_frame
from rcj_sim.render.victim_gt import VICTIM_DISC_FRAC, project_victim_gt_box

PRACTICE = Path("assets/practice-2027.rcjmaze.json")
O3 = np.zeros(3)
EYE = np.eye(3)


def _lut_ray(params: FisheyeParams, w: int, h: int, x: int, y: int):
    lut, _ = _build_fisheye_lut(w, h, params)
    px = lut[y, x].astype(np.float64)
    return px[:3], float(px[3])


def _pt(deg: float) -> np.ndarray:
    t = math.radians(deg)
    return np.array([math.sin(t), 0.0, math.cos(t)])


def test_render_theta_limit_matches_lut_clamp() -> None:
    p = FisheyeParams()
    assert fisheye_render_theta_limit(p) == pytest.approx(LUT_THETA_CLAMP)
    assert math.radians(p.fov_deg / 2) < LUT_THETA_CLAMP
    p.circular_mask = True
    assert fisheye_render_theta_limit(p) == pytest.approx(math.radians(p.fov_deg / 2))
    p.fov_deg = 210.0  # fov/2 = 105 deg is past the clamp: the LUT clamps rays at 1.70 rad
    assert fisheye_render_theta_limit(p) == pytest.approx(LUT_THETA_CLAMP)


def test_projection_roundtrips_lut_rays_beyond_half_fov() -> None:
    w, h = 640, 480
    p = FisheyeParams()
    theta_max = math.radians(p.fov_deg / 2)
    hits = 0
    for x, y in ((570, 240), (585, 240), (60, 240), (50, 240), (575, 150)):
        ray, _ = _lut_ray(p, w, h, x, y)
        theta = math.acos(ray[2] / np.linalg.norm(ray))
        if theta <= theta_max + 0.01 or theta >= 1.69:
            continue
        uv = project_world_point_fisheye(ray * 2.0, O3, EYE, p, w, h)
        assert uv is not None
        assert abs(uv[0] - (x + 0.5)) < 0.75 and abs(uv[1] - (h - y - 0.5)) < 0.75, (x, y, uv)
        hits += 1
    assert hits >= 3


def test_rays_past_lut_clamp_are_not_projected() -> None:
    p = FisheyeParams()
    for deg in (100.0, 120.0, 170.0):
        assert project_world_point_fisheye(_pt(deg), O3, EYE, p, 640, 480) is None
    assert project_world_point_fisheye(_pt(95.0), O3, EYE, p, 640, 480) is not None  # between 80 deg and 97.4 deg
    # The old clamp_fov behaviour (forward rays clamped onto the fov/2 rim) is unchanged.
    uv = project_world_point_fisheye(_pt(85.0), O3, EYE, p, 640, 480, clamp_fov=True)
    assert uv is not None and uv[0] <= 640.0


def test_circular_mask_keeps_rays_past_fov_invisible() -> None:
    w, h = 640, 480
    p = FisheyeParams()
    p.circular_mask = True
    theta_max = math.radians(p.fov_deg / 2)
    ray_in, a_in = _lut_ray(p, w, h, 500, 240)
    ray_out, a_out = _lut_ray(p, w, h, 600, 240)
    assert a_in > 0.0 and a_out < 0.0  # the LUT masks this pixel
    assert math.acos(ray_out[2] / np.linalg.norm(ray_out)) > theta_max
    assert project_world_point_fisheye(ray_in * 2.0, O3, EYE, p, w, h) is not None
    assert project_world_point_fisheye(_pt(math.degrees(theta_max) + 3.0), O3, EYE, p, w, h) is None


def test_theta_limit_stops_at_last_monotonic_angle() -> None:
    p = FisheyeParams()
    p.k1, p.k2, p.k3, p.k4 = -0.2, 0.0, 0.0, 0.0  # theta*(1-0.2 theta^2) peaks at theta = 1.29 rad
    lim = fisheye_render_theta_limit(p)
    assert 1.2 < lim < 1.30
    ts = np.linspace(0.0, lim, 200)
    assert np.all(np.diff(ts * (1.0 + ts * ts * p.k1)) > 0.0)
    assert project_world_point_fisheye(_pt(math.degrees(lim) + 5.0), O3, EYE, p, 640, 480) is None


def _magenta_bbox(bgr: np.ndarray):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(int)
    m = (abs(hsv[..., 0] - 150) < 12) & (hsv[..., 1] > 90) & (hsv[..., 2] > 40)
    if m.sum() < 12:
        return None
    ys, xs = np.where(m)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def test_gt_box_beyond_half_fov_matches_rendered_pixels(gl_ctx) -> None:
    """Yaw the camera so the target sits past fov/2: the oracle sees it and GT must give a matching box."""
    from rcj_sim.core.maze_evaluator import _render_camera_pair, build_eval_scene
    from rcj_sim.render.pbr_renderer import LightingSettings
    from rcj_sim.render.textures import PBRTextureSet

    maze = load_maze(PRACTICE)
    v = next(x for x in maze.victims if x.id == "v-cog-1")
    renderer, rig, aabbs = build_eval_scene(gl_ctx, maze)
    try:
        n = 256
        yy, xx = np.mgrid[0:n, 0:n]
        calib = FisheyeParams()
        alb = np.full((n, n, 4), 245, np.uint8)
        alb[..., 3] = 255
        alb[(xx - n / 2 + 0.5) ** 2 + (yy - n / 2 + 0.5) ** 2 <= (VICTIM_DISC_FRAC[v.type] * n) ** 2, :3] = (255, 0, 255)
        nrm = np.dstack([np.full((n, n), 128, np.uint8)] * 2 + [np.full((n, n), 255, np.uint8)])
        tex = PBRTextureSet(albedo=alb, roughness=np.full((n, n), 200, np.uint8), normal=nrm)
        item = renderer.create_draw_item(build_victim_mesh(maze, v), renderer.upload_material(tex, metallic=0.0))
        base = renderer.static_items[: len(renderer.static_items) - len(maze.victims)]
        renderer.static_items[:] = [*base, item]
        center, _, _, _ = victim_card_frame(maze, v)
        s = maze.settings.tile_size_m
        nx, nz = {"north": (0, 1), "south": (0, -1), "east": (-1, 0), "west": (1, 0)}[v.wall_side]
        wx, wz = (v.col + 0.5) * s - nx * s / 2, (v.row + 0.5) * s - nz * s / 2
        beyond = 0
        for lateral in (0.0, -0.1, 0.1):
            for yaw_off in np.linspace(-1.5, 1.5, 31):
                robot = RobotController(maze=maze, wall_aabbs=aabbs)
                robot.x, robot.z = wx + nx * 0.2 - nz * lateral, wz + nz * 0.2 + nx * lateral
                robot.yaw_rad = math.atan2(nz, -nx) + float(yaw_off)
                l_pos, l_rot, *_ = robot.side_cameras_and_leds()
                local = l_rot.T @ (center - l_pos)
                theta = math.acos(local[2] / np.linalg.norm(local))
                if not (math.radians(calib.fov_deg / 2) + 0.03 < theta < 1.55):
                    continue
                left, _ = _render_camera_pair(robot, renderer, rig, LightingSettings(), calib)
                oracle = _magenta_bbox(left)
                gt = project_victim_gt_box(maze, v, l_pos, l_rot, calib, 640, 480, wall_aabbs=aabbs)
                if oracle is None or oracle[0] <= 0 or oracle[2] >= 640 or oracle[1] <= 0 or oracle[3] >= 480:
                    continue  # not fully visible: other rejections apply
                assert gt is not None, (lateral, yaw_off, oracle)
                assert _iou(oracle, gt) > 0.8, (oracle, gt)
                beyond += 1
        assert beyond >= 1
    finally:
        renderer.static_items.clear()
