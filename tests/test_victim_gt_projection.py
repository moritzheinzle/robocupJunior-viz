"""Ground-truth victim boxes must sit on the rendered target (issue #152)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rcj_sim.core.maze_schema import load_maze
from rcj_sim.core.robot_controller import RobotController
from rcj_sim.render.fisheye_rig import FisheyeParams, project_world_point_fisheye
from rcj_sim.render.mesh_builder import build_victim_mesh, victim_card_frame
from rcj_sim.render.textures import generate_victim_pbr
from rcj_sim.render.victim_gt import (
    VICTIM_DISC_FRAC,
    project_victim_gt_box,
    segment_clear_of_walls,
    victim_target_radius_m,
)
from rcj_sim.server.vision_events import project_victim_to_fisheye

PRACTICE = Path("assets/practice-2027.rcjmaze.json")


def _victims():
    maze = load_maze(PRACTICE)
    by_id = {v.id: v for v in maze.victims}
    return maze, by_id


def _robot_facing(maze, v, dist: float, lateral: float = 0.0, left: bool = True):
    """Robot in v's tile at ``dist`` from its wall with the left (or right) camera looking at the wall."""
    s = maze.settings.tile_size_m
    nx, nz = {"north": (0, 1), "south": (0, -1), "east": (-1, 0), "west": (1, 0)}[v.wall_side]
    cx, cz = (v.col + 0.5) * s, (v.row + 0.5) * s
    wx, wz = cx - nx * s / 2, cz - nz * s / 2
    robot = RobotController(maze=maze, wall_aabbs=[])
    robot.x, robot.z = wx + nx * dist - nz * lateral, wz + nz * dist + nx * lateral
    robot.yaw_rad = math.atan2(nz, -nx) + (0.0 if left else math.pi)  # left cam looks along (cos yaw, 0, -sin yaw)
    return robot.side_cameras_and_leds()


def test_card_frame_matches_rendered_mesh() -> None:
    maze, vs = _victims()
    for v in vs.values():
        center, right, normal, half = victim_card_frame(maze, v)
        verts = build_victim_mesh(maze, v).vertices.reshape(-1, 11)[:, :3]
        assert np.allclose(verts.mean(axis=0), center, atol=1e-5)
        assert np.allclose(np.abs(verts - center).max(axis=0), np.abs(right) * half + np.array([0, half, 0]) + np.abs(normal) * 0, atol=1e-5)


@pytest.mark.parametrize("vid", ["v-cog-1", "v-smiley-1"])
def test_target_radius_matches_texture(vid: str) -> None:
    _, vs = _victims()
    v = vs[vid]
    alb = generate_victim_pbr(v, size=256).albedo[..., :3].astype(int)
    bg = np.array([245, 245, 245])
    ink = np.abs(alb - bg).sum(axis=2) > 40
    ink[:10] = ink[-10:] = False  # the card has a grey border frame
    ink[:, :10] = ink[:, -10:] = False
    ys, xs = np.where(ink)
    # Smiley glyphs sit inside the disc rim; cognitive rings reach it. Allow the stroke width on the smiley.
    frac = (xs.max() - xs.min() + 1) / alb.shape[1] / 2
    assert frac == pytest.approx(VICTIM_DISC_FRAC[v.type], abs=0.03)
    assert victim_target_radius_m(v) == pytest.approx(v.diameter_m * v.scale * VICTIM_DISC_FRAC[v.type])


def test_two_victims_on_one_wall_get_separate_boxes_on_their_targets() -> None:
    """Tile (2,1) east wall holds v-cog-1 (offset -0.042) and a decoy (+0.0784); the old code mirrored the offset."""
    maze, vs = _victims()
    calib = FisheyeParams()
    l_pos, l_rot, _, _, _, _ = _robot_facing(maze, vs["v-cog-1"], dist=0.12)
    for vid in ("v-cog-1", "decoy-1"):
        v = vs[vid]
        center, right, _, _ = victim_card_frame(maze, v)
        box = project_victim_gt_box(maze, v, l_pos, l_rot, calib, 640, 480)
        if box is None:
            continue
        cu, cv_ = project_world_point_fisheye(center, l_pos, l_rot, calib, 640, 480)
        assert box[0] <= cu <= box[2] and box[1] <= cv_ <= box[3]
        assert abs((box[0] + box[2]) / 2 - cu) < 0.15 * (box[2] - box[0]) + 3
    b1 = project_victim_gt_box(maze, vs["v-cog-1"], l_pos, l_rot, calib, 640, 480)
    b2 = project_victim_gt_box(maze, vs["decoy-1"], l_pos, l_rot, calib, 640, 480)
    assert b1 is not None
    if b2 is not None:
        assert (b1[0] + b1[2]) != (b2[0] + b2[2])


def test_box_size_tracks_target_not_card_corners() -> None:
    """Box width must be about the target diameter in pixels, not the 2x card-corner estimate."""
    maze, vs = _victims()
    v = vs["v-cog-1"]
    calib = FisheyeParams()
    l_pos, l_rot, _, _, _, _ = _robot_facing(maze, v, dist=0.12)
    center, right, _, _ = victim_card_frame(maze, v)
    r = victim_target_radius_m(v)
    a = project_world_point_fisheye(center - right * r, l_pos, l_rot, calib, 640, 480)
    b = project_world_point_fisheye(center + right * r, l_pos, l_rot, calib, 640, 480)
    box = project_victim_gt_box(maze, v, l_pos, l_rot, calib, 640, 480)
    assert box is not None
    assert abs((box[2] - box[0]) - abs(b[0] - a[0])) <= 0.1 * (box[2] - box[0])  # rim bulges slightly at close range
    ev = project_victim_to_fisheye(v, maze, l_pos, l_rot, calib, 640, 480)
    assert ev is not None
    assert (ev.x1 - ev.x0) * (ev.y1 - ev.y0) < 1.3 * (box[2] - box[0]) * (box[3] - box[1])


def test_backfacing_and_other_floor_give_no_box() -> None:
    maze, vs = _victims()
    v = vs["v-cog-1"]
    calib = FisheyeParams()
    _, _, r_pos, r_rot, _, _ = _robot_facing(maze, v, dist=0.12)
    assert project_victim_gt_box(maze, v, r_pos, r_rot, calib, 640, 480) is None  # right cam looks away
    up = vs["v-cog-2"]  # elevation level 1
    l_pos, l_rot, _, _, _, _ = _robot_facing(maze, up, dist=0.12)
    assert project_victim_gt_box(maze, up, l_pos, l_rot, calib, 640, 480) is None  # robot on level 0


def test_wall_between_camera_and_victim_occludes() -> None:
    maze, vs = _victims()
    v = vs["v-cog-1"]
    calib = FisheyeParams()
    l_pos, l_rot, _, _, _, _ = _robot_facing(maze, v, dist=0.2)
    center, _, _, _ = victim_card_frame(maze, v)
    mid = (l_pos + center) / 2
    thin_wall = SimpleNamespace(
        elevation_y=0.0, min_x=mid[0] - 0.01, max_x=mid[0] + 0.01, min_z=mid[2] - 0.5, max_z=mid[2] + 0.5
    )
    assert project_victim_gt_box(maze, v, l_pos, l_rot, calib, 640, 480) is not None
    assert project_victim_gt_box(maze, v, l_pos, l_rot, calib, 640, 480, wall_aabbs=[thin_wall]) is None
    # A 20 mm wall is thinner than the old 8-sample spacing along a 0.5 m segment; the slab test must still hit it.
    far = np.array([0.0, 0.07, 0.0], dtype=np.float32)
    near = np.array([0.5, 0.07, 0.0], dtype=np.float32)
    w = SimpleNamespace(elevation_y=0.0, min_x=0.231, max_x=0.251, min_z=-0.1, max_z=0.1)
    assert not segment_clear_of_walls(far, near, [w], 0.0, 0.125)
    assert segment_clear_of_walls(far, near, [SimpleNamespace(elevation_y=0.0, min_x=0.6, max_x=0.62, min_z=-1, max_z=1)], 0.0, 0.125)


# ---- GL oracle: render the target as a flat magenta disc and compare the box of changed pixels ----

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


def test_gt_box_matches_rendered_pixels(gl_ctx) -> None:
    from rcj_sim.core.maze_evaluator import _render_camera_pair, build_eval_scene
    from rcj_sim.render.pbr_renderer import LightingSettings
    from rcj_sim.render.textures import PBRTextureSet

    maze, vs = _victims()
    renderer, rig, aabbs = build_eval_scene(gl_ctx, maze)
    try:
        n = 256
        yy, xx = np.mgrid[0:n, 0:n]
        calib = FisheyeParams()
        checked = 0
        for vid, lateral, dist in (("v-cog-1", 0.0, 0.12), ("decoy-1", 0.03, 0.15), ("v-smiley-1", 0.0, 0.14)):
            v = vs[vid]
            alb = np.full((n, n, 4), 245, np.uint8)
            alb[..., 3] = 255
            alb[(xx - n / 2 + 0.5) ** 2 + (yy - n / 2 + 0.5) ** 2 <= (VICTIM_DISC_FRAC[v.type] * n) ** 2, :3] = (255, 0, 255)
            nrm = np.dstack([np.full((n, n), 128, np.uint8)] * 2 + [np.full((n, n), 255, np.uint8)])
            tex = PBRTextureSet(albedo=alb, roughness=np.full((n, n), 200, np.uint8), normal=nrm)
            item = renderer.create_draw_item(build_victim_mesh(maze, v), renderer.upload_material(tex, metallic=0.0))
            # Real victims are the last items; only this victim's oracle card is drawn.
            base = renderer.static_items[: len(renderer.static_items) - len(maze.victims)]
            renderer.static_items[:] = [*base, item]
            robot = RobotController(maze=maze, wall_aabbs=aabbs)
            s = maze.settings.tile_size_m
            nx, nz = {"north": (0, 1), "south": (0, -1), "east": (-1, 0), "west": (1, 0)}[v.wall_side]
            wx, wz = (v.col + 0.5) * s - nx * s / 2, (v.row + 0.5) * s - nz * s / 2
            robot.x, robot.z = wx + nx * dist - nz * lateral, wz + nz * dist + nx * lateral
            robot.yaw_rad = math.atan2(nz, -nx)
            l_pos, l_rot, *_ = robot.side_cameras_and_leds()
            left, _ = _render_camera_pair(robot, renderer, rig, LightingSettings(), calib)
            oracle = _magenta_bbox(left)
            gt = project_victim_gt_box(maze, v, l_pos, l_rot, calib, 640, 480, wall_aabbs=aabbs)
            if oracle is None or gt is None:
                continue
            assert _iou(oracle, gt) > 0.85, (vid, oracle, gt)
            checked += 1
        assert checked >= 2
    finally:
        renderer.static_items.clear()
