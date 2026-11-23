"""Locate a detected victim on the wall from the robot pose and the detection's ROI (no ground truth).

The ROI centre (raw-frame pixels) is inverted through the Kannala-Brandt fisheye model into a camera ray, rotated into
the world with the camera pose and cast horizontally against the robot's own wall geometry (the same wall grid its ToF
sensors use). The hit gives the tile on the camera side, the wall side and the position along that wall.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

from ..render.fisheye_rig import FisheyeParams, _eval_kb, fisheye_render_theta_limit

ALONG_TOL_M = 0.05  # two records on one tile/wall closer than this along the wall are the same target
MAX_RANGE_M = 0.8
_WALL_HALF_THICK_M = 0.012


@lru_cache(maxsize=8)
def _kb_table(key: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray, float]:
    p = FisheyeParams(fov_deg=key[0], k1=key[1], k2=key[2], k3=key[3], k4=key[4])
    limit = fisheye_render_theta_limit(p)
    th = np.linspace(0.0, limit, 512)
    r = np.array([_eval_kb(float(t), p) for t in th])
    theta_max = math.radians(max(60.0, min(210.0, p.fov_deg)) * 0.5)
    return th, r, max(_eval_kb(theta_max, p), 0.001)


def pixel_to_cam_ray(u: float, v: float, width: int, height: int, p: FisheyeParams) -> np.ndarray | None:
    """Unit ray in camera space (x right, y up, z forward) of a raw-frame pixel; inverse of ``project_world_point_fisheye``."""
    th, rk, kmax = _kb_table((float(p.fov_deg), float(p.k1), float(p.k2), float(p.k3), float(p.k4)))
    ax = (width / max(float(height), 1.0)) * float(p.aspect_ratio)
    px = (u / width - float(p.cx_norm)) * 2.0 * max(ax, 1e-4)
    py = ((1.0 - v / height) - float(p.cy_norm)) * 2.0
    r_xy = math.hypot(px, py)
    r = r_xy * kmax
    if r > rk[-1]:
        return None
    theta = float(np.interp(r, rk, th))
    if r_xy < 1e-9:
        return np.array([0.0, 0.0, 1.0])
    s = math.sin(theta)
    return np.array([s * px / r_xy, s * py / r_xy, math.cos(theta)])


def locate_on_wall(
    robot: Any,
    cam: str,
    bbox: tuple[float, float, float, float],
    frame_wh: tuple[int, int],
    fisheye: FisheyeParams,
    cam_pose: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[int, int, int, str, float] | None:
    """``(col, row, floor, wall_side, along_m)`` of the wall point the ROI centre looks at, or None (no hit/ray)."""
    w, h = frame_wh
    if w <= 0 or h <= 0:
        return None
    ray = pixel_to_cam_ray((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5, w, h, fisheye)
    if ray is None:
        return None
    if cam_pose is None:
        l_pos, l_rot, r_pos, r_rot, _, _ = robot.side_cameras_and_leds()
        cam_pose = (l_pos, l_rot) if cam == "left" else (r_pos, r_rot)
    pos, rot = cam_pose
    d = np.asarray(rot, dtype=np.float64) @ ray
    hd = math.hypot(float(d[0]), float(d[2]))
    if hd < 1e-3:
        return None
    dx, dz = float(d[0]) / hd, float(d[2]) / hd
    ox, oy, oz = float(pos[0]), float(pos[1]), float(pos[2])
    grid = robot._wall_grid
    grid.ensure_synced(robot.wall_aabbs)
    dist = grid.cast_ray_2d(ox, oz, dx, dz, oy, robot.maze.settings.wall_height_m, MAX_RANGE_M)
    if dist >= MAX_RANGE_M - 1e-6:
        return None
    hx, hz = ox + dx * dist, oz + dz * dist
    px_, pz_ = hx - dx * _WALL_HALF_THICK_M, hz - dz * _WALL_HALF_THICK_M
    s = robot.maze.settings.tile_size_m
    col = max(0, min(robot.maze.cols - 1, int(px_ // s)))
    row = max(0, min(robot.maze.rows - 1, int(pz_ // s)))
    fx, fz = px_ - col * s, pz_ - row * s
    cand = {"west": fx, "east": s - fx, "north": fz, "south": s - fz}
    side = min(cand, key=lambda k: cand[k])
    along = hx if side in ("north", "south") else hz
    floor = robot._canonical_tile_key(col, row, robot.y)[2]
    return col, row, floor, side, along


def victim_along_world(maze: Any, v: Any) -> float:
    """World coordinate along the wall (x for north/south, z for east/west) of a GT victim, for scoring only."""
    s = maze.settings.tile_size_m
    off = float(v.offset_xy[0])
    # wall_pos.x runs left to right as seen from inside the tile
    if v.wall_side == "north":
        return (v.col + 0.5) * s + off
    if v.wall_side == "south":
        return (v.col + 0.5) * s - off
    if v.wall_side == "east":
        return (v.row + 0.5) * s + off
    return (v.row + 0.5) * s - off
