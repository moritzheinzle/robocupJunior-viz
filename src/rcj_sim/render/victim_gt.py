"""Ground-truth fisheye boxes for wall-mounted victims, shared by vision events, the 3D exporter, the studio and the evolver.

The geometry comes from :func:`mesh_builder.victim_card_frame` (the exact placement the renderer uses) and the
projection from :func:`fisheye_rig.project_world_point_fisheye` (same Kannala-Brandt model as the LUT).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .fisheye_rig import FisheyeParams, project_victim_bbox_fisheye
from .mesh_builder import victim_card_frame

# Radius of the visible target (cognitive rings / smiley disc) as a fraction of the card's full side length.
# Mirrors ``textures.generate_victim_pbr`` (rings: ss*0.44, smiley: ss*0.38); the card background is near white
# like the wall, so the disc, not the card, is what a camera (and the ROI pipeline) sees.
VICTIM_DISC_FRAC: dict[str, float] = {"cognitive": 0.44, "smiley": 0.38}

_N_RIM = 32


def victim_target_radius_m(victim: Any) -> float:
    """Radius in metres of the visible target disc of ``victim`` (not of its card)."""
    side = float(victim.diameter_m) * float(getattr(victim, "scale", 1.0))
    return side * VICTIM_DISC_FRAC.get(str(victim.type), 0.44)


def segment_clear_of_walls(
    p0: np.ndarray, p1: np.ndarray, wall_aabbs: list[Any], base_y: float, wall_h: float
) -> bool:
    """True if the XZ segment p0->p1 crosses no wall AABB (exact slab test; the last 1 mm is skipped).

    The 2 mm gap between a victim card and its own wall AABB keeps the victim's own wall out of the test.
    """
    dx = float(p1[0] - p0[0])
    dz = float(p1[2] - p0[2])
    seg_len = math.hypot(dx, dz)
    if seg_len < 1e-4:
        return True
    t_end = max(0.0, 1.0 - 0.001 / seg_len)
    ox, oz = float(p0[0]), float(p0[2])
    for w in wall_aabbs:
        if abs(w.elevation_y - base_y) > wall_h:
            continue
        t0, t1 = 0.0, t_end
        for o, d, lo, hi in ((ox, dx, w.min_x, w.max_x), (oz, dz, w.min_z, w.max_z)):
            if abs(d) < 1e-9:
                if o < lo or o > hi:
                    t0, t1 = 1.0, 0.0
                    break
            else:
                ta, tb = (lo - o) / d, (hi - o) / d
                if ta > tb:
                    ta, tb = tb, ta
                t0, t1 = max(t0, ta), min(t1, tb)
                if t0 > t1:
                    break
        if t0 <= t1:
            return False
    return True


def project_victim_gt_box(
    maze: Any,
    victim: Any,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    params: FisheyeParams,
    width: int,
    height: int,
    *,
    wall_aabbs: list[Any] | None = None,
    max_dist_m: float | None = None,
    min_visible: float = 0.5,
    min_px: int = 6,
) -> tuple[int, int, int, int] | None:
    """Raw-fisheye pixel box ``(x0, y0, x1, y1)`` of the visible target of ``victim``, or None when not seen.

    None when the card faces away from the camera, is farther than ``max_dist_m``, less than ``min_visible`` of
    the target rim lands inside the image (and the FOV), the box is smaller than ``min_px``, or (with
    ``wall_aabbs``) a wall blocks the line from the camera to the target centre.
    """
    center, right, normal, _ = victim_card_frame(maze, victim)
    to_cam = cam_pos - center
    dist = float(np.linalg.norm(to_cam))
    if dist < 1e-4 or (max_dist_m is not None and dist > max_dist_m):
        return None
    if float(np.dot(normal, to_cam)) <= 0.02 * dist:
        return None
    if abs(float(cam_pos[1]) - float(center[1])) > float(maze.settings.wall_height_m):
        return None  # camera on another floor level (the victim's wall is not even in its vertical range)
    if wall_aabbs:
        tile = maze.tiles.get((victim.col, victim.row, victim.elevation_level))
        base_y = float(tile.elevation_m) if tile is not None else 0.0
        if not segment_clear_of_walls(cam_pos, center, wall_aabbs, base_y, float(maze.settings.wall_height_m)):
            return None

    return project_victim_bbox_fisheye(
        center, right, victim_target_radius_m(victim), cam_pos, cam_rot, params, width, height,
        min_visible=min_visible, min_px=min_px,
    )
