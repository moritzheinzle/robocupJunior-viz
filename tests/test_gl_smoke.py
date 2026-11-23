"""Offscreen OpenGL smoke tests (renderer + fisheye rig on a hidden GLFW window)."""

from __future__ import annotations

from pathlib import Path

import moderngl
import numpy as np

from rcj_sim.core.app_context import OrbitCamera
from rcj_sim.core.maze_schema import load_maze
from rcj_sim.render.fisheye_rig import DualFisheyeRig
from rcj_sim.render.pbr_renderer import PBRRenderer


def test_orbit_camera_zoom() -> None:
    cam = OrbitCamera(np.array([0.0, 0.0, 0.0], dtype=np.float32), distance=2.0)
    cam.zoom(2.0)
    assert cam.distance < 2.0
    cam.zoom(-2.0)
    assert abs(cam.distance - 2.0) < 1e-4


def test_renderer_and_rig_construct_offscreen(gl_ctx: moderngl.Context) -> None:
    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    assert maze is not None
    PBRRenderer(gl_ctx, maze_extent_m=2.4)
    rig = DualFisheyeRig(gl_ctx, cube_size=128, out_width=320, out_height=240)
    assert rig is not None
