"""Offscreen OpenGL smoke tests (renderer + fisheye rig on a hidden GLFW window)."""

from __future__ import annotations

from pathlib import Path

import moderngl
import numpy as np

from rcj_sim.core.app_context import OrbitCamera
from rcj_sim.core.math3d import mat4_look_at, mat4_perspective
from rcj_sim.core.maze_schema import load_maze
from rcj_sim.render.fisheye_rig import DualFisheyeRig
from rcj_sim.render.pbr_renderer import LightingSettings, PBRRenderer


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


def test_maze_grid_rt_and_hdr_bloom_render(gl_ctx: moderngl.Context) -> None:
    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    assert maze is not None
    renderer = PBRRenderer(gl_ctx, maze_extent_m=2.4)
    renderer.set_maze_grid(maze)
    assert renderer._maze_dims == (maze.cols, maze.rows)

    hdr_tex = gl_ctx.texture((64, 64), 4, dtype="f2")
    hdr_depth = gl_ctx.depth_renderbuffer((64, 64))
    hdr_fbo = gl_ctx.framebuffer(color_attachments=[hdr_tex], depth_attachment=hdr_depth)
    out_tex = gl_ctx.texture((64, 64), 4)
    out_fbo = gl_ctx.framebuffer(color_attachments=[out_tex])

    lighting = LightingSettings(arena_quality="ultra_rt", fisheye_quality="ultra_rt", hdr_bloom=True)
    cam_pos = np.array([0.45, 0.6, 0.45], dtype=np.float32)
    view = mat4_look_at(cam_pos, np.array([0.45, 0.0, 0.45], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32))
    vp = mat4_perspective(48.0, 1.0, 0.03, 10.0) @ view
    led_pos = (np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32))
    led_dir = (np.array([1.0, 0.0, 0.0], dtype=np.float32), np.array([-1.0, 0.0, 0.0], dtype=np.float32))

    renderer.render_scene(
        fbo=hdr_fbo,
        viewport=(0, 0, 64, 64),
        vp_matrix=vp,
        cam_pos=cam_pos,
        robot_model=np.eye(4, dtype=np.float32),
        led_pos=led_pos,
        led_dir=led_dir,
        lighting=lighting,
        include_robot=False,
        render_target="arena",
        hdr_output=True,
    )
    renderer.post_process_hdr(hdr_tex, out_fbo, 64, 64, lighting.bloom_intensity)
    raw = out_fbo.read(components=4)
    assert len(raw) == 64 * 64 * 4

    for obj in (out_fbo, out_tex, hdr_fbo, hdr_depth, hdr_tex):
        obj.release()
    renderer.release()
