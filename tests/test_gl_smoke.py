"""Offscreen OpenGL + ImGui docking/theme smoke tests."""

from __future__ import annotations
from pathlib import Path
import glfw
import moderngl
import numpy as np
from imgui_bundle import imgui
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer

from rcj_sim.fisheye_rig import DualFisheyeRig, FisheyeParams
from rcj_sim.main import OrbitCamera
from rcj_sim.maze_schema import load_maze
from rcj_sim.pbr_renderer import LightingSettings, PBRRenderer
from rcj_sim.robot_controller import RobotController
from rcj_sim.ui_overlay import UIState, apply_ui_theme, draw_hud


def test_orbit_camera_zoom() -> None:
    cam = OrbitCamera(np.array([0.0, 0.0, 0.0], dtype=np.float32), distance=2.0)
    cam.zoom(2.0)
    assert cam.distance < 2.0
    cam.zoom(-2.0)
    assert abs(cam.distance - 2.0) < 1e-4


def test_offscreen_hud_all_workspaces_and_themes() -> None:
    assert glfw.init()
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    win = glfw.create_window(1280, 720, "pytest_gl", None, None)
    assert win is not None
    glfw.make_context_current(win)
    ctx = moderngl.create_context()

    imgui.create_context()
    imgui.get_io().config_flags |= imgui.ConfigFlags_.docking_enable
    impl = GlfwRenderer(win, attach_callbacks=False)

    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    PBRRenderer(ctx, maze_extent_m=2.4)
    robot = RobotController(maze, [])
    lighting = LightingSettings()
    fisheye = FisheyeParams()
    rig = DualFisheyeRig(ctx, cube_size=128, out_width=320, out_height=240)
    ui_state = UIState()

    fbo = ctx.simple_framebuffer((1280, 720))
    fbo.use()
    for dark in (False, True):
        apply_ui_theme(dark)
        ui_state.dark_theme = dark
        for ws in (0, 1, 2, 3):
            ui_state.active_workspace = ws
            imgui.new_frame()
            draw_hud(1280, 720, 60.0, maze, robot, lighting, fisheye, rig, ui_state)
            imgui.render()
            impl.render(imgui.get_draw_data())

    impl.shutdown()
    glfw.terminate()
