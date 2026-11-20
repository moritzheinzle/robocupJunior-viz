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


def test_offscreen_hud_all_workspaces_and_themes(gl_ctx: moderngl.Context) -> None:
    ctx = gl_ctx
    win = ctx._pytest_win  # type: ignore[attr-defined]

    imgui.create_context()
    imgui.get_io().config_flags |= imgui.ConfigFlags_.docking_enable
    impl = GlfwRenderer(win, attach_callbacks=False)

    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    PBRRenderer(ctx, maze_extent_m=2.4)
    robot = RobotController(maze, [])
    lighting = LightingSettings()
    fisheye = FisheyeParams()
    rig = DualFisheyeRig(ctx, cube_size=128, out_width=320, out_height=240)
    from rcj_sim.maze_evaluator import EvalResult

    ui_state = UIState()
    ui_state.eval_selected_tile = (0, 0, 0)
    ui_state.eval_results = [
        EvalResult(
            combo_name="smoke",
            sim_time_s=5.0,
            wall_time_s=0.5,
            speedup=10.0,
            tiles_visited=4,
            total_tiles=25,
            coverage_pct=16.0,
            wall_accuracy_pct=100.0,
            victims_expected=1,
            tp=1,
            fp=0,
            fn=0,
            precision=1.0,
            recall=1.0,
            f1=1.0,
            subtype_matches=1,
            subtype_total=1,
            avg_vision_ms=2.0,
            visited_tiles=[(0, 0, 0)],
            discovered_walls={(0, 0, 0): ["north", "west"]},
            mapped_victims=[{"col": 0, "row": 0, "wall_side": "north", "label": "smiley", "conf": 0.9}],
            victim_matches=[{"gt": "(0,0)", "detected": "(0,0)", "status": "MATCH", "conf": 0.9}],
        )
    ]

    fbo = ctx.simple_framebuffer((1280, 720))
    fbo.use()
    for dark in (False, True):
        apply_ui_theme(dark)
        ui_state.dark_theme = dark
        for ws in (0, 1, 2, 3, 4, 5, 6):
            ui_state.active_workspace = ws
            imgui.new_frame()
            draw_hud(1280, 720, 60.0, maze, robot, lighting, fisheye, rig, ui_state)
            imgui.render()
            impl.render(imgui.get_draw_data())

    impl.shutdown()
