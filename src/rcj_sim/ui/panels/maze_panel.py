"""Workspace 1: 2D Maze Editor & Procedural Generator panel."""

from __future__ import annotations

import random

from imgui_bundle import imgui

from ...maze_schema import MazeData
from ...robot_controller import RobotController
from ..state import UIActions, UIState, _SURFACE_LIST, _TOOL_NAMES, _VICTIM_PRESETS
from .maze_2d_view import draw_2d_maze_canvas


def draw_maze_workspace(
    maze: MazeData,
    robot: RobotController,
    ui_state: UIState,
    actions: UIActions,
) -> None:
    """Render the Maze & Generator controls and interactive 2D Maze Canvas."""
    if imgui.begin("Maze & Generator"):
        g = ui_state.gen_cfg
        if imgui.begin_tab_bar("Maze2DTabs"):
            if imgui.begin_tab_item("Editor")[0]:
                ed = ui_state.editor_2d
                _, ed.tool_mode = imgui.combo("Tool", ed.tool_mode, _TOOL_NAMES)
                if ed.tool_mode == 2:
                    s_idx = _SURFACE_LIST.index(ed.paint_surface) if ed.paint_surface in _SURFACE_LIST else 0
                    _, s_idx = imgui.combo("Surface", s_idx, _SURFACE_LIST)
                    ed.paint_surface = _SURFACE_LIST[s_idx]
                elif ed.tool_mode == 3:
                    _, ed.victim_preset = imgui.combo("Victim", ed.victim_preset, _VICTIM_PRESETS)
                    if ed.victim_preset == 5:
                        _, ed.custom_cog_count = imgui.slider_int("Rings##ccog", ed.custom_cog_count, 1, 5)
                        cog_names = ["Black (-2)", "Red (-1)", "Yellow (0)", "Green (+1)", "Blue (+2)"]
                        cog_vals = [-2, -1, 0, 1, 2]
                        for ri in range(ed.custom_cog_count):
                            _, ed.custom_cog_rings[ri] = imgui.combo(f"Ring {ri + 1}##ccog", ed.custom_cog_rings[ri], cog_names)
                        c_sum = sum(cog_vals[ed.custom_cog_rings[ri]] for ri in range(ed.custom_cog_count))
                        c_lbl = {2: "HARMED (2)", 1: "STABLE (1)", 0: "UNHARMED (0)"}.get(c_sum, f"DECOY ({c_sum})")
                        imgui.text_disabled(f"Sum = {c_sum} -> {c_lbl}")
                    imgui.text_disabled("Left-click solid wall to add; Right-click to remove.")
                imgui.separator()
                _, ed.auto_sync_3d = imgui.checkbox("Auto-Sync Edits to 3D", ed.auto_sync_3d)
                if not ed.auto_sync_3d and ui_state.dirty_2d:
                    if imgui.button("Apply 2D Edits to 3D", (-1, 0)):
                        actions.rebuild_3d_from_maze = True
                        ui_state.dirty_2d = False
                imgui.end_tab_item()

            if imgui.begin_tab_item("Generator")[0]:
                imgui.text("Grid & Dimensions")
                _, g.width = imgui.slider_int("Width", g.width, 3, 24)
                _, g.height = imgui.slider_int("Height", g.height, 3, 24)
                _, g.tile_size_mm = imgui.slider_int("Tile (mm)", g.tile_size_mm, 260, 320)
                _, g.wall_height_mm = imgui.slider_int("Wall H (mm)", g.wall_height_mm, 125, 200)
                _, g.wall_thickness_mm = imgui.slider_int("Wall T (mm)", g.wall_thickness_mm, 12, 30)
                _, g.ceiling_clearance_mm = imgui.slider_int("Ceiling (mm)", g.ceiling_clearance_mm, 250, 400)
                imgui.separator()
                imgui.text("Topology & Multi-Floor")
                _, g.loop_ratio = imgui.slider_float("Loop Ratio", g.loop_ratio, 0.0, 0.65, "%.2f")
                _, g.corridor_straightness = imgui.slider_float("Straightness", g.corridor_straightness, 0.0, 0.95, "%.2f")
                _, g.room_openness = imgui.slider_float("Room Openness", g.room_openness, 0.0, 0.80, "%.2f")
                _, g.void_cutouts = imgui.slider_int("Void Cutouts", g.void_cutouts, 0, 10)
                _, g.include_upper_floor = imgui.checkbox("2nd Layer Overpass + Ramp", g.include_upper_floor)
                if g.include_upper_floor:
                    _, g.use_stairs = imgui.checkbox("Use Stairs (instead of Ramp)", g.use_stairs)
                    _, g.ramp_speed_bump = imgui.checkbox("Speed Bump on Ramp", g.ramp_speed_bump)
                    _, g.upper_floor_width = imgui.slider_int("Upper W", g.upper_floor_width, 2, 12)
                    _, g.upper_floor_height = imgui.slider_int("Upper H", g.upper_floor_height, 2, 12)
                    _, g.upper_floor_elevation_mm = imgui.slider_int("Upper Elev", g.upper_floor_elevation_mm, 200, 380, "%d mm")
                    _, g.upper_floor_offset_x = imgui.slider_int("Upper X", g.upper_floor_offset_x, 2, max(2, g.width - 1))
                    _, g.upper_floor_offset_y = imgui.slider_int("Upper Y", g.upper_floor_offset_y, 0, max(0, g.height - 2))
                    _, g.ramp_length_tiles = imgui.slider_int("Ramp Tiles", g.ramp_length_tiles, 1, 4)
                imgui.separator()
                imgui.text("Special Tiles & Hazards")
                _, g.silver_count = imgui.drag_int("Silver CP", g.silver_count, 0.2, 0, 50)
                _, g.blue_count = imgui.drag_int("Blue 5s", g.blue_count, 0.2, 0, 50)
                _, g.black_count = imgui.drag_int("Black Traps", g.black_count, 0.2, 0, 50)
                _, g.hazard_zone_size = imgui.drag_int("Hazard Zone", g.hazard_zone_size, 0.2, 0, 50)
                _, g.debris_count = imgui.drag_int("Debris Tiles", g.debris_count, 0.2, 0, 50)
                _, g.speed_bump_count = imgui.drag_int("Speed Bumps", g.speed_bump_count, 0.2, 0, 50)
                _, g.obstacle_count = imgui.drag_int("Obstacles", g.obstacle_count, 0.2, 0, 50)
                imgui.separator()
                _, g.seed = imgui.input_int("Seed", g.seed)
                imgui.same_line()
                if imgui.button("Rand"):
                    g.seed = random.randint(1, 99999)
                imgui.push_style_color(imgui.Col_.button, (0.20, 0.55, 0.36, 1.0))
                if imgui.button("Generate & Load in 3D", (-1, 0)):
                    actions.generate_requested = True
                imgui.pop_style_color()
                imgui.end_tab_item()

            if imgui.begin_tab_item("Victims")[0]:
                imgui.text("Smiley Counts (drag or double-click)")
                _, g.smiley_harmed = imgui.drag_int("Smiley Harmed (2 kits)", g.smiley_harmed, 0.2, 0, 200)
                _, g.smiley_stable = imgui.drag_int("Smiley Stable (1 kit)", g.smiley_stable, 0.2, 0, 200)
                _, g.smiley_unharmed = imgui.drag_int("Smiley Unharmed", g.smiley_unharmed, 0.2, 0, 200)
                imgui.separator()
                imgui.text("Cognitive & Decoy Counts")
                _, g.cog_harmed = imgui.drag_int("Cog Harmed (+2)", g.cog_harmed, 0.2, 0, 200)
                _, g.cog_stable = imgui.drag_int("Cog Stable (+1)", g.cog_stable, 0.2, 0, 200)
                _, g.cog_unharmed = imgui.drag_int("Cog Unharmed (0)", g.cog_unharmed, 0.2, 0, 200)
                _, g.fake_decoys = imgui.drag_int("Fake Decoys", g.fake_decoys, 0.2, 0, 200)
                imgui.separator()
                imgui.text("Placement & Visual Variance")
                _, g.multiple_victims_per_wall = imgui.checkbox("Allow Multi-Victim Walls", g.multiple_victims_per_wall)
                _, g.smiley_diameter_mm = imgui.slider_int("Smiley Diam", g.smiley_diameter_mm, 30, 55, "%d mm")
                _, g.cog_diameter_mm = imgui.slider_int("Cog Diam", g.cog_diameter_mm, 40, 65, "%d mm")
                _, g.smiley_stroke_width = imgui.slider_float("Smiley Stroke", g.smiley_stroke_width, 2.0, 6.5, "%.1f")
                _, g.victim_protrusion_mm = imgui.slider_float("Protrusion", g.victim_protrusion_mm, 0.5, 3.0, "%.1f mm")
                _, g.rotation_max_deg = imgui.slider_float("Smiley Rot +/-", g.rotation_max_deg, 0.0, 180.0, "%.0f deg")
                _, g.wall_pos_x_min = imgui.slider_float("Wall X Min", g.wall_pos_x_min, 0.0, 1.0, "%.2f")
                _, g.wall_pos_x_max = imgui.slider_float("Wall X Max", g.wall_pos_x_max, 0.0, 1.0, "%.2f")
                _, g.wall_pos_y_min = imgui.slider_float("Wall Y Min", g.wall_pos_y_min, 0.0, 1.0, "%.2f")
                _, g.wall_pos_y_max = imgui.slider_float("Wall Y Max", g.wall_pos_y_max, 0.0, 1.0, "%.2f")
                _, g.allow_color_variance = imgui.checkbox("Color & Ring Variance", g.allow_color_variance)
                imgui.spacing()
                imgui.push_style_color(imgui.Col_.button, (0.20, 0.55, 0.36, 1.0))
                if imgui.button("Generate with Victim Settings", (-1, 0)):
                    actions.generate_requested = True
                imgui.pop_style_color()
                imgui.end_tab_item()

            if imgui.begin_tab_item("Export")[0]:
                _, ui_state.export_filename = imgui.input_text("Output", ui_state.export_filename)
                if imgui.button("Save .rcjmaze.json", (-1, 0)) and ui_state.export_filename.strip():
                    actions.export_path = ui_state.export_filename.strip()
                if ui_state.maze_status:
                    imgui.spacing()
                    imgui.text_wrapped(ui_state.maze_status)
                imgui.end_tab_item()

            imgui.end_tab_bar()
    imgui.end()

    if imgui.begin("2D Maze Canvas"):
        if draw_2d_maze_canvas(maze, robot.x, robot.z, robot.yaw_rad, ui_state.editor_2d, slam_robot=robot):
            if ui_state.editor_2d.auto_sync_3d:
                actions.rebuild_3d_from_maze = True
            else:
                ui_state.dirty_2d = True
    imgui.end()
