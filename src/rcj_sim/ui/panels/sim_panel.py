"""Workspace 0: Redesigned 3D Simulator Inspector, Floating Viewport Pill, and Dual Fisheye views."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

from imgui_bundle import icons_fontawesome_6 as fa6
from imgui_bundle import imgui

from ...fisheye_rig import DualFisheyeRig, FisheyeParams, calibrate_fisheye_from_checkerboards
from ...maze_schema import MazeData
from ...pbr_renderer import LightingSettings, MAX_OVERHEAD_LIGHTS, OverheadLight
from ...pi_calib_hub import draw_cm5_lens_calib_controls
from ...robot_controller import RobotController
from ..components import (
    badge,
    mono_font,
    primary_button,
    prop_grid,
    prop_row,
    section_card,
    stat_row,
    toggle_pill,
)
from ..state import ALU_PRESETS, FLOOR_PRESETS, UIActions, UIState, WALL_PRESETS
from ..theme import get_palette
from .eval_panel import draw_eval_contents
from .maze_2d_view import draw_2d_maze_canvas
from .maze_panel import draw_maze_editor_tabs


def draw_fitted_cam(tex_glo: int, label: str, aspect: float, max_h: float) -> None:
    pal = get_palette()
    imgui.text_colored(pal.text_muted, label)
    avail = imgui.get_content_region_avail()
    aw = max(64.0, avail.x)
    ah = max(48.0, min(max_h, avail.y))
    if aw / ah > aspect:
        img_h = ah
        img_w = img_h * aspect
    else:
        img_w = aw
        img_h = img_w / aspect
    cur_x = imgui.get_cursor_pos_x()
    imgui.set_cursor_pos_x(cur_x + (aw - img_w) * 0.5)
    p0 = imgui.get_cursor_screen_pos()
    imgui.image(imgui.ImTextureRef(tex_glo), (img_w, img_h), uv0=(0, 1), uv1=(1, 0))
    dl = imgui.get_window_draw_list()
    dl.add_rect(p0, (p0.x + img_w, p0.y + img_h), imgui.get_color_u32(pal.border_subtle), rounding=4.0, thickness=1.0)


def _draw_floating_drive_pill(
    vp_pos: tuple[float, float],
    vp_size: tuple[float, float],
    robot: RobotController,
    ui_state: UIState,
    actions: UIActions,
) -> bool:
    """Floating translucent glass playback/drive pill overlaid at the bottom-center of the 3D Viewport.

    Returns True if the pill window is hovered so the orbit camera ignores mouse drags over it.
    """
    pal = get_palette()
    has_replay = len(robot.replay_frames) > 1
    pill_h = 74.0 if has_replay else 42.0
    pill_w = min(max(360.0, vp_size[0] - 28.0), 610.0)
    px = vp_pos[0] + (vp_size[0] - pill_w) * 0.5
    py = vp_pos[1] + vp_size[1] - pill_h - 14.0

    flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_scrollbar
        | imgui.WindowFlags_.no_docking
        | imgui.WindowFlags_.no_saved_settings
    )
    imgui.set_next_window_pos((px, py), imgui.Cond_.always)
    imgui.set_next_window_size((pill_w, pill_h), imgui.Cond_.always)
    imgui.push_style_color(imgui.Col_.window_bg, pal.pill_bg)
    imgui.push_style_color(imgui.Col_.border, pal.border)
    imgui.push_style_var(imgui.StyleVar_.window_rounding, 14.0)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (10.0, 7.0))

    pill_hovered = False
    if imgui.begin("##FloatingDrivePill", None, flags):
        pill_hovered = imgui.is_window_hovered(imgui.HoveredFlags_.root_and_child_windows)

        # Auto-Drive primary pill
        auto_lbl = "Auto" if not robot.auto_explore else "Driving"
        auto_ic = fa6.ICON_FA_PAUSE if robot.auto_explore else fa6.ICON_FA_PLAY
        if toggle_pill(auto_lbl, robot.auto_explore, icon=auto_ic, tone="ok", height=28.0, tooltip="Toggle Auto-Explore (Space)"):
            robot.auto_explore = not robot.auto_explore

        imgui.same_line(spacing=6.0)
        if toggle_pill("", False, icon=fa6.ICON_FA_ROTATE_LEFT, height=28.0, tooltip="Reset Robot to Spawn"):
            robot.reset_to_spawn()

        imgui.same_line(spacing=6.0)
        blink_en = robot.victim_signal.cfg.enabled
        if toggle_pill("Blink", blink_en, icon=fa6.ICON_FA_BOLT, tone="warn", height=28.0, tooltip="Stand & Blink on Victim Detection"):
            robot.victim_signal.cfg.enabled = not blink_en
            if not robot.victim_signal.cfg.enabled:
                robot.victim_signal.signaling = False
                robot.victim_signal.signal_timer_s = 0.0

        imgui.same_line(spacing=6.0)
        if toggle_pill("Follow", ui_state.follow_robot, icon=fa6.ICON_FA_CROSSHAIRS, tone="accent", height=28.0, tooltip="Follow Robot Camera"):
            ui_state.follow_robot = not ui_state.follow_robot

        imgui.same_line(spacing=6.0)
        if toggle_pill("", False, icon=fa6.ICON_FA_EXPAND, height=28.0, tooltip="Center Camera on Maze"):
            ui_state.follow_robot = False
            actions.center_camera = True

        imgui.same_line(spacing=10.0)
        imgui.set_next_item_width(max(70.0, imgui.get_content_region_avail().x - 4.0))
        imgui.push_style_var(imgui.StyleVar_.frame_rounding, 12.0)
        _, ui_state.sim_speed = imgui.slider_float("##PillSpeed", ui_state.sim_speed, 1.0, 20.0, "%.0fx")
        imgui.pop_style_var()
        if imgui.is_item_hovered():
            imgui.set_tooltip("Simulation Speed Multiplier")

        if has_replay:
            imgui.spacing()
            rp_ic = fa6.ICON_FA_PAUSE if ui_state.replay_playing else fa6.ICON_FA_PLAY
            if toggle_pill("Replay", ui_state.replay_playing, icon=rp_ic, tone="teal", height=24.0, tooltip="Play / Pause Recorded Run"):
                ui_state.replay_playing = not ui_state.replay_playing
                if ui_state.replay_playing:
                    robot.auto_explore = False
            imgui.same_line(spacing=8.0)
            imgui.set_next_item_width(-1.0)
            ui_state.replay_idx = max(0, min(ui_state.replay_idx, len(robot.replay_frames) - 1))
            chg_rp, new_rp = imgui.slider_int(
                "##PillReplayScrub",
                ui_state.replay_idx,
                0,
                len(robot.replay_frames) - 1,
                f"t = {robot.replay_frames[ui_state.replay_idx].sim_time_s:.1f}s",
            )
            if chg_rp:
                ui_state.replay_idx = new_rp
                ui_state.replay_playing = False
                robot.auto_explore = False
                robot.apply_replay_frame(new_rp)

    imgui.end()
    imgui.pop_style_var(2)
    imgui.pop_style_color(2)
    return pill_hovered


def draw_sim_workspace(
    maze: MazeData,
    robot: RobotController,
    lighting: LightingSettings,
    fisheye: FisheyeParams,
    rig: DualFisheyeRig,
    ui_state: UIState,
    actions: UIActions,
    root_dir: Path,
) -> None:
    """Render the redesigned Simulator Inspector, 3D Viewport + Floating Pill, and Dual Fisheye views."""
    pal = get_palette()

    if imgui.begin("Inspector"):
        if imgui.begin_tab_bar("##SimInspectorTabs"):
            # --- DRIVE TAB ---
            if imgui.begin_tab_item(f"{fa6.ICON_FA_ROBOT} Drive")[0]:
                imgui.spacing()
                mstats = robot.map_stats()
                stat_row([
                    ("State", robot.nav_state[:8], "teal" if robot.auto_explore else "neutral"),
                    ("Coverage", f"{mstats['coverage_pct']:.0f}%", "info"),
                    ("Victims", str(mstats["mapped_victims"]), "warn" if mstats["mapped_victims"] > 0 else "neutral"),
                ])

                with section_card("Telemetry & Overlays", fa6.ICON_FA_GAUGE_HIGH, id_suffix="tele"):
                    with mono_font():
                        imgui.text_colored(pal.text, f"Pos ({robot.x:.2f}, {robot.y:.2f}, {robot.z:.2f}) m   Yaw {math.degrees(robot.yaw_rad):.0f}°")
                        imgui.text_colored(
                            pal.text_muted,
                            f"ToF  F:{robot.tof_front_left*100:.0f}/{robot.tof_front_right*100:.0f}  "
                            f"L:{robot.tof_left_front*100:.0f}/{robot.tof_left_rear*100:.0f}  "
                            f"R:{robot.tof_right_front*100:.0f}/{robot.tof_right_rear*100:.0f}  B:{robot.tof_back*100:.0f} cm",
                        )
                    imgui.spacing()
                    with prop_grid("drive_ov"):
                        prop_row("ToF & Nav Rays")
                        _, ui_state.show_debug_rays = imgui.checkbox("##dbg_rays", ui_state.show_debug_rays)
                        prop_row("3D SLAM Map")
                        _, ui_state.show_3d_map = imgui.checkbox("##slam_3d", ui_state.show_3d_map)
                        imgui.same_line(spacing=10.0)
                        if imgui.small_button("Clear Map"):
                            robot.clear_map()
                        prop_row("Manual Speed")
                        _, robot.pid.manual_speed = imgui.slider_float("##man_spd", robot.pid.manual_speed, 0.05, 0.40, "%.2f m/s")
                        prop_row("Auto Speed")
                        _, robot.pid.target_speed = imgui.slider_float("##auto_spd", robot.pid.target_speed, 0.06, 0.36, "%.2f m/s")

                with section_card("Victim Signaling (RCJ)", fa6.ICON_FA_BOLT, id_suffix="vsig"):
                    vsc = robot.victim_signal.cfg
                    vs_obj = robot.victim_signal
                    if vs_obj.signaling:
                        badge(f"SIGNALING: {vs_obj.signal_label.upper()} ({vs_obj.signal_timer_s:.1f}s)", tone="warn", icon=fa6.ICON_FA_BOLT)
                    elif not vs_obj.armed:
                        badge(f"Waiting for New Tile  |  Found: {vs_obj.total_victims_found}", tone="neutral")
                    else:
                        badge(f"Armed  |  Found: {vs_obj.total_victims_found}", tone="ok", icon=fa6.ICON_FA_CHECK)
                    imgui.spacing()
                    with prop_grid("vsig_pg"):
                        prop_row("Stand & Blink")
                        _, vsc.enabled = imgui.checkbox("##vs_en", vsc.enabled)
                        prop_row("Min Frames")
                        _, vsc.min_same_frames = imgui.slider_int("##vs_min", vsc.min_same_frames, 1, 30)
                        prop_row("Frame Window")
                        _, vsc.window_frames = imgui.slider_int("##vs_win", vsc.window_frames, 1, 40)
                        vsc.window_frames = max(vsc.min_same_frames, vsc.window_frames)
                        prop_row("Blink Duration")
                        _, vsc.blink_duration_s = imgui.slider_float("##vs_dur", vsc.blink_duration_s, 1.0, 10.0, "%.1f s")

                # Progressive Disclosure: Advanced PID & Imperfections collapsed by default
                with section_card("Advanced PID & Sensors", fa6.ICON_FA_SLIDERS, id_suffix="pid", collapsible=True, default_open=False) as opened:
                    if opened:
                        with prop_grid("pid_pg"):
                            prop_row("Kp")
                            _, robot.pid.kp = imgui.slider_float("##kp", robot.pid.kp, 0.5, 10.0, "%.2f")
                            prop_row("Ki")
                            _, robot.pid.ki = imgui.slider_float("##ki", robot.pid.ki, 0.0, 2.0, "%.2f")
                            prop_row("Kd")
                            _, robot.pid.kd = imgui.slider_float("##kd", robot.pid.kd, 0.0, 3.0, "%.2f")
                            prop_row("ToF Noise")
                            _, robot.pid.sensor_noise_mm = imgui.slider_float("##tof_n", robot.pid.sensor_noise_mm, 0.0, 15.0, "%.1f mm")
                            prop_row("Steering Bias")
                            _, robot.pid.steering_bias = imgui.slider_float("##bias", robot.pid.steering_bias, -0.5, 0.5, "%.2f")
                            prop_row("Motor Wobble")
                            _, robot.pid.wobble_amp = imgui.slider_float("##wob", robot.pid.wobble_amp, 0.0, 0.6, "%.2f")
                            prop_row("Wall Offset")
                            _, robot.pid.wall_offset_cm = imgui.slider_float("##woff", robot.pid.wall_offset_cm, -5.0, 5.0, "%.1f cm")

                imgui.end_tab_item()

            # --- SCENE TAB (Maze + Materials consolidated) ---
            if imgui.begin_tab_item(f"{fa6.ICON_FA_LAYER_GROUP} Scene")[0]:
                imgui.spacing()
                with section_card("Maze File", fa6.ICON_FA_FOLDER_OPEN, id_suffix="maze_load"):
                    with prop_grid("maze_pg"):
                        if ui_state.available_mazes:
                            prop_row("Preset")
                            _, ui_state.selected_maze_idx = imgui.combo("##mz_pre", ui_state.selected_maze_idx, ui_state.available_mazes)
                    if ui_state.available_mazes and primary_button("Load Selected Maze", fa6.ICON_FA_UPLOAD):
                        actions.maze_to_load = ui_state.available_mazes[ui_state.selected_maze_idx]
                    imgui.spacing()
                    with prop_grid("maze_path_pg"):
                        prop_row("Custom Path")
                        _, ui_state.custom_maze_path = imgui.input_text("##mz_path", ui_state.custom_maze_path)
                    if imgui.button(f"{fa6.ICON_FA_FILE_IMPORT}  Import .rcjmaze / .json", (-1.0, 28.0)) and ui_state.custom_maze_path.strip():
                        actions.maze_to_load = ui_state.custom_maze_path.strip()
                    if ui_state.maze_status:
                        imgui.spacing()
                        imgui.text_colored(pal.text_muted, ui_state.maze_status)

                with section_card("PBR Materials", fa6.ICON_FA_PALETTE, id_suffix="mats"):
                    with prop_grid("mat_pg"):
                        prop_row("Wall Finish")
                        wc, w_idx = imgui.combo("##wall_mat", ui_state.wall_preset_idx, WALL_PRESETS)
                        if wc:
                            ui_state.wall_preset_idx = w_idx
                            actions.wall_changed = True
                        prop_row("2020 Alu Posts")
                        ac, a_idx = imgui.combo("##alu_mat", ui_state.alu_preset_idx, ALU_PRESETS)
                        if ac:
                            ui_state.alu_preset_idx = a_idx
                            actions.alu_changed = True
                        prop_row("Floor Tiles")
                        fc, f_idx = imgui.combo("##flr_mat", ui_state.floor_preset_idx, FLOOR_PRESETS)
                        if fc:
                            ui_state.floor_preset_idx = f_idx
                            actions.floor_changed = True

                imgui.end_tab_item()

            # --- LIGHTS TAB ---
            if imgui.begin_tab_item(f"{fa6.ICON_FA_LIGHTBULB} Lights")[0]:
                imgui.spacing()
                lights = lighting.overhead_lights
                with section_card("Overhead Diffusers", fa6.ICON_FA_SUN, id_suffix="ov_lights"):
                    if len(lights) < MAX_OVERHEAD_LIGHTS and imgui.button(f"{fa6.ICON_FA_PLUS} Add Diffuser"):
                        n = len(lights)
                        ox = 0.55 if n % 2 == 1 else -0.55
                        oz = 0.45 if (n // 2) % 2 == 0 else -0.45
                        lights.append(OverheadLight(offset_x=ox, offset_z=oz, intensity=2.4, size=0.8))
                        ui_state.selected_light_idx = len(lights) - 1
                    if len(lights) > 1:
                        imgui.same_line()
                        if imgui.button(f"{fa6.ICON_FA_TRASH} Remove"):
                            lights.pop(ui_state.selected_light_idx)
                            ui_state.selected_light_idx = min(ui_state.selected_light_idx, len(lights) - 1)

                    ui_state.selected_light_idx = min(ui_state.selected_light_idx, len(lights) - 1)
                    names = [f"Diffuser {i + 1}" + (" (Shadow)" if i == 0 else "") for i in range(len(lights))]
                    cur_l = lights[ui_state.selected_light_idx]
                    with prop_grid("diff_pg"):
                        prop_row("Select Light")
                        _, ui_state.selected_light_idx = imgui.combo("##lsel", ui_state.selected_light_idx, names)
                        prop_row("Enabled")
                        _, cur_l.enabled = imgui.checkbox("##len", cur_l.enabled)
                        prop_row("Show Fixtures")
                        _, lighting.show_light_fixtures = imgui.checkbox("##lfix", lighting.show_light_fixtures)
                        prop_row("Intensity")
                        _, cur_l.intensity = imgui.slider_float("##lint", cur_l.intensity, 0.0, 6.0, "%.2f")
                        prop_row("Color Temp")
                        _, cur_l.kelvin = imgui.slider_float("##lkel", cur_l.kelvin, 2700.0, 8500.0, "%.0f K")
                        prop_row("Exposure")
                        _, lighting.exposure = imgui.slider_float("##lexp", lighting.exposure, 0.4, 2.5, "%.2f")

                with section_card("Robot Side LEDs", fa6.ICON_FA_BOLT, id_suffix="leds"):
                    with prop_grid("led_pg"):
                        prop_row("Left LED")
                        _, lighting.led_left_brightness = imgui.slider_float("##led_l", lighting.led_left_brightness, 0.0, 4.0, "%.2f")
                        prop_row("Right LED")
                        _, lighting.led_right_brightness = imgui.slider_float("##led_r", lighting.led_right_brightness, 0.0, 4.0, "%.2f")

                with section_card("Advanced Lighting & Geometry", fa6.ICON_FA_SLIDERS, id_suffix="adv_l", collapsible=True, default_open=False) as opened:
                    if opened:
                        with prop_grid("adv_l_pg"):
                            prop_row("Height")
                            _, cur_l.height = imgui.slider_float("##lh", cur_l.height, 0.4, 3.5, "%.2f m")
                            prop_row("Offset X")
                            _, cur_l.offset_x = imgui.slider_float("##lox", cur_l.offset_x, -1.5, 1.5, "%.2f m")
                            prop_row("Offset Z")
                            _, cur_l.offset_z = imgui.slider_float("##loz", cur_l.offset_z, -1.5, 1.5, "%.2f m")
                            prop_row("Panel Size")
                            _, cur_l.size = imgui.slider_float("##lsz", cur_l.size, 0.25, 2.5, "%.2f m")
                            prop_row("Shadow Softness")
                            _, lighting.shadow_softness = imgui.slider_float("##lss", lighting.shadow_softness, 0.5, 4.0, "%.2f")
                            prop_row("Floor Bounce")
                            _, lighting.bounce_intensity = imgui.slider_float("##lbnc", lighting.bounce_intensity, 0.0, 1.5, "%.2f")
                            prop_row("Surface Noise")
                            _, lighting.surface_noise = imgui.slider_float("##lsn", lighting.surface_noise, 0.0, 1.5, "%.2f")
                            prop_row("LED Falloff")
                            _, lighting.led_falloff = imgui.slider_float("##lfal", lighting.led_falloff, 0.2, 3.0, "%.2f")
                            prop_row("LED Cone")
                            _, lighting.led_cone_deg = imgui.slider_float("##lcon", lighting.led_cone_deg, 60.0, 170.0, "%.0f deg")

                imgui.end_tab_item()

            # --- LENS TAB ---
            if imgui.begin_tab_item(f"{fa6.ICON_FA_CAMERA} Lens")[0]:
                imgui.spacing()
                with section_card("Fisheye Optics", fa6.ICON_FA_CIRCLE_DOT, id_suffix="optics"):
                    with prop_grid("lens_pg"):
                        prop_row("FOV")
                        _, fisheye.fov_deg = imgui.slider_float("##lfov", fisheye.fov_deg, 100.0, 190.0, "%.1f°")
                        prop_row("Barrel Mask")
                        _, fisheye.circular_mask = imgui.checkbox("##lmask", fisheye.circular_mask)
                        prop_row("k1")
                        _, fisheye.k1 = imgui.slider_float("##lk1", fisheye.k1, -0.25, 0.25, "%.4f")
                        prop_row("k2")
                        _, fisheye.k2 = imgui.slider_float("##lk2", fisheye.k2, -0.10, 0.10, "%.4f")
                        prop_row("k3")
                        _, fisheye.k3 = imgui.slider_float("##lk3", fisheye.k3, -0.05, 0.05, "%.4f")
                        prop_row("k4")
                        _, fisheye.k4 = imgui.slider_float("##lk4", fisheye.k4, -0.02, 0.02, "%.4f")
                    if imgui.button(f"{fa6.ICON_FA_ROTATE_LEFT}  Reset Lens Defaults", (-1.0, 26.0)):
                        fisheye.reset_defaults()

                with section_card("Calibration & Checkerboards", fa6.ICON_FA_CHESS_BOARD, id_suffix="cal", collapsible=True, default_open=False) as opened:
                    if opened:
                        draw_cm5_lens_calib_controls(
                            ui_state.pi_calib,
                            fisheye,
                            ui_state.calib_json_path,
                            root_dir,
                        )
                        imgui.separator()
                        with prop_grid("cal_pg"):
                            prop_row("Calib JSON")
                            _, ui_state.calib_json_path = imgui.input_text("##cal_j", ui_state.calib_json_path)
                        if imgui.button("Load Calib"):
                            try:
                                fisheye.load_calibration_json(ui_state.calib_json_path.strip())
                                ui_state.calib_status = "Loaded calibration JSON"
                            except Exception as exc:
                                ui_state.calib_status = f"Load err: {exc}"
                        imgui.same_line()
                        if imgui.button("Save Calib"):
                            try:
                                fisheye.save_calibration_json(ui_state.calib_json_path.strip(), rig.out_width, rig.out_height)
                                ui_state.calib_status = "Saved calibration JSON"
                            except Exception as exc:
                                ui_state.calib_status = f"Save err: {exc}"
                        with prop_grid("cal_b_pg"):
                            prop_row("Board Dir")
                            _, ui_state.calib_board_dir = imgui.input_text("##cal_bd", ui_state.calib_board_dir)
                            prop_row("Cols")
                            _, ui_state.calib_cols = imgui.slider_int("##cal_c", ui_state.calib_cols, 4, 15)
                            prop_row("Rows")
                            _, ui_state.calib_rows = imgui.slider_int("##cal_r", ui_state.calib_rows, 3, 12)
                            prop_row("Square")
                            _, ui_state.calib_square_mm = imgui.slider_float("##cal_sq", ui_state.calib_square_mm, 5.0, 60.0, "%.1f mm")

                        calib_running = ui_state.tasks.is_running("fisheye_calib")
                        btn_lbl = "Calibrating..." if calib_running else "Calibrate from Checkerboards"
                        if primary_button(btn_lbl, fa6.ICON_FA_WAND_MAGIC_SPARKLES) and not calib_running:
                            bdir = Path(ui_state.calib_board_dir.strip())
                            cols = int(ui_state.calib_cols)
                            rows = int(ui_state.calib_rows)
                            sq_m = float(ui_state.calib_square_mm) * 0.001
                            tmp_fisheye = copy.deepcopy(fisheye)
                            ui_state.calib_status = "Running checkerboard calibration..."

                            def _run_calib() -> tuple[dict[str, Any], FisheyeParams]:
                                res = calibrate_fisheye_from_checkerboards(bdir, cols, rows, sq_m, tmp_fisheye)
                                return res, tmp_fisheye

                            def _on_calib_done(payload: tuple[dict[str, Any], FisheyeParams]) -> None:
                                res, calibrated = payload
                                fisheye.fov_deg = calibrated.fov_deg
                                fisheye.k1 = calibrated.k1
                                fisheye.k2 = calibrated.k2
                                fisheye.k3 = calibrated.k3
                                fisheye.k4 = calibrated.k4
                                ui_state.calib_status = f"RMS={res['rms']:.3f} ({res['used']}/{res['total']} imgs)"

                            def _on_calib_err(exc: Exception) -> None:
                                ui_state.calib_status = f"Calib err: {exc}"

                            ui_state.tasks.submit("fisheye_calib", _run_calib, on_done=_on_calib_done, on_error=_on_calib_err)

                        if ui_state.calib_status:
                            imgui.text_wrapped(ui_state.calib_status)

                imgui.end_tab_item()

            # --- 2D EDIT & GEN TAB (embedded directly inside ARENA!) ---
            if imgui.begin_tab_item(f"{fa6.ICON_FA_MAP} Edit")[0]:
                imgui.spacing()
                draw_maze_editor_tabs(maze, robot, ui_state, actions)
                imgui.end_tab_item()

            # --- LIVE API TAB ---
            if imgui.begin_tab_item(f"{fa6.ICON_FA_SATELLITE_DISH} API")[0]:
                imgui.spacing()
                srv = ui_state.live_server
                with section_card("Live Run HTTP API", fa6.ICON_FA_SERVER, id_suffix="live_api"):
                    if srv.running:
                        badge(f"Listening on {srv.host}:{srv.port}", tone="ok", icon=fa6.ICON_FA_CIRCLE_CHECK)
                        imgui.spacing()
                        if primary_button("Stop Live API", fa6.ICON_FA_STOP, tone="err"):
                            srv.stop()
                    else:
                        badge("Offline", tone="neutral")
                        imgui.spacing()
                        if primary_button("Start Live API (Port 8765)", fa6.ICON_FA_PLAY):
                            srv.start()
                    with srv.state.lock:
                        pkts = srv.state.packet_count
                        tiles_n = len(srv.state.discovered_tiles)
                        has_l = srv.state.left_cam_bgr is not None
                        has_r = srv.state.right_cam_bgr is not None
                    imgui.spacing()
                    stat_row([
                        ("Packets", str(pkts), "info"),
                        ("Tiles", str(tiles_n), "teal"),
                        ("Cams", f"{'L' if has_l else '-'}/{'R' if has_r else '-'}", "ok" if (has_l or has_r) else "neutral"),
                    ])
                    with mono_font():
                        imgui.text_colored(pal.text_muted, "POST /api/run/pose | /tiles | /cam/{left|right}")
                imgui.end_tab_item()

            imgui.end_tab_bar()
    imgui.end()

    # Dockable 3D Viewport window + Floating Drive/Playback Pill (shown in 3D or Split mode)
    if ui_state.arena_view_mode in (0, 2):
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0.0, 0.0))
        vp_flags = imgui.WindowFlags_.no_scrollbar | imgui.WindowFlags_.no_scroll_with_mouse
        vp_pos = (0.0, 0.0)
        vp_size = (0.0, 0.0)
        vp_open = False
        if imgui.begin("3D Viewport", None, vp_flags):
            vp_open = True
            p_min = imgui.get_cursor_screen_pos()
            avail_vp = imgui.get_content_region_avail()
            vw = max(128, int(avail_vp.x))
            vh = max(128, int(avail_vp.y))
            vp_pos = (p_min.x, p_min.y)
            vp_size = (float(vw), float(vh))
            ui_state.sim_view_size = (vw, vh)
            ui_state.sim_view_hovered = imgui.is_window_hovered()
            if ui_state.sim_view_tex_glo != 0:
                imgui.image(imgui.ImTextureRef(ui_state.sim_view_tex_glo), (float(vw), float(vh)), uv0=(0, 1), uv1=(1, 0))
        else:
            ui_state.sim_view_hovered = False
        imgui.end()
        imgui.pop_style_var()

        if vp_open and vp_size[0] >= 260.0 and vp_size[1] >= 160.0:
            if _draw_floating_drive_pill(vp_pos, vp_size, robot, ui_state, actions):
                ui_state.sim_view_hovered = False
    else:
        ui_state.sim_view_hovered = False

    # Live 2D Maze Canvas with instant 2D->3D sync (shown in 2D Map or Split 3D+2D mode)
    if ui_state.arena_view_mode in (1, 2):
        if imgui.begin("2D Maze Canvas"):
            if draw_2d_maze_canvas(maze, robot.x, robot.z, robot.yaw_rad, ui_state.editor_2d, slam_robot=robot):
                if ui_state.editor_2d.auto_sync_3d:
                    actions.rebuild_3d_from_maze = True
                else:
                    ui_state.dirty_2d = True
        imgui.end()

    # Toggleable Left & Right Fisheye Camera windows
    if ui_state.arena_show_fisheye:
        sensor_aspect = rig.out_width / max(float(rig.out_height), 1.0)
        if imgui.begin("Left Fisheye (160°)"):
            avail_l = imgui.get_content_region_avail()
            if ui_state.sim_det_left_glo != 0:
                draw_fitted_cam(rig.left.out_tex.glo, "Left Cam (4:3, 160°)", sensor_aspect, max(90.0, avail_l.y * 0.50 - 22.0))
                imgui.separator()
                draw_fitted_cam(ui_state.sim_det_left_glo, "Left Detection Output", 1.0, max(90.0, avail_l.y * 0.45 - 22.0))
            else:
                draw_fitted_cam(rig.left.out_tex.glo, "Left Cam (4:3, 160°)", sensor_aspect, max(120.0, avail_l.y - 24.0))
        imgui.end()

        if imgui.begin("Right Fisheye (160°)"):
            avail_r = imgui.get_content_region_avail()
            if ui_state.sim_det_right_glo != 0:
                draw_fitted_cam(rig.right.out_tex.glo, "Right Cam (4:3, 160°)", sensor_aspect, max(90.0, avail_r.y * 0.50 - 22.0))
                imgui.separator()
                draw_fitted_cam(ui_state.sim_det_right_glo, "Right Detection Output", 1.0, max(90.0, avail_r.y * 0.45 - 22.0))
            else:
                draw_fitted_cam(rig.right.out_tex.glo, "Right Cam (4:3, 160°)", sensor_aspect, max(120.0, avail_r.y - 24.0))
        imgui.end()

    # Collapsible Bottom Benchmark & Eval Drawer inside ARENA
    if ui_state.arena_show_benchmark:
        if imgui.begin("Benchmark & Eval"):
            draw_eval_contents(maze, ui_state, actions, root_dir)
        imgui.end()
