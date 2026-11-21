"""Workspace 0: 3D Simulator controls, viewport, and dual 160-degree fisheye camera windows."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

from imgui_bundle import imgui

from ...fisheye_rig import DualFisheyeRig, FisheyeParams, calibrate_fisheye_from_checkerboards
from ...maze_schema import MazeData
from ...pbr_renderer import LightingSettings, MAX_OVERHEAD_LIGHTS, OverheadLight
from ...pi_calib_hub import draw_cm5_lens_calib_controls
from ...robot_controller import RobotController
from ..state import ALU_PRESETS, FLOOR_PRESETS, UIActions, UIState, WALL_PRESETS


def draw_fitted_cam(tex_glo: int, label: str, aspect: float, max_h: float) -> None:
    imgui.text_disabled(label)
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
    imgui.image(imgui.ImTextureRef(tex_glo), (img_w, img_h), uv0=(0, 1), uv1=(1, 0))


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
    """Render the 3D Simulator Controls, 3D Viewport, and Dual Fisheye windows."""
    if imgui.begin("Simulator Controls"):
        if imgui.begin_tab_bar("SimTabs"):
            if imgui.begin_tab_item("Maze")[0]:
                if ui_state.available_mazes:
                    _, ui_state.selected_maze_idx = imgui.combo(
                        "Preset", ui_state.selected_maze_idx, ui_state.available_mazes
                    )
                    if imgui.button("Load Selected", (-1, 0)):
                        actions.maze_to_load = ui_state.available_mazes[ui_state.selected_maze_idx]
                imgui.separator()
                _, ui_state.custom_maze_path = imgui.input_text(
                    "File Path", ui_state.custom_maze_path
                )
                if imgui.button("Import .rcjmaze / .json", (-1, 0)) and ui_state.custom_maze_path.strip():
                    actions.maze_to_load = ui_state.custom_maze_path.strip()
                if ui_state.maze_status:
                    imgui.spacing()
                    imgui.text_wrapped(ui_state.maze_status)
                imgui.end_tab_item()

            if imgui.begin_tab_item("Robot")[0]:
                imgui.text_disabled("WASD / Arrows to drive | Drag + Scroll to orbit")
                _, ui_state.show_debug_rays = imgui.checkbox(
                    "Show ToF & Nav Arrows", ui_state.show_debug_rays
                )
                _, robot.pid.manual_speed = imgui.slider_float(
                    "Manual Speed", robot.pid.manual_speed, 0.05, 0.40, "%.2f m/s"
                )
                imgui.separator()
                imgui.text(f"State: {robot.nav_state} | Yaw: {math.degrees(robot.yaw_rad):.1f} deg")
                imgui.text(f"Pos: ({robot.x:.2f}, {robot.y:.2f}, {robot.z:.2f}) m")
                imgui.text(
                    f"ToF (cm) F:{robot.tof_front_left*100:.1f}/{robot.tof_front_right*100:.1f} "
                    f"L:{robot.tof_left_front*100:.1f}/{robot.tof_left_rear*100:.1f} "
                    f"R:{robot.tof_right_front*100:.1f}/{robot.tof_right_rear*100:.1f} B:{robot.tof_back*100:.1f}"
                )
                _, ui_state.sim_speed = imgui.slider_float("Sim Speed##sim", ui_state.sim_speed, 1.0, 20.0, "%.0fx")
                _, ui_state.show_3d_map = imgui.checkbox("3D SLAM Map##sim", ui_state.show_3d_map)
                imgui.same_line()
                if imgui.small_button("Clear Map##sim"):
                    robot.clear_map()
                mstats = robot.map_stats()
                imgui.text_disabled(
                    f"Nav: {robot.nav_state} | Map: {mstats['visited_tiles']}/{mstats['total_tiles']} ({mstats['coverage_pct']:.0f}%) | Victims: {mstats['mapped_victims']}"
                )
                if len(robot.replay_frames) > 1:
                    if imgui.button("Pause##rp" if ui_state.replay_playing else "Replay##rp"):
                        ui_state.replay_playing = not ui_state.replay_playing
                        if ui_state.replay_playing:
                            robot.auto_explore = False
                    imgui.same_line()
                    imgui.set_next_item_width(-1.0)
                    ui_state.replay_idx = max(0, min(ui_state.replay_idx, len(robot.replay_frames) - 1))
                    chg_rp, new_rp = imgui.slider_int(
                        "##ReplayScrub",
                        ui_state.replay_idx,
                        0,
                        len(robot.replay_frames) - 1,
                        f"t={robot.replay_frames[ui_state.replay_idx].sim_time_s:.1f}s",
                    )
                    if chg_rp:
                        ui_state.replay_idx = new_rp
                        ui_state.replay_playing = False
                        robot.auto_explore = False
                        robot.apply_replay_frame(new_rp)
                imgui.separator()
                if imgui.collapsing_header("Victim Detection & Blink (RCJ Rules)", imgui.TreeNodeFlags_.default_open):
                    vsc = robot.victim_signal.cfg
                    _, vsc.enabled = imgui.checkbox("Stand & Blink on Victim##vs", vsc.enabled)
                    _, vsc.min_same_frames = imgui.slider_int("Min Same Frames##vs", vsc.min_same_frames, 1, 30)
                    _, vsc.window_frames = imgui.slider_int("Frame Window##vs", vsc.window_frames, 1, 40)
                    vsc.window_frames = max(vsc.min_same_frames, vsc.window_frames)
                    _, vsc.blink_duration_s = imgui.slider_float("Blink Time##vs", vsc.blink_duration_s, 1.0, 10.0, "%.1f s")
                    vs_obj = robot.victim_signal
                    if vs_obj.signaling:
                        sc = (0.90, 0.62, 0.12, 1.0) if vs_obj.blink_on else (0.55, 0.42, 0.18, 1.0)
                        imgui.text_colored(
                            sc,
                            f"SIGNALING: {vs_obj.signal_label.upper()} ({vs_obj.signal_timer_s:.1f}s) | Found: {vs_obj.total_victims_found}",
                        )
                    elif not vs_obj.armed:
                        imgui.text_disabled(f"Waiting for New Field | Found: {vs_obj.total_victims_found}")
                    else:
                        imgui.text_disabled(f"Armed (Ready) | Found: {vs_obj.total_victims_found}")
                if imgui.collapsing_header("PID Gains & Sensor Imperfections"):
                    _, robot.pid.target_speed = imgui.slider_float("Auto Speed", robot.pid.target_speed, 0.06, 0.36, "%.2f m/s")
                    _, robot.pid.kp = imgui.slider_float("Kp", robot.pid.kp, 0.5, 10.0, "%.2f")
                    _, robot.pid.ki = imgui.slider_float("Ki", robot.pid.ki, 0.0, 2.0, "%.2f")
                    _, robot.pid.kd = imgui.slider_float("Kd", robot.pid.kd, 0.0, 3.0, "%.2f")
                    _, robot.pid.sensor_noise_mm = imgui.slider_float("ToF Noise", robot.pid.sensor_noise_mm, 0.0, 15.0, "%.1f mm")
                    _, robot.pid.steering_bias = imgui.slider_float("Steering Bias", robot.pid.steering_bias, -0.5, 0.5, "%.2f")
                    _, robot.pid.wobble_amp = imgui.slider_float("Motor Wobble", robot.pid.wobble_amp, 0.0, 0.6, "%.2f")
                    _, robot.pid.wall_offset_cm = imgui.slider_float("Wall Offset", robot.pid.wall_offset_cm, -5.0, 5.0, "%.1f cm")
                imgui.end_tab_item()

            if imgui.begin_tab_item("Materials")[0]:
                wc, w_idx = imgui.combo("Wall", ui_state.wall_preset_idx, WALL_PRESETS)
                if wc:
                    ui_state.wall_preset_idx = w_idx
                    actions.wall_changed = True
                ac, a_idx = imgui.combo("2020 Alu", ui_state.alu_preset_idx, ALU_PRESETS)
                if ac:
                    ui_state.alu_preset_idx = a_idx
                    actions.alu_changed = True
                fc, f_idx = imgui.combo("Floor", ui_state.floor_preset_idx, FLOOR_PRESETS)
                if fc:
                    ui_state.floor_preset_idx = f_idx
                    actions.floor_changed = True
                imgui.end_tab_item()

            if imgui.begin_tab_item("Lights")[0]:
                _, lighting.show_light_fixtures = imgui.checkbox(
                    "Show Overhead Light Fixtures", lighting.show_light_fixtures
                )
                lights = lighting.overhead_lights
                if len(lights) < MAX_OVERHEAD_LIGHTS and imgui.button("+ Add Diffuser"):
                    n = len(lights)
                    ox = 0.55 if n % 2 == 1 else -0.55
                    oz = 0.45 if (n // 2) % 2 == 0 else -0.45
                    lights.append(OverheadLight(offset_x=ox, offset_z=oz, intensity=2.4, size=0.8))
                    ui_state.selected_light_idx = len(lights) - 1
                if len(lights) > 1:
                    imgui.same_line()
                    if imgui.button("Remove"):
                        lights.pop(ui_state.selected_light_idx)
                        ui_state.selected_light_idx = min(ui_state.selected_light_idx, len(lights) - 1)

                ui_state.selected_light_idx = min(ui_state.selected_light_idx, len(lights) - 1)
                names = [f"Diffuser {i + 1}" + (" (Shadow)" if i == 0 else "") for i in range(len(lights))]
                _, ui_state.selected_light_idx = imgui.combo("Light", ui_state.selected_light_idx, names)
                cur_l = lights[ui_state.selected_light_idx]
                _, cur_l.enabled = imgui.checkbox("Enabled", cur_l.enabled)
                _, cur_l.intensity = imgui.slider_float("Intensity", cur_l.intensity, 0.0, 6.0, "%.2f")
                _, cur_l.height = imgui.slider_float("Height", cur_l.height, 0.4, 3.5, "%.2f m")
                _, cur_l.offset_x = imgui.slider_float("Offset X", cur_l.offset_x, -1.5, 1.5, "%.2f m")
                _, cur_l.offset_z = imgui.slider_float("Offset Z", cur_l.offset_z, -1.5, 1.5, "%.2f m")
                _, cur_l.size = imgui.slider_float("Panel Size", cur_l.size, 0.25, 2.5, "%.2f m")
                _, cur_l.kelvin = imgui.slider_float("Color Temp", cur_l.kelvin, 2700.0, 8500.0, "%.0f K")
                imgui.separator()
                _, lighting.shadow_softness = imgui.slider_float("Shadow Softness", lighting.shadow_softness, 0.5, 4.0, "%.2f")
                _, lighting.bounce_intensity = imgui.slider_float("Floor Bounce", lighting.bounce_intensity, 0.0, 1.5, "%.2f")
                _, lighting.exposure = imgui.slider_float("Exposure", lighting.exposure, 0.4, 2.5, "%.2f")
                _, lighting.surface_noise = imgui.slider_float("Surface Noise", lighting.surface_noise, 0.0, 1.5, "%.2f")
                _, lighting.led_left_brightness = imgui.slider_float("Left LED", lighting.led_left_brightness, 0.0, 4.0, "%.2f")
                _, lighting.led_right_brightness = imgui.slider_float("Right LED", lighting.led_right_brightness, 0.0, 4.0, "%.2f")
                _, lighting.led_falloff = imgui.slider_float("LED Falloff", lighting.led_falloff, 0.2, 3.0, "%.2f")
                _, lighting.led_cone_deg = imgui.slider_float("LED Cone", lighting.led_cone_deg, 60.0, 170.0, "%.0f deg")
                imgui.end_tab_item()

            if imgui.begin_tab_item("Lens")[0]:
                _, fisheye.fov_deg = imgui.slider_float("FOV", fisheye.fov_deg, 100.0, 190.0, "%.1f deg")
                _, fisheye.k1 = imgui.slider_float("k1", fisheye.k1, -0.25, 0.25, "%.4f")
                _, fisheye.k2 = imgui.slider_float("k2", fisheye.k2, -0.10, 0.10, "%.4f")
                _, fisheye.k3 = imgui.slider_float("k3", fisheye.k3, -0.05, 0.05, "%.4f")
                _, fisheye.k4 = imgui.slider_float("k4", fisheye.k4, -0.02, 0.02, "%.4f")
                _, fisheye.circular_mask = imgui.checkbox("Circular Barrel Mask", fisheye.circular_mask)
                if imgui.button("Reset Lens Defaults", (-1, 0)):
                    fisheye.reset_defaults()
                draw_cm5_lens_calib_controls(
                    ui_state.pi_calib,
                    fisheye,
                    ui_state.calib_json_path,
                    root_dir,
                )
                imgui.separator()
                imgui.text("Calibration JSON & Checkerboards")
                _, ui_state.calib_json_path = imgui.input_text("JSON##cal", ui_state.calib_json_path)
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
                _, ui_state.calib_board_dir = imgui.input_text("Board Dir##cal", ui_state.calib_board_dir)
                _, ui_state.calib_cols = imgui.slider_int("Cols##cal", ui_state.calib_cols, 4, 15)
                _, ui_state.calib_rows = imgui.slider_int("Rows##cal", ui_state.calib_rows, 3, 12)
                _, ui_state.calib_square_mm = imgui.slider_float("Square##cal", ui_state.calib_square_mm, 5.0, 60.0, "%.1f mm")

                calib_running = ui_state.tasks.is_running("fisheye_calib")
                btn_lbl = "Calibrating..." if calib_running else "Calibrate from Checkerboards"
                if imgui.button(btn_lbl, (-1, 0)) and not calib_running:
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

            if imgui.begin_tab_item("Live API")[0]:
                srv = ui_state.live_server
                if srv.running:
                    imgui.text_colored((0.18, 0.78, 0.45, 1.0), f"Listening: http://{srv.host}:{srv.port}")
                    if imgui.button("Stop Live API", (-1, 0)):
                        srv.stop()
                else:
                    if imgui.button("Start Live API (Port 8765)", (-1, 0)):
                        srv.start()
                with srv.state.lock:
                    pkts = srv.state.packet_count
                    tiles_n = len(srv.state.discovered_tiles)
                    has_l = srv.state.left_cam_bgr is not None
                    has_r = srv.state.right_cam_bgr is not None
                imgui.separator()
                imgui.text(f"Packets: {pkts}  |  Discovered Tiles: {tiles_n}")
                imgui.text(f"External Cams: L={'OK' if has_l else 'None'} | R={'OK' if has_r else 'None'}")
                imgui.text_disabled("POST /api/run/pose, /api/run/tiles, /api/run/cam/{left|right}")
                imgui.end_tab_item()

            imgui.end_tab_bar()
    imgui.end()

    # Dockable 3D Viewport window
    imgui.push_style_var(imgui.StyleVar_.window_padding, (0.0, 0.0))
    vp_flags = imgui.WindowFlags_.no_scrollbar | imgui.WindowFlags_.no_scroll_with_mouse
    if imgui.begin("3D Viewport", None, vp_flags):
        avail_vp = imgui.get_content_region_avail()
        vw = max(128, int(avail_vp.x))
        vh = max(128, int(avail_vp.y))
        ui_state.sim_view_size = (vw, vh)
        ui_state.sim_view_hovered = imgui.is_window_hovered()
        if ui_state.sim_view_tex_glo != 0:
            imgui.image(imgui.ImTextureRef(ui_state.sim_view_tex_glo), (float(vw), float(vh)), uv0=(0, 1), uv1=(1, 0))
    else:
        ui_state.sim_view_hovered = False
    imgui.end()
    imgui.pop_style_var()

    # Separate detachable/dockable Left & Right Fisheye Camera windows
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
