"""Entrypoint for the RCJ Rescue Maze 2027 3D Simulator & Dual Fisheye Viewer."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import time

import cv2
import glfw
from imgui_bundle import imgui, implot
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer
import moderngl
import numpy as np

from .core.app_context import AppContext, OrbitCamera
from .core.math3d import mat4_look_at, mat4_perspective
from .core.maze_evaluator import start_eval_session, step_eval_session
from .core.maze_generator import generate_rcjmaze_2027, maze_data_to_rcjmaze_2027, save_rcjmaze_json
from .core.maze_schema import _load_rcjmaze_2027, load_maze
from .core.victim_presets import load_last_victim_preset, save_last_victim_preset
from .dataset.exporter_3d import iter_export_32x32_dataset
from .dataset.pose_sampler import (
    SYNTH_CLASS_PRESETS,
    _build_synthetic_victim,
    _is_segment_clear_of_walls,
    randomize_victim_in_place,
    refresh_victim_gpu_material,
    sample_victim_render_pose,
)
from .dataset.studio_scene import STUDIO_CONFIGS, render_studio_victim_pose
from .dataset.synth_2d import iter_generate_fast_2d_dataset
from .hardware.cm5_vision_hub import stop_cm5_vision_polling
from .hardware.pi_calib_hub import stop_pi_stream_polling
from .render.fisheye_rig import project_victim_bbox_fisheye
from .ui.overlay import apply_ui_theme, draw_hud, init_ui_fonts
from .ui.panels.dataset_panel import load_dataset_async, sync_dataset_textures
from .ui.state import UIState, filter_victims_by_category, resolve_dataset_roi_graph
from .vision.gl_interop import apply_sensor_noise, read_gl_texture_bgr, upload_bgr_to_gl_texture


def _default_maze_path() -> Path:
    return Path(__file__).resolve().parents[2] / "assets" / "sample_maze.json"


def _scene_signature(app: AppContext, ui_state: UIState) -> tuple:
    lighting = app.lighting
    fisheye = app.fisheye
    robot = app.robot
    lights_sig = tuple(
        (
            ol.enabled,
            round(ol.offset_x, 3),
            round(ol.offset_z, 3),
            round(ol.height, 3),
            round(ol.intensity, 2),
            round(ol.size, 3),
            round(ol.kelvin, 0),
        )
        for ol in lighting.overhead_lights
    )
    return (
        round(robot.x, 4),
        round(robot.y, 4),
        round(robot.z, 4),
        round(robot.yaw_rad, 4),
        round(robot.pitch_rad, 4),
        len(app.renderer.static_items),
        len(app.renderer.instanced_static_items),
        ui_state.wall_preset_idx,
        ui_state.alu_preset_idx,
        ui_state.floor_preset_idx,
        round(lighting.shadow_softness, 2),
        round(lighting.led_left_brightness, 2),
        round(lighting.led_right_brightness, 2),
        round(lighting.exposure, 2),
        round(lighting.bounce_intensity, 2),
        round(lighting.surface_noise, 2),
        lighting.noise_seed,
        round(lighting.led_falloff, 2),
        round(lighting.led_cone_deg, 1),
        lights_sig,
        round(fisheye.fov_deg, 1),
        round(fisheye.k1, 4),
        round(fisheye.k2, 4),
        round(fisheye.k3, 4),
        round(fisheye.k4, 4),
        round(fisheye.cx_norm, 3),
        round(fisheye.cy_norm, 3),
        round(fisheye.aspect_ratio, 3),
        fisheye.circular_mask,
    )


def _upload_vision_previews(app: AppContext, ui_state: UIState, disp_l: np.ndarray, disp_r: np.ndarray) -> None:
    res = app.resources
    vs = ui_state.vision
    res.vision_tex_l = upload_bgr_to_gl_texture(app.ctx, res.vision_tex_l, disp_l)
    res.vision_tex_r = upload_bgr_to_gl_texture(app.ctx, res.vision_tex_r, disp_r)
    vs.left_tex_glo = res.vision_tex_l.glo
    vs.right_tex_glo = res.vision_tex_r.glo
    vs.right_aspect = disp_r.shape[1] / max(float(disp_r.shape[0]), 1.0)


def _upload_roi_thumbnails(app: AppContext, ui_state: UIState) -> None:
    res = app.resources
    vs = ui_state.vision
    vs.roi_crop_glos.clear()
    for idx, rinfo in enumerate(vs.graph.last_rois[:4]):
        crop = rinfo.get("crop")
        if crop is None or crop.size == 0:
            continue
        cur_t = res.vision_roi_texs[idx] if idx < len(res.vision_roi_texs) else None
        new_t = upload_bgr_to_gl_texture(app.ctx, cur_t, crop)
        if idx < len(res.vision_roi_texs):
            res.vision_roi_texs[idx] = new_t
        else:
            res.vision_roi_texs.append(new_t)
        vs.roi_crop_glos.append(new_t.glo)


def _update_vision_workspace(app: AppContext, ui_state: UIState) -> None:
    """Update Vision Lab previews with caching, sequence gating, and lazy node previews."""
    res = app.resources
    vs = ui_state.vision
    vs.graph.active_calib = app.fisheye
    sm = vs.source_mode
    inspect_id = vs.selected_node_id if vs.inspect_selected_node else None
    disp_l: np.ndarray | None = None
    disp_r: np.ndarray | None = None

    if sm == 6:
        el, er, seqs, changed = ui_state.live_server.state.get_latest_frames_if_new(res.last_ext_dual_seq)
        dual_sig = (seqs, vs.dual_show_raw, vs.graph.graph_version, vs.active_tab_idx)
        if changed or res.vision_dual_sig != dual_sig or res.vision_tex_l is None:
            res.last_ext_dual_seq = seqs
            res.vision_dual_sig = dual_sig
            l_bgr = el if el is not None else np.zeros((240, 320, 3), dtype=np.uint8)
            r_bgr = er if er is not None else np.zeros((240, 320, 3), dtype=np.uint8)
            if vs.dual_show_raw:
                disp_l, disp_r = l_bgr, r_bgr
                vs.left_label, vs.right_label = "Ext Left (Raw)", "Ext Right (Raw)"
            else:
                disp_l = vs.graph.evaluate(l_bgr, collect_previews=False, collect_roi_crops=False)
                disp_r = vs.graph.evaluate(r_bgr, collect_previews=False, collect_roi_crops=False)
                vs.left_label, vs.right_label = "Ext Left (Processed)", "Ext Right (Processed)"

    elif sm == 4:
        cm5_bgr, cm5_seq = ui_state.pi_calib.latest_bgr()
        frame_key = (cm5_seq << 3) | 4
        inspect_key = (vs.inspect_selected_node, vs.selected_node_id, vs.active_tab_idx)
        if not (
            vs.graph.is_cache_valid(frame_key)
            and res.vision_inspect_key == inspect_key
            and res.vision_tex_l is not None
            and res.vision_tex_r is not None
        ):
            res.vision_inspect_key = inspect_key
            src_bgr = cm5_bgr if cm5_bgr is not None else np.zeros((480, 640, 3), dtype=np.uint8)
            out_bgr, _ = vs.graph.evaluate_cached(
                src_bgr,
                frame_key,
                collect_previews=False,
                inspect_node_id=inspect_id,
                collect_roi_crops=False,
            )
            disp_l = src_bgr
            raw_r = (
                vs.graph.node_previews[inspect_id]
                if (inspect_id is not None and inspect_id in vs.graph.node_previews)
                else out_bgr
            )
            disp_r = (
                cv2.resize(raw_r, (256, 256), interpolation=cv2.INTER_NEAREST)
                if max(raw_r.shape[:2]) <= 64
                else raw_r
            )
            vs.left_label = "CM5 Cam Left (Raw)"
            vs.right_label = f"CM5 Output ({raw_r.shape[1]}x{raw_r.shape[0]})"

    elif sm == 5:
        with ui_state.live_server.state.lock:
            ext = ui_state.live_server.state.right_cam_bgr
            seq = ui_state.live_server.state.right_cam_seq
            src_bgr = ext.copy() if ext is not None else np.zeros((240, 320, 3), dtype=np.uint8)
        frame_key = (seq << 3) | sm
        inspect_key = (vs.inspect_selected_node, vs.selected_node_id, vs.active_tab_idx)
        if not (
            vs.graph.is_cache_valid(frame_key)
            and res.vision_inspect_key == inspect_key
            and res.vision_tex_l is not None
            and res.vision_tex_r is not None
        ):
            res.vision_inspect_key = inspect_key
            out_bgr, _ = vs.graph.evaluate_cached(
                src_bgr,
                frame_key,
                collect_previews=False,
                inspect_node_id=inspect_id,
                collect_roi_crops=False,
            )
            disp_l = src_bgr
            disp_r = (
                vs.graph.node_previews[inspect_id]
                if (inspect_id is not None and inspect_id in vs.graph.node_previews)
                else out_bgr
            )
            vs.left_label = "Ext Right (Raw)"
            vs.right_label = "Pipeline Output"

    elif sm == 1:
        dual_sig = (res.last_sim_sig, vs.dual_show_raw, vs.graph.graph_version, vs.active_tab_idx)
        if res.vision_dual_sig != dual_sig or res.vision_tex_l is None:
            res.vision_dual_sig = dual_sig
            l_bgr, l_ok = app.rig.read_bgr_async("left")
            r_bgr, r_ok = app.rig.read_bgr_async("right")
            if not l_ok or l_bgr is None:
                l_bgr = read_gl_texture_bgr(app.rig.left.out_tex)
            if not r_ok or r_bgr is None:
                r_bgr = read_gl_texture_bgr(app.rig.right.out_tex)
            if vs.dual_show_raw:
                disp_l, disp_r = l_bgr, r_bgr
                vs.left_label, vs.right_label = "Left Cam (Raw)", "Right Cam (Raw)"
            else:
                disp_l = vs.graph.evaluate(l_bgr, collect_previews=False, collect_roi_crops=False)
                disp_r = vs.graph.evaluate(r_bgr, collect_previews=False, collect_roi_crops=False)
                vs.left_label, vs.right_label = "Left Cam (Processed)", "Right Cam (Processed)"

    else:
        src_tex = (
            app.rig.victim_cam.out_tex
            if sm == 0
            else (app.rig.left.out_tex if sm == 2 else app.rig.right.out_tex)
        )
        frame_key = (
            (res.victim_frame_gen << 2) | sm
            if sm == 0
            else (hash(res.last_sim_sig), sm)
        )
        inspect_key = (vs.inspect_selected_node, vs.selected_node_id, vs.active_tab_idx)
        if not (
            vs.graph.is_cache_valid(frame_key)
            and res.vision_inspect_key == inspect_key
            and res.vision_tex_l is not None
            and res.vision_tex_r is not None
        ):
            res.vision_inspect_key = inspect_key
            if sm in (2, 3):
                side = "left" if sm == 2 else "right"
                src_bgr, ok = app.rig.read_bgr_async(side)
                if not ok or src_bgr is None:
                    src_bgr = read_gl_texture_bgr(src_tex)
            else:
                src_bgr = read_gl_texture_bgr(src_tex)
            nv = ui_state.noise_var
            if sm == 0 and nv.enabled:
                src_bgr = apply_sensor_noise(
                    src_bgr,
                    grain_sigma=res.last_victim_grain,
                    jpeg_quality=res.last_victim_jpeg,
                    motion_blur_k=res.last_victim_mb,
                    vignette_strength=res.last_victim_vig,
                    chromatic_shift_px=res.last_victim_ca,
                )
            out_bgr, _ = vs.graph.evaluate_cached(
                src_bgr,
                frame_key,
                collect_previews=False,
                inspect_node_id=inspect_id,
                collect_roi_crops=True,
            )
            disp_l = src_bgr
            vs.left_label = (
                "Raw Victim View"
                if sm == 0
                else ("Raw Left Cam" if sm == 2 else "Raw Right Cam")
            )
            if inspect_id is not None and inspect_id in vs.graph.node_previews:
                disp_r = vs.graph.node_previews[inspect_id]
                sel_title = vs.graph.nodes[inspect_id].title
                vs.right_label = f"Inspected: {sel_title}"
            else:
                disp_r = out_bgr
                vs.right_label = "Pipeline Output"
            _upload_vision_previews(app, ui_state, disp_l, disp_r)
            _upload_roi_thumbnails(app, ui_state)
            disp_l = disp_r = None

    if disp_l is not None and disp_r is not None:
        _upload_vision_previews(app, ui_state, disp_l, disp_r)


def _render_debug_overlay(app: AppContext, ui_state: UIState, vp_main: np.ndarray, vp_w: int, vp_h: int) -> None:
    if not (ui_state.show_debug_rays or ui_state.show_3d_map):
        return
    robot = app.robot
    app.resources.sim_fbo.use()  # type: ignore[union-attr]
    app.ctx.viewport = (0, 0, vp_w, vp_h)
    segs: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
    if ui_state.show_3d_map:
        segs.extend(robot.debug_map_lines())
    if ui_state.show_debug_rays:
        tof_segs, (arr_orig, arr_tip) = robot.debug_rays()
        dy = np.array([0.0, 0.015, 0.0], dtype=np.float32)
        for p0, p1, dist in tof_segs:
            col = (1.0, 0.25, 0.15) if dist < 0.16 else (0.15, 0.90, 1.0)
            segs.append((p0, p1, col))
            segs.append((p1 - dy, p1 + dy, col))

        arrow_col = (0.25, 1.0, 0.25) if robot.nav_state != "TURN" else (1.0, 0.85, 0.15)
        segs.append((arr_orig, arr_tip, arrow_col))
        d_vec = arr_tip - arr_orig
        d_len = float(np.linalg.norm(d_vec))
        if d_len > 1e-4:
            d_unit = d_vec / d_len
            side = np.array([-d_unit[2], 0.0, d_unit[0]], dtype=np.float32)
            segs.append((arr_tip, arr_tip - d_unit * 0.045 + side * 0.025, arrow_col))
            segs.append((arr_tip, arr_tip - d_unit * 0.045 - side * 0.025, arrow_col))
        if robot.victim_signal.signaling and robot.victim_signal.blink_on:
            bc = np.array([robot.x, robot.y + 0.14, robot.z], dtype=np.float32)
            b_col = (1.0, 0.85, 0.10)
            for a_i in range(12):
                th0 = a_i * (math.tau / 12.0)
                th1 = (a_i + 1) * (math.tau / 12.0)
                p_a = bc + np.array([math.cos(th0) * 0.05, 0.0, math.sin(th0) * 0.05], dtype=np.float32)
                p_b = bc + np.array([math.cos(th1) * 0.05, 0.0, math.sin(th1) * 0.05], dtype=np.float32)
                segs.append((p_a, p_b, b_col))
            v_bar = np.array([0.0, 0.03, 0.0], dtype=np.float32)
            segs.append((bc - v_bar, bc + v_bar, b_col))
    if segs:
        app.debug_lines.render(vp_main, segs)


def run_app(maze_path: Path, calib_path: Path | None = None) -> None:
    maze = load_maze(maze_path)

    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.SAMPLES, 4)

    window = glfw.create_window(1440, 900, f"{maze.name} — Dual 160° Fisheye Sim", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window")

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    ctx = moderngl.create_context()
    imgui.create_context()
    implot.create_context()
    imgui_io = imgui.get_io()
    imgui_io.config_flags |= imgui.ConfigFlags_.docking_enable
    init_ui_fonts(base_px=15.5)
    apply_ui_theme(True)
    impl = GlfwRenderer(window)

    root_dir = Path(__file__).resolve().parents[2]
    app = AppContext(ctx, root_dir, maze, calib_path=calib_path)
    ui_state = UIState(available_mazes=app.list_available_mazes())
    load_last_victim_preset(root_dir, ui_state)
    ui_state.maze_status = app.rebuild_scene(
        maze,
        floor_preset_idx=ui_state.floor_preset_idx,
        wall_preset_idx=ui_state.wall_preset_idx,
        alu_preset_idx=ui_state.alu_preset_idx,
        reset_robot=True,
    )

    def on_scroll(win: glfw._GLFWwindow, xoff: float, yoff: float) -> None:
        impl.scroll_callback(win, xoff, yoff)
        if ui_state.sim_view_hovered or not imgui.get_io().want_capture_mouse:
            app.orbit.zoom(yoff)

    glfw.set_scroll_callback(window, on_scroll)

    prev_time = time.perf_counter()
    fps_smooth = 60.0
    space_was_down = False
    up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    try:
        while not glfw.window_should_close(window):
            # Poll completed background UI tasks (dataset load/save, ONNX eval, calib, CM5 deploy)
            ui_state.tasks.poll_completed()

            robot = app.robot
            res = app.resources
            need_3d_sim = (
                ui_state.active_workspace in (0, 2)
                or robot.auto_explore
                or robot.victim_signal.signaling
                or (ui_state.active_workspace == 3 and ui_state.vision.source_mode in (1, 2, 3))
            )
            eval_active = ui_state.eval_session is not None and not getattr(ui_state.eval_session, "done", True)
            evolve_sess = ui_state.evolve.session
            evolve_active = evolve_sess is not None and bool(getattr(evolve_sess.snapshot(), "running", False))
            any_active_work = (
                robot.auto_explore
                or ui_state.replay_playing
                or robot.victim_signal.signaling
                or ui_state.dataset_exporting
                or ui_state.pi_calib._polling
                or ui_state.cm5_vision._polling
                or ui_state.dataset_explorer.train_state.training
                or ui_state.tasks.has_running()
                or eval_active
                or evolve_active
                or ui_state.live_server.running
            )
            if any_active_work:
                glfw.poll_events()
            else:
                # Event-driven low-CPU idle wait (wakes immediately on input, 10 Hz max when idle)
                glfw.wait_events_timeout(0.10)
            impl.process_inputs()

            now = time.perf_counter()
            dt = max(1e-4, min(0.1, now - prev_time))
            prev_time = now
            fps_smooth = fps_smooth * 0.9 + (1.0 / max(dt, 1e-4)) * 0.1

            io = imgui.get_io()
            if ui_state.active_workspace == 0:
                app.orbit.handle_mouse(window, io.want_capture_mouse and not ui_state.sim_view_hovered, glfw)

            # Keyboard controls (WASD / Arrows + Space for Auto-Explore)
            fwd_in = 0.0
            turn_in = 0.0
            if not io.want_capture_keyboard:
                if glfw.get_key(window, glfw.KEY_W) == glfw.PRESS or glfw.get_key(window, glfw.KEY_UP) == glfw.PRESS:
                    fwd_in += 1.0
                if glfw.get_key(window, glfw.KEY_S) == glfw.PRESS or glfw.get_key(window, glfw.KEY_DOWN) == glfw.PRESS:
                    fwd_in -= 1.0
                if glfw.get_key(window, glfw.KEY_A) == glfw.PRESS or glfw.get_key(window, glfw.KEY_LEFT) == glfw.PRESS:
                    turn_in += 1.0
                if glfw.get_key(window, glfw.KEY_D) == glfw.PRESS or glfw.get_key(window, glfw.KEY_RIGHT) == glfw.PRESS:
                    turn_in -= 1.0

                space_down = glfw.get_key(window, glfw.KEY_SPACE) == glfw.PRESS
                if space_down and not space_was_down:
                    robot.auto_explore = not robot.auto_explore
                space_was_down = space_down

            # Physics / replay step
            if ui_state.replay_playing and robot.replay_frames:
                robot.auto_explore = False
                res.replay_acc += dt * max(1.0, float(ui_state.sim_speed))
                while res.replay_acc >= 0.15:
                    res.replay_acc -= 0.15
                    ui_state.replay_idx += 1
                    if ui_state.replay_idx >= len(robot.replay_frames):
                        ui_state.replay_idx = len(robot.replay_frames) - 1
                        ui_state.replay_playing = False
                        break
                robot.apply_replay_frame(ui_state.replay_idx)
                robot_model = robot.model_matrix()
                l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = robot.side_cameras_and_leds()
            elif need_3d_sim or fwd_in != 0.0 or turn_in != 0.0:
                spd_mult = max(1.0, float(ui_state.sim_speed)) if robot.auto_explore else 1.0
                total_sim_dt = dt * spd_mult
                n_sub = max(1, min(25, int(math.ceil(total_sim_dt / 0.025))))
                sub_dt = total_sim_dt / n_sub
                for _ in range(n_sub):
                    robot.update(sub_dt, fwd_in, turn_in)
                if ui_state.live_server.running and not robot.auto_explore:
                    ext_pose = ui_state.live_server.state.get_pose_copy()
                    if ext_pose is not None:
                        robot.x = float(ext_pose.get("x", robot.x))
                        robot.z = float(ext_pose.get("z", robot.z))
                        if "yaw_deg" in ext_pose:
                            robot.yaw_rad = math.radians(float(ext_pose["yaw_deg"]))
                robot_model = robot.model_matrix()
                l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = robot.side_cameras_and_leds()
            else:
                robot_model = robot.model_matrix()
                l_pos = l_rot = r_pos = r_rot = led_pos = led_dir = None  # type: ignore[assignment]

            fb_w, fb_h = glfw.get_framebuffer_size(window)
            win_w, win_h = glfw.get_window_size(window)

            if ui_state.active_workspace == 0:
                scene_sig = _scene_signature(app, ui_state)
                if res.last_sim_sig != scene_sig:
                    res.last_sim_sig = scene_sig
                    app.renderer.begin_frame(app.lighting, led_pos=led_pos, led_dir=led_dir)
                    app.renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=app.lighting)
                    app.rig.render(
                        renderer=app.renderer,
                        left_pos=l_pos,
                        left_rot=l_rot,
                        right_pos=r_pos,
                        right_rot=r_rot,
                        robot_model=robot_model,
                        led_pos=led_pos,
                        led_dir=led_dir,
                        lighting=app.lighting,
                        params=app.fisheye,
                    )

                if ui_state.follow_robot:
                    app.orbit.target = np.array([robot.x, robot.y + 0.05, robot.z], dtype=np.float32)

                dpi_x = fb_w / max(float(win_w), 1.0)
                dpi_y = fb_h / max(float(win_h), 1.0)
                sv_w, sv_h = ui_state.sim_view_size
                vp_w = max(128, int(sv_w * dpi_x))
                vp_h = max(128, int(sv_h * dpi_y))
                sim_fbo, sim_tex = res.ensure_sim_fbo(ctx, vp_w, vp_h)
                ui_state.sim_view_tex_glo = sim_tex.glo

                vp_sig = (
                    scene_sig,
                    vp_w,
                    vp_h,
                    round(app.orbit.yaw, 4),
                    round(app.orbit.pitch, 4),
                    round(app.orbit.distance, 4),
                    round(float(app.orbit.target[0]), 4),
                    round(float(app.orbit.target[1]), 4),
                    round(float(app.orbit.target[2]), 4),
                    ui_state.show_debug_rays,
                    ui_state.show_3d_map,
                    len(robot.visited_tiles),
                    len(robot.mapped_victims),
                    app.lighting.show_light_fixtures,
                    robot.victim_signal.blink_on,
                )
                if res.last_vp_sig != vp_sig:
                    res.last_vp_sig = vp_sig
                    aspect = vp_w / max(vp_h, 1)
                    cam_pos = app.orbit.position()
                    view = mat4_look_at(cam_pos, app.orbit.target, up_vec)
                    proj = mat4_perspective(48.0, aspect, 0.03, 25.0)
                    vp_main = proj @ view
                    app.renderer.render_scene(
                        fbo=sim_fbo,
                        viewport=(0, 0, vp_w, vp_h),
                        vp_matrix=vp_main,
                        cam_pos=cam_pos,
                        robot_model=robot_model,
                        led_pos=led_pos,
                        led_dir=led_dir,
                        lighting=app.lighting,
                        include_robot=True,
                    )
                    _render_debug_overlay(app, ui_state, vp_main, vp_w, vp_h)
            else:
                if ui_state.active_workspace == 3 and ui_state.vision.source_mode in (1, 2, 3):
                    vis_sig = _scene_signature(app, ui_state)
                    if res.last_sim_sig != vis_sig:
                        res.last_sim_sig = vis_sig
                        app.renderer.begin_frame(app.lighting, led_pos=led_pos, led_dir=led_dir)
                        app.renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=app.lighting)
                        app.rig.render(
                            renderer=app.renderer,
                            left_pos=l_pos,
                            left_rot=l_rot,
                            right_pos=r_pos,
                            right_rot=r_rot,
                            robot_model=robot_model,
                            led_pos=led_pos,
                            led_dir=led_dir,
                            lighting=app.lighting,
                            params=app.fisheye,
                        )
                if ui_state.active_workspace == 3:
                    _update_vision_workspace(app, ui_state)
                if ui_state.active_workspace == 4:
                    sync_dataset_textures(ctx, ui_state.dataset_explorer)
                if ui_state.active_workspace == 5:
                    pi_rgb = ui_state.pi_calib.pop_latest_rgb()
                    if pi_rgb is not None:
                        ph, pw = pi_rgb.shape[:2]
                        if res.pi_stream_tex is None or res.pi_stream_tex.size != (pw, ph):
                            if res.pi_stream_tex is not None:
                                res.pi_stream_tex.release()
                            res.pi_stream_tex = ctx.texture((pw, ph), 3)
                            res.pi_stream_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                        res.pi_stream_tex.write(pi_rgb.tobytes())
                        ui_state.pi_calib.stream_glo = res.pi_stream_tex.glo
                    cm5_rgb = ui_state.cm5_vision.pop_latest_rgb()
                    if cm5_rgb is not None:
                        ch, cw = cm5_rgb.shape[:2]
                        if res.cm5_vis_tex is None or res.cm5_vis_tex.size != (cw, ch):
                            if res.cm5_vis_tex is not None:
                                res.cm5_vis_tex.release()
                            res.cm5_vis_tex = ctx.texture((cw, ch), 3)
                            res.cm5_vis_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                        res.cm5_vis_tex.write(cm5_rgb.tobytes())
                        ui_state.cm5_vision.stream_glo = res.cm5_vis_tex.glo

                ctx.screen.use()
                ctx.viewport = (0, 0, fb_w, fb_h)
                ctx.clear(0.08, 0.09, 0.11, 1.0)

            # Victim Detection + Stand & Blink + 3D Sim Detection Previews (async PBO readback)
            det_sig = (res.last_sim_sig, ui_state.vision.graph.graph_version, ui_state.active_workspace)
            det_due = (now - res.last_det_t) >= 0.065 or res.last_det_ver != ui_state.vision.graph.graph_version
            run_vis_on_cams = (
                ui_state.active_workspace == 0
                and res.last_det_sig != det_sig
                and det_due
            ) or (
                robot.victim_signal.cfg.enabled
                and not robot.victim_signal.signaling
                and robot.victim_signal.armed
                and ui_state.active_workspace in (0, 3)
                and det_due
                and any(n.op in ("onnx_classifier", "smiley_32x32") for n in ui_state.vision.graph.nodes.values())
            )
            if run_vis_on_cams or robot.victim_signal.signaling:
                s_tile = app.maze.settings.tile_size_m
                cur_tile = (
                    max(0, min(app.maze.cols - 1, int(robot.x // s_tile))),
                    max(0, min(app.maze.rows - 1, int(robot.z // s_tile))),
                    int(round(robot.y / max(app.maze.settings.wall_height_m, 0.05))),
                )
                best_det: tuple[str, float] | None = None
                best_cam = "right"
                if run_vis_on_cams:
                    res.last_det_sig = det_sig
                    res.last_det_t = now
                    res.last_det_ver = ui_state.vision.graph.graph_version
                    vg = ui_state.vision.graph
                    vg.active_calib = app.fisheye

                    l_bgr, l_ok = app.rig.read_bgr_async("left")
                    if not l_ok or l_bgr is None:
                        l_bgr = read_gl_texture_bgr(app.rig.left.out_tex)
                    out_l = vg.evaluate(l_bgr, collect_previews=False, collect_roi_crops=False)
                    if vg.last_detection is not None:
                        best_det = vg.last_detection
                        best_cam = "left"
                    if ui_state.active_workspace == 0 and out_l is not None:
                        res.sim_det_l_tex = upload_bgr_to_gl_texture(ctx, res.sim_det_l_tex, out_l)
                        ui_state.sim_det_left_glo = res.sim_det_l_tex.glo

                    r_bgr, r_ok = app.rig.read_bgr_async("right")
                    if not r_ok or r_bgr is None:
                        r_bgr = read_gl_texture_bgr(app.rig.right.out_tex)
                    out_r = vg.evaluate(r_bgr, collect_previews=False, collect_roi_crops=False)
                    if vg.last_detection is not None and (best_det is None or vg.last_detection[1] > best_det[1]):
                        best_det = vg.last_detection
                        best_cam = "right"
                    if ui_state.active_workspace == 0 and out_r is not None:
                        res.sim_det_r_tex = upload_bgr_to_gl_texture(ctx, res.sim_det_r_tex, out_r)
                        ui_state.sim_det_right_glo = res.sim_det_r_tex.glo

                if robot.victim_signal.cfg.enabled:
                    wall_ok = robot.has_left_wall() if best_cam == "left" else robot.has_right_wall()
                    if best_det is not None and wall_ok:
                        cog_sub = ""
                        for vn in ui_state.vision.graph.nodes.values():
                            if vn.op == "cognitive_rings" and vn.last_info and vn.last_info != "gated":
                                cog_sub = str(vn.last_info)
                                break
                        robot.record_mapped_victim(best_cam, best_det[0], sub_label=cog_sub, conf=best_det[1])
                    robot.victim_signal.update(dt * max(1.0, float(ui_state.sim_speed)), cur_tile, best_det, wall_ok=wall_ok)

            # ImGui HUD
            imgui.new_frame()
            actions = draw_hud(
                win_w, win_h, fps_smooth, app.maze, robot, app.lighting, app.fisheye, app.rig, ui_state
            )

            if actions.wall_changed and app.wall_item is not None:
                app.wall_item.material = app.get_wall_mat(ui_state.wall_preset_idx)
            if actions.alu_changed and app.posts_item is not None:
                app.posts_item.material = app.get_alu_mat(ui_state.alu_preset_idx)
            if actions.floor_changed and app.white_floor_item is not None:
                app.white_floor_item.material = app.get_floor_mat(ui_state.floor_preset_idx)

            if actions.maze_to_load is not None:
                cand = Path(actions.maze_to_load)
                if not cand.is_absolute():
                    cand = root_dir / cand
                try:
                    ui_state.maze_status = app.load_maze_file(
                        cand,
                        floor_preset_idx=ui_state.floor_preset_idx,
                        wall_preset_idx=ui_state.wall_preset_idx,
                        alu_preset_idx=ui_state.alu_preset_idx,
                    )
                except Exception as exc:
                    ui_state.maze_status = f"Import error: {exc}"

            if actions.generate_requested:
                gen_dict = generate_rcjmaze_2027(ui_state.gen_cfg)
                ui_state.maze_status = app.rebuild_scene(
                    _load_rcjmaze_2027(gen_dict),
                    floor_preset_idx=ui_state.floor_preset_idx,
                    wall_preset_idx=ui_state.wall_preset_idx,
                    alu_preset_idx=ui_state.alu_preset_idx,
                    reset_robot=True,
                )

            if actions.rebuild_3d_from_maze:
                ui_state.maze_status = app.rebuild_scene(
                    app.maze,
                    floor_preset_idx=ui_state.floor_preset_idx,
                    wall_preset_idx=ui_state.wall_preset_idx,
                    alu_preset_idx=ui_state.alu_preset_idx,
                    reset_robot=False,
                )

            if actions.run_maze_eval:
                selected_combos = [
                    c for c, en in zip(ui_state.eval_combos, ui_state.eval_combo_enabled) if en
                ]
                for sc in selected_combos:
                    sc.target_speed = float(ui_state.eval_speed)
                if selected_combos:
                    ui_state.eval_results = []
                    ui_state.eval_selected_idx = 0
                    ui_state.eval_session = start_eval_session(
                        maze=app.maze,
                        combos=selected_combos,
                        renderer=app.renderer,
                        rig=app.rig,
                        wall_aabbs=app.robot.wall_aabbs,
                        lighting=app.lighting,
                        fisheye=app.fisheye,
                        max_sim_s=float(ui_state.eval_max_sim_s),
                        cam_hz=float(ui_state.eval_cam_hz),
                    )
            if actions.cancel_maze_eval and ui_state.eval_session is not None:
                ui_state.eval_session.cancelled = True
                ui_state.eval_session.done = True
            if ui_state.eval_session is not None and not ui_state.eval_session.done:
                step_eval_session(ui_state.eval_session, budget_ms=14.0)
                ui_state.eval_results = list(ui_state.eval_session.results)

            if actions.jump_to_pose is not None:
                jx, jy, jz, jyaw = actions.jump_to_pose
                app.robot.auto_explore = False
                ui_state.replay_playing = False
                app.robot.x, app.robot.y, app.robot.z, app.robot.yaw_rad = float(jx), float(jy), float(jz), float(jyaw)
                app.orbit.target = np.array([app.robot.x, app.robot.y + 0.05, app.robot.z], dtype=np.float32)
                ui_state.active_workspace = 0

            if actions.load_eval_replay and ui_state.eval_results:
                sel_r = ui_state.eval_results[max(0, min(ui_state.eval_selected_idx, len(ui_state.eval_results) - 1))]
                if sel_r.replay_frames:
                    app.robot.auto_explore = False
                    app.robot.replay_frames = list(sel_r.replay_frames)
                    ui_state.replay_idx = 0
                    ui_state.replay_playing = True
                    app.robot.apply_replay_frame(0)
                    ui_state.active_workspace = 0

            if (ui_state.active_workspace == 6 or (ui_state.active_workspace == 0 and ui_state.arena_show_benchmark)) and ui_state.eval_results:
                sel_r = ui_state.eval_results[max(0, min(ui_state.eval_selected_idx, len(ui_state.eval_results) - 1))]
                if sel_r.victim_matches:
                    v_i = max(0, min(ui_state.eval_selected_victim_idx, len(sel_r.victim_matches) - 1))
                    snap_sig = (ui_state.eval_selected_idx, v_i, sel_r.combo_name)
                    if res.last_eval_snap_sig != snap_sig:
                        res.last_eval_snap_sig = snap_sig
                        vm = sel_r.victim_matches[v_i]
                        sb = vm.get("snapshot_bgr")
                        ab = vm.get("ann_bgr")
                        if sb is not None:
                            res.eval_snap_tex = upload_bgr_to_gl_texture(ctx, res.eval_snap_tex, sb)
                            ui_state.eval_snap_glo = res.eval_snap_tex.glo
                        else:
                            ui_state.eval_snap_glo = 0
                        if ab is not None:
                            res.eval_ann_tex = upload_bgr_to_gl_texture(ctx, res.eval_ann_tex, ab)
                            ui_state.eval_ann_glo = res.eval_ann_tex.glo
                        else:
                            ui_state.eval_ann_glo = 0

            # Genetic Vision Evolver actions & live champion preview texture sync
            ev = ui_state.evolve
            if ev.request_build_benchmark:
                ev.request_build_benchmark = False
                from .vision.genetic_evolver import (
                    build_3d_benchmark_pack,
                    build_cached_maze_benchmark,
                    build_synthetic_benchmark_pack,
                )
                try:
                    if ev.benchmark_mode_idx == 0:
                        ev.samples = build_3d_benchmark_pack(
                            maze=app.maze,
                            renderer=app.renderer,
                            rig=app.rig,
                            fisheye=app.fisheye,
                            robot_model=robot_model,
                            wall_aabbs=app.robot.wall_aabbs,
                            lighting=app.lighting,
                            num_samples=int(ev.num_samples),
                            holdout_frac=float(ev.holdout_frac),
                        )
                    elif ev.benchmark_mode_idx == 1:
                        ev.samples = build_cached_maze_benchmark(
                            maze=app.maze,
                            renderer=app.renderer,
                            rig=app.rig,
                            wall_aabbs=app.robot.wall_aabbs,
                            lighting=app.lighting,
                            fisheye=app.fisheye,
                            max_sim_s=float(ev.maze_sim_s),
                            holdout_frac=float(ev.holdout_frac),
                        )
                    else:
                        ev.samples = build_synthetic_benchmark_pack(
                            num_samples=int(ev.num_samples),
                            holdout_frac=float(ev.holdout_frac),
                        )
                    ev.preview_sample_idx = 0
                    res.last_evolve_preview_key = None
                    ev.status_msg = f"Benchmark ready: {len(ev.samples)} labeled samples."
                except Exception as exc:
                    ev.status_msg = f"Benchmark build error: {exc}"

            if ev.session is not None:
                ev_snap = ev.session.snapshot()
                active_ind = ev_snap.champion
                if 0 <= ev.selected_pareto_idx < len(ev_snap.pareto_front):
                    active_ind = ev_snap.pareto_front[ev.selected_pareto_idx]

                if ev.request_load_champion and active_ind is not None:
                    ev.request_load_champion = False
                    ev_graph = getattr(active_ind, "graph", None) or active_ind.genome.to_vision_graph()
                    ev_graph.active_calib = app.fisheye
                    ui_state.vision.active_tab.graph = ev_graph
                    ui_state.vision.active_tab.name = f"Evolved G{ev_snap.generation}"
                    ui_state.perception_stage = 0
                    ui_state.active_workspace = 3
                    ev.status_msg = f"Loaded Gen {ev_snap.generation} champion into Vision Lab."

                if ev.request_export_cpp and active_ind is not None:
                    ev.request_export_cpp = False
                    from .vision.cpp_export import export_graph_to_cpp
                    ev_graph = getattr(active_ind, "graph", None) or active_ind.genome.to_vision_graph()
                    cpp_code = export_graph_to_cpp(ev_graph)
                    out_cpp = root_dir / "assets" / "vision_pipelines" / "evolved_champion.cpp"
                    out_cpp.parent.mkdir(parents=True, exist_ok=True)
                    out_cpp.write_text(cpp_code, encoding="utf-8")
                    ev.status_msg = f"Exported C++ -> {out_cpp.name} ({len(cpp_code)} bytes)"

                if ev.request_save_json and active_ind is not None:
                    ev.request_save_json = False
                    from .vision.graph import save_vision_graph
                    ev_graph = getattr(active_ind, "graph", None) or active_ind.genome.to_vision_graph()
                    out_json = root_dir / "assets" / "vision_pipelines" / "evolved_champion.json"
                    out_json.parent.mkdir(parents=True, exist_ok=True)
                    save_vision_graph(ev_graph, out_json)
                    ev.status_msg = f"Saved preset -> {out_json.name}"

                if ui_state.active_workspace == 7 and active_ind is not None and ev.samples:
                    s_idx = max(0, min(ev.preview_sample_idx, len(ev.samples) - 1))
                    ev.preview_sample_idx = s_idx
                    prev_key = (id(active_ind), s_idx, ev_snap.generation)
                    if res.last_evolve_preview_key != prev_key:
                        res.last_evolve_preview_key = prev_key
                        if hasattr(active_ind, "graph"):
                            from .evolution import render_candidate_preview
                            prev_bgr, prev_info = render_candidate_preview(active_ind, ev.samples[s_idx])
                        else:
                            from .vision.genetic_evolver import render_champion_preview
                            prev_bgr, prev_info = render_champion_preview(active_ind.genome, ev.samples[s_idx])
                        res.evolve_preview_tex = upload_bgr_to_gl_texture(ctx, res.evolve_preview_tex, prev_bgr)
                        ev.preview_tex_glo = res.evolve_preview_tex.glo
                        ev.preview_info = prev_info

            if actions.center_camera:
                app.orbit.center_on_maze(app.maze, reset_distance=True)

            if actions.export_path is not None:
                out_p = Path(actions.export_path)
                if not out_p.is_absolute():
                    out_p = root_dir / out_p
                try:
                    saved = save_rcjmaze_json(maze_data_to_rcjmaze_2027(app.maze), out_p)
                    ui_state.available_mazes = app.list_available_mazes()
                    ui_state.maze_status = f"Saved: {saved.name}"
                except Exception as exc:
                    ui_state.maze_status = f"Export error: {exc}"

            if actions.capture_victim_view:
                save_last_victim_preset(root_dir, ui_state)
                pool = filter_victims_by_category(app.maze.victims, ui_state.victim_category_idx)
                if not ui_state.dataset_include_wall_fakes and ui_state.victim_category_idx == 0:
                    pool = [pv for pv in pool if not pv.subtype.startswith("fake")]
                if not pool and not (ui_state.dataset_studio_1wall and ui_state.dataset_synth_all):
                    ui_state.victim_view_info = "No victims in selected category."
                else:
                    if ui_state.dataset_studio_1wall and ui_state.dataset_synth_all and ui_state.victim_view_idx == 0:
                        c_pool = SYNTH_CLASS_PRESETS[ui_state.dataset_synth_preset_idx][1]
                        if not ui_state.dataset_include_wall_fakes:
                            c_pool = [s for s in c_pool if not s.startswith("fake") and s != "__random_unknown__"] or ["happy", "sad", "neutral"]
                        v = _build_synthetic_victim(
                            0, 0, 0, "north", random.choice(c_pool),
                            app.maze.settings.tile_size_m, app.maze.settings.wall_height_m, random.Random(),
                            smiley_var=ui_state.smiley_var,
                        )
                    else:
                        v = (
                            random.choice(pool)
                            if ui_state.victim_view_idx == 0
                            else pool[min(ui_state.victim_view_idx - 1, len(pool) - 1)]
                        )

                    if ui_state.dataset_studio_1wall:
                        cfg_idx = random.randrange(len(STUDIO_CONFIGS))
                        sp, _, cfg_name = render_studio_victim_pose(
                            ctx, cfg_idx, v, app.maze.settings, app.rig, app.fisheye,
                            robot_model, ui_state.pose_range, ui_state.light_var, ui_state.noise_var, app.lighting,
                        )
                        loc_str = f"Studio: {cfg_name}"
                    else:
                        sp = None
                        tile = app.maze.tiles.get((v.col, v.row, v.elevation_level))
                        base_y = tile.elevation_m if tile else 0.0
                        for _ in range(12):
                            cand_sp = sample_victim_render_pose(
                                app.maze, v, app.robot.wall_aabbs, ui_state.pose_range,
                                ui_state.light_var, ui_state.noise_var, app.lighting,
                            )
                            gt = project_victim_bbox_fisheye(
                                cand_sp.v_pos, cand_sp.r_wall, max(0.015, v.diameter_m * 0.5),
                                cand_sp.c_pos, cand_sp.c_rot, app.fisheye, app.rig.out_width, app.rig.out_height,
                            )
                            if gt is not None and (gt[2] - gt[0]) >= 10 and (gt[3] - gt[1]) >= 10:
                                if _is_segment_clear_of_walls(cand_sp.c_pos, cand_sp.v_pos, app.robot.wall_aabbs, base_y, app.maze.settings.wall_height_m):
                                    sp = cand_sp
                                    break
                        if sp is None:
                            sp = sample_victim_render_pose(
                                app.maze, v, app.robot.wall_aabbs, ui_state.pose_range,
                                ui_state.light_var, ui_state.noise_var, app.lighting,
                            )
                        if ui_state.dataset_synth_all:
                            randomize_victim_in_place(v, vary_subtype=(ui_state.victim_view_idx == 0), smiley_var=ui_state.smiley_var)
                            if v.id in app.victim_items:
                                refresh_victim_gpu_material(app.renderer, app.victim_items[v.id], v)
                                res.last_sim_sig = None
                        app.renderer.begin_frame(sp.lighting, led_pos=sp.led_pos, led_dir=sp.led_dir)
                        app.renderer.render_shadow_map(robot_model, led_pos=sp.led_pos, led_dir=sp.led_dir, lighting=sp.lighting)
                        app.rig.render_victim_pose(app.renderer, sp.c_pos, sp.c_rot, robot_model, sp.led_pos, sp.led_dir, sp.lighting, app.fisheye)
                        loc_str = f"Floor {v.elevation_level} | Cell ({v.col},{v.row}) {v.wall_side}"

                    res.last_victim_grain = sp.grain_sigma
                    res.last_victim_jpeg = sp.jpeg_quality
                    res.last_victim_mb = sp.motion_blur_k
                    res.last_victim_vig = sp.vignette_strength
                    res.last_victim_ca = sp.chromatic_shift_px
                    res.victim_frame_gen += 1
                    ui_state.victim_view_info = (
                        f"Victim: {v.id} ({v.type}: {v.subtype})\n"
                        f"{loc_str}\n"
                        f"Dist: {sp.dist_m*100:.1f} cm | H: {sp.cam_height_m*100:.1f} cm | Yaw: {sp.yaw_deg:+.1f} deg\n"
                        f"LED: {sp.lighting.led_left_brightness:.2f} | Exp: {sp.lighting.exposure:.2f} | "
                        f"Temp: {sp.lighting.overhead_lights[0].kelvin:.0f}K | Noise: {sp.lighting.surface_noise:.2f}"
                    )

            if actions.generate_fast2d and not ui_state.dataset_exporting:
                save_last_victim_preset(root_dir, ui_state)
                out_p = Path(ui_state.dataset_out_dir.strip())
                if not out_p.is_absolute():
                    out_p = root_dir / out_p
                sz = 32 if ui_state.dataset_fast2d_size_idx == 0 else 64
                res.export_gen = iter_generate_fast_2d_dataset(
                    out_dir=out_p,
                    num_samples=ui_state.dataset_samples,
                    size=sz,
                    seed=ui_state.dataset_seed,
                    class_preset_idx=ui_state.dataset_fast2d_preset_idx,
                    smiley_var=ui_state.smiley_var,
                    group_unknown=ui_state.dataset_group_unknown,
                    bw_mode=ui_state.dataset_fast2d_bw,
                    perspective_max_deg=ui_state.dataset_fast2d_persp_deg,
                    noise_max=ui_state.dataset_fast2d_noise_max,
                    append=ui_state.dataset_append,
                    white_outside=ui_state.dataset_fast2d_white_outside,
                    fake_white_ratio=ui_state.dataset_fast2d_fake_white_ratio,
                    rim_pad_min=ui_state.dataset_fast2d_rim_pad_min,
                    rim_pad_max=ui_state.dataset_fast2d_rim_pad_max,
                    blur_prob=ui_state.dataset_fast2d_blur_prob,
                    jpeg_min=ui_state.dataset_fast2d_jpeg_min,
                    gain_min=ui_state.dataset_fast2d_gain_min,
                    gain_max=ui_state.dataset_fast2d_gain_max,
                )
                ui_state.dataset_exporting = True
                ui_state.dataset_progress = 0.0
                ui_state.dataset_progress_text = f"0/{ui_state.dataset_samples}"
                ui_state.dataset_status = f"Generating Fast 2D {sz}x{sz}..."

            if actions.export_dataset and not ui_state.dataset_exporting:
                save_last_victim_preset(root_dir, ui_state)
                pool = filter_victims_by_category(app.maze.victims, ui_state.victim_category_idx)
                if not ui_state.dataset_include_wall_fakes and ui_state.victim_category_idx == 0:
                    pool = [pv for pv in pool if not pv.subtype.startswith("fake")]
                if pool or ui_state.dataset_studio_1wall:
                    roi_graph = resolve_dataset_roi_graph(ui_state, root_dir)
                    roi_graph.active_calib = app.fisheye
                    res.export_gen = iter_export_32x32_dataset(
                        maze=app.maze,
                        victims=pool,
                        renderer=app.renderer,
                        rig=app.rig,
                        fisheye=app.fisheye,
                        robot_model=robot_model,
                        wall_aabbs=app.robot.wall_aabbs,
                        base_lighting=app.lighting,
                        graph=roi_graph,
                        out_dir=root_dir / ui_state.dataset_out_dir.strip(),
                        num_samples=ui_state.dataset_samples,
                        pose_range=ui_state.pose_range,
                        light_var=ui_state.light_var,
                        noise_var=ui_state.noise_var,
                        seed=ui_state.dataset_seed,
                        roi_mode=ui_state.dataset_roi_mode,
                        gt_bw_mode=(1 if ui_state.dataset_fast2d_bw else 0),
                        save_fp_negatives=ui_state.dataset_save_fp,
                        synthesize_variations=ui_state.dataset_synth_all,
                        include_fakes=ui_state.dataset_include_wall_fakes,
                        synth_class_preset_idx=ui_state.dataset_synth_preset_idx,
                        use_studio_1wall=ui_state.dataset_studio_1wall,
                        victim_items=app.victim_items,
                        difficulty=("off", "easy", "medium", "hard")[min(max(ui_state.dataset_curriculum_idx, 0), 3)],
                        curriculum_seed=ui_state.dataset_curriculum_seed,
                        smiley_var=ui_state.smiley_var,
                        group_unknown=ui_state.dataset_group_unknown,
                        append=ui_state.dataset_append,
                        size=(32 if ui_state.dataset_fast2d_size_idx == 0 else 64),
                    )
                    ui_state.dataset_exporting = True
                    ui_state.dataset_progress = 0.0
                    ui_state.dataset_progress_text = f"0/{ui_state.dataset_samples}"
                    ui_state.dataset_status = "Exporting..."
                else:
                    ui_state.dataset_status = "No victims in selected category."

            if actions.cancel_export and res.export_gen is not None:
                res.export_gen.close()
                res.export_gen = None
                ui_state.dataset_exporting = False
                ui_state.dataset_status = "Export cancelled."

            if res.export_gen is not None:
                t_slice = time.perf_counter()
                try:
                    while time.perf_counter() - t_slice < 0.025:
                        done, tot, gt_v, fp_v, miss_v, exp_res = next(res.export_gen)
                        ui_state.dataset_progress = done / max(float(tot), 1.0)
                        ui_state.dataset_progress_text = f"{done}/{tot} (GT:{gt_v} FP:{fp_v} Miss:{miss_v})"
                        if exp_res is not None:
                            res.export_gen = None
                            ui_state.dataset_exporting = False
                            if "added" in exp_res:
                                ui_state.dataset_status = (
                                    f"Generated {exp_res['added']} Fast-2D {exp_res['size']}x{exp_res['size']} "
                                    f"(Total: {exp_res['total']} | Classes: {', '.join(exp_res['classes'])})"
                                )
                            else:
                                ui_state.dataset_status = (
                                    f"Exported {exp_res['count']} samples (GT:{exp_res['gt_valid']} FP:{exp_res['fp_saved']} Miss:{exp_res['missed']})"
                                )
                            ui_state.dataset_explorer.dataset_dir = ui_state.dataset_out_dir.strip()
                            ui_state.dataset_explorer.train_state.dataset_dir = ui_state.dataset_out_dir.strip()
                            load_dataset_async(ui_state.dataset_explorer, root_dir)
                            break
                except StopIteration:
                    res.export_gen = None
                    ui_state.dataset_exporting = False

            ctx.screen.use()
            imgui.render()
            impl.render(imgui.get_draw_data())
            glfw.swap_buffers(window)
    finally:
        if ui_state.evolve.session is not None:
            try:
                ui_state.evolve.session.stop()
            except Exception:
                pass
        stop_pi_stream_polling(ui_state.pi_calib)
        stop_cm5_vision_polling(ui_state.cm5_vision)
        ui_state.live_server.stop()
        app.release()
        impl.shutdown()
        implot.destroy_context()
        glfw.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description="RCJ Rescue Maze 2027 3D Fisheye Simulator")
    parser.add_argument("--maze", type=Path, default=_default_maze_path(), help="Path to maze JSON")
    parser.add_argument("--calib", type=Path, default=None, help="Optional OpenCV fisheye JSON")
    args = parser.parse_args()
    run_app(args.maze, args.calib)


if __name__ == "__main__":
    main()
