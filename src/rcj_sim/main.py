"""Entrypoint for the RCJ Rescue Maze 2027 3D Simulator & Dual Fisheye Viewer."""

from __future__ import annotations
import argparse
import copy
import math
from pathlib import Path
import random
import time

import cv2
import glfw
from imgui_bundle import imgui
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer
import moderngl
import numpy as np

from .dataset_explorer import load_dataset, sync_dataset_textures
from .dataset_exporter import (
    STUDIO_CONFIGS,
    SYNTH_CLASS_PRESETS,
    _build_synthetic_victim,
    _is_segment_clear_of_walls,
    iter_export_32x32_dataset,
    iter_generate_fast_2d_dataset,
    randomize_victim_in_place,
    refresh_victim_gpu_material,
    render_studio_victim_pose,
    sample_victim_render_pose,
)
from .fisheye_rig import DualFisheyeRig, FisheyeParams, project_victim_bbox_fisheye
from .math3d import mat4_look_at, mat4_perspective
from .maze_generator import generate_rcjmaze_2027, maze_data_to_rcjmaze_2027, save_rcjmaze_json
from .maze_schema import MazeData, load_maze
from .mesh_builder import (
    build_alu_posts_mesh,
    build_floor_meshes,
    build_robot_meshes,
    build_victim_mesh,
    build_walls_mesh,
)
from .cm5_vision_hub import stop_cm5_vision_polling
from .pbr_renderer import DebugLinesRenderer, LightingSettings, PBRRenderer
from .pi_calib_hub import stop_pi_stream_polling
from .robot_controller import RobotController
from .textures import (
    generate_alu_extrusion_pbr,
    generate_floor_tile_pbr,
    generate_plaster_wall_pbr,
    generate_victim_pbr,
    generate_white_wall_pbr,
    load_alu_4k_pbr,
    load_alu_metal009_4k_pbr,
    load_plywood_4k_pbr,
)
from .ui_overlay import UIState, apply_ui_theme, draw_hud, filter_victims_by_category, resolve_dataset_roi_graph
from .vision_pipeline import apply_sensor_noise, read_gl_texture_bgr, upload_bgr_to_gl_texture


class OrbitCamera:
    """Smooth 3rd-person orbit camera around the maze / robot."""

    def __init__(self, target: np.ndarray, distance: float = 1.65) -> None:
        self.target = target.astype(np.float32)
        self.distance = distance
        self.yaw = -0.65
        self.pitch = 0.72
        self._dragging = False
        self._last_x = 0.0
        self._last_y = 0.0

    def handle_mouse(self, window: glfw._GLFWwindow, want_mouse: bool) -> None:
        if want_mouse:
            self._dragging = False
            return
        left_down = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        right_down = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
        cx, cy = glfw.get_cursor_pos(window)
        if left_down or right_down:
            if self._dragging:
                dx = cx - self._last_x
                dy = cy - self._last_y
                if left_down:
                    self.yaw -= dx * 0.006
                    self.pitch = max(0.15, min(1.48, self.pitch + dy * 0.006))
                elif right_down:
                    pan_scale = self.distance * 0.0014
                    right_x = math.cos(self.yaw)
                    right_z = -math.sin(self.yaw)
                    fwd_x = -math.sin(self.yaw)
                    fwd_z = -math.cos(self.yaw)
                    self.target[0] -= (dx * right_x - dy * fwd_x) * pan_scale
                    self.target[2] -= (dx * right_z - dy * fwd_z) * pan_scale
            self._dragging = True
            self._last_x, self._last_y = cx, cy
        else:
            self._dragging = False

    def zoom(self, yoffset: float) -> None:
        self.distance = max(0.45, min(5.0, self.distance * (0.90 ** yoffset)))

    def position(self) -> np.ndarray:
        cp = math.cos(self.pitch)
        sp = math.sin(self.pitch)
        return self.target + np.array(
            [
                self.distance * cp * math.sin(self.yaw),
                self.distance * sp,
                self.distance * cp * math.cos(self.yaw),
            ],
            dtype=np.float32,
        )


def _default_maze_path() -> Path:
    here = Path(__file__).resolve()
    return here.parents[2] / "assets" / "sample_maze.json"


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
    imgui_io = imgui.get_io()
    imgui_io.config_flags |= imgui.ConfigFlags_.docking_enable
    apply_ui_theme(False)
    impl = GlfwRenderer(window)

    maze_extent = max(maze.cols, maze.rows) * maze.settings.tile_size_m
    renderer = PBRRenderer(ctx, maze_extent_m=maze_extent)

    root_dir = Path(__file__).resolve().parents[2]
    plywood_dir = root_dir / "assets" / "textures" / "plywood"
    alu_dir = root_dir / "assets" / "textures" / "aluminium"
    alu2_dir = root_dir / "assets" / "textures" / "aluminium2"

    # Preload shared material presets
    floor_white_mats = [
        renderer.upload_material(generate_floor_tile_pbr("white"), metallic=0.0),
        renderer.upload_material(generate_floor_tile_pbr("white_gloss"), metallic=0.04),
        renderer.upload_material(generate_floor_tile_pbr("white_scuffed"), metallic=0.0),
    ]
    floor_special_mats: dict[str, object] = {}

    wall_mats = [
        renderer.upload_material(load_plywood_4k_pbr(plywood_dir, white_painted=True), metallic=0.0),
        renderer.upload_material(load_plywood_4k_pbr(plywood_dir, white_painted=False), metallic=0.0),
        renderer.upload_material(generate_white_wall_pbr(size=512), metallic=0.0),
        renderer.upload_material(generate_plaster_wall_pbr(size=512), metallic=0.0),
    ]

    alu_mats = [
        renderer.upload_material(load_alu_4k_pbr(alu_dir), metallic=0.88),
        renderer.upload_material(load_alu_metal009_4k_pbr(alu2_dir), metallic=0.92),
        renderer.upload_material(generate_alu_extrusion_pbr(dark=False), metallic=0.88),
        renderer.upload_material(generate_alu_extrusion_pbr(dark=True), metallic=0.82),
    ]

    debug_lines = DebugLinesRenderer(ctx)

    # Upload CAD robot meshes (loaded from assets/models/robot.step)
    for mesh_data, rgb, rough in build_robot_meshes():
        mat = renderer.upload_solid_material(
            rgb,
            roughness_val=rough,
            metallic=0.35 if rough < 0.5 else 0.05,
        )
        item = renderer.create_draw_item(mesh_data, mat)
        if item:
            renderer.robot_items.append(item)

    rig = DualFisheyeRig(ctx, cube_size=320, out_width=640, out_height=480)
    lighting = LightingSettings()
    fisheye = FisheyeParams()
    if calib_path is not None:
        fisheye.load_calibration_json(calib_path)

    assets_dir = root_dir / "assets"
    avail = sorted(
        str(p.relative_to(root_dir))
        for p in assets_dir.iterdir()
        if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".rcjmaze"))
    )
    ui_state = UIState(available_mazes=avail)
    from .victim_presets import load_last_victim_preset, save_last_victim_preset
    load_last_victim_preset(root_dir, ui_state)
    orbit = OrbitCamera(
        target=np.array([maze_extent * 0.5, 0.05, maze_extent * 0.5], dtype=np.float32),
        distance=max(1.4, maze_extent * 0.95),
    )

    white_floor_item = None
    wall_item = None
    posts_item = None
    victim_items: dict[str, object] = {}
    pi_stream_tex: moderngl.Texture | None = None
    cm5_vis_tex: moderngl.Texture | None = None
    robot: RobotController

    def refresh_available_mazes() -> None:
        ui_state.available_mazes = sorted(
            str(p.relative_to(root_dir))
            for p in assets_dir.iterdir()
            if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".rcjmaze"))
        )

    def rebuild_scene_from_maze_data(new_maze: MazeData, reset_robot: bool = True) -> None:
        nonlocal maze, white_floor_item, wall_item, posts_item, robot
        for vi in victim_items.values():
            vi.material.release()
        renderer.clear_static_items()
        victim_items.clear()

        extent = max(new_maze.cols, new_maze.rows) * new_maze.settings.tile_size_m
        renderer.maze_extent_m = extent
        renderer.maze_center = extent * 0.5

        f_meshes = build_floor_meshes(new_maze)
        new_white_item = None
        for ftype, mesh in f_meshes.items():
            if len(mesh.indices) == 0:
                continue
            if ftype == "white":
                item = renderer.create_draw_item(mesh, floor_white_mats[ui_state.floor_preset_idx])
                new_white_item = item
            else:
                mat = floor_special_mats.get(ftype)
                if mat is None:
                    metallic = 0.65 if ftype == "silver" else 0.0
                    mat = renderer.upload_material(generate_floor_tile_pbr(ftype), metallic=metallic)
                    floor_special_mats[ftype] = mat
                item = renderer.create_draw_item(mesh, mat)
            if item:
                renderer.static_items.append(item)

        w_mesh, w_aabbs = build_walls_mesh(new_maze)
        new_wall_item = renderer.create_draw_item(w_mesh, wall_mats[ui_state.wall_preset_idx])
        if new_wall_item:
            renderer.static_items.append(new_wall_item)

        p_mesh, p_aabbs = build_alu_posts_mesh(new_maze)
        new_posts_item = renderer.create_draw_item(p_mesh, alu_mats[ui_state.alu_preset_idx])
        if new_posts_item:
            renderer.static_items.append(new_posts_item)
        w_aabbs.extend(p_aabbs)

        for v in new_maze.victims:
            v_mesh = build_victim_mesh(new_maze, v)
            v_mat = renderer.upload_material(generate_victim_pbr(v), metallic=0.0, repeat=False)
            v_item = renderer.create_draw_item(v_mesh, v_mat)
            if v_item:
                renderer.static_items.append(v_item)
                victim_items[v.id] = v_item

        maze = new_maze
        globals()["_last_sim_sig"] = None
        white_floor_item = new_white_item
        wall_item = new_wall_item
        posts_item = new_posts_item
        if reset_robot:
            robot = RobotController(maze=new_maze, wall_aabbs=w_aabbs)
        else:
            robot.maze = new_maze
            robot.wall_aabbs = w_aabbs

        orbit.target = np.array(
            [
                new_maze.cols * new_maze.settings.tile_size_m * 0.5,
                0.05,
                new_maze.rows * new_maze.settings.tile_size_m * 0.5,
            ],
            dtype=np.float32,
        )
        ui_state.maze_status = (
            f"Loaded: {new_maze.name} ({new_maze.cols}x{new_maze.rows}, "
            f"{len(new_maze.victims)} victims)"
        )

    def build_maze_scene(target_path: Path) -> None:
        rebuild_scene_from_maze_data(load_maze(target_path), reset_robot=True)

    build_maze_scene(maze_path)

    def on_scroll(win: glfw._GLFWwindow, xoff: float, yoff: float) -> None:
        impl.scroll_callback(win, xoff, yoff)
        if ui_state.sim_view_hovered or not imgui.get_io().want_capture_mouse:
            orbit.zoom(yoff)

    glfw.set_scroll_callback(window, on_scroll)

    prev_time = time.perf_counter()
    fps_smooth = 60.0
    space_was_down = False

    while not glfw.window_should_close(window):
        need_3d_sim = (
            ui_state.active_workspace in (0, 2)
            or robot.auto_explore
            or robot.victim_signal.signaling
            or (ui_state.active_workspace == 3 and ui_state.vision.source_mode in (1, 2, 3))
        )
        eval_active = ui_state.eval_session is not None and not getattr(ui_state.eval_session, "done", True)
        if robot.auto_explore or ui_state.replay_playing or robot.victim_signal.signaling or ui_state.dataset_exporting or ui_state.pi_calib._polling or ui_state.cm5_vision._polling or ui_state.dataset_explorer.train_state.training or eval_active:
            glfw.poll_events()
        else:
            glfw.wait_events_timeout(0.016)
        impl.process_inputs()

        now = time.perf_counter()
        dt = max(1e-4, now - prev_time)
        prev_time = now
        fps_smooth = fps_smooth * 0.9 + (1.0 / dt) * 0.1

        io = imgui.get_io()
        if ui_state.active_workspace == 0:
            orbit.handle_mouse(window, io.want_capture_mouse and not ui_state.sim_view_hovered)

        # Keyboard controls (WASD / Arrows + Space for Auto-Explore) - available from every tab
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

        if ui_state.replay_playing and robot.replay_frames:
            robot.auto_explore = False
            rp_acc = globals().get("_replay_acc", 0.0) + dt * max(1.0, float(ui_state.sim_speed))
            while rp_acc >= 0.15:
                rp_acc -= 0.15
                ui_state.replay_idx += 1
                if ui_state.replay_idx >= len(robot.replay_frames):
                    ui_state.replay_idx = len(robot.replay_frames) - 1
                    ui_state.replay_playing = False
                    break
            globals()["_replay_acc"] = rp_acc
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
                with ui_state.live_server.state.lock:
                    ext_pose = ui_state.live_server.state.pose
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
            # 1. Shadow & Fisheye passes (skip when robot, lights, lens & maze are unchanged)
            lights_sig = tuple(
                (
                    ol.enabled, round(ol.offset_x, 3), round(ol.offset_z, 3),
                    round(ol.height, 3), round(ol.intensity, 2), round(ol.size, 3), round(ol.kelvin, 0),
                )
                for ol in lighting.overhead_lights
            )
            scene_sig = (
                round(robot.x, 4), round(robot.y, 4), round(robot.z, 4),
                round(robot.yaw_rad, 4), round(robot.pitch_rad, 4),
                len(renderer.static_items),
                ui_state.wall_preset_idx, ui_state.alu_preset_idx, ui_state.floor_preset_idx,
                round(lighting.shadow_softness, 2), round(lighting.led_left_brightness, 2),
                round(lighting.led_right_brightness, 2), round(lighting.exposure, 2),
                round(lighting.bounce_intensity, 2), round(lighting.surface_noise, 2),
                lighting.noise_seed, round(lighting.led_falloff, 2), round(lighting.led_cone_deg, 1),
                lights_sig,
                round(fisheye.fov_deg, 1), round(fisheye.k1, 4), round(fisheye.k2, 4),
                round(fisheye.k3, 4), round(fisheye.k4, 4),
                round(fisheye.cx_norm, 3), round(fisheye.cy_norm, 3),
                round(fisheye.aspect_ratio, 3), fisheye.circular_mask,
            )
            if globals().get("_last_sim_sig") != scene_sig:
                globals()["_last_sim_sig"] = scene_sig
                renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=lighting)

                # 2. Dual 160-deg Fisheye offscreen passes
                rig.render(
                    renderer=renderer,
                    left_pos=l_pos,
                    left_rot=l_rot,
                    right_pos=r_pos,
                    right_rot=r_rot,
                    robot_model=robot_model,
                    led_pos=led_pos,
                    led_dir=led_dir,
                    lighting=lighting,
                    params=fisheye,
                )

            # 3. Main 3rd-person viewport pass into resizable dockable 3D Viewport FBO
            if ui_state.follow_robot:
                orbit.target = np.array([robot.x, robot.y + 0.05, robot.z], dtype=np.float32)

            dpi_x = fb_w / max(float(win_w), 1.0)
            dpi_y = fb_h / max(float(win_h), 1.0)
            sv_w, sv_h = ui_state.sim_view_size
            vp_w = max(128, int(sv_w * dpi_x))
            vp_h = max(128, int(sv_h * dpi_y))

            sim_fbo = globals().get("_sim_fbo")
            sim_tex = globals().get("_sim_tex")
            sim_depth = globals().get("_sim_depth")
            if sim_tex is None or sim_tex.size != (vp_w, vp_h):
                for _obj in (sim_fbo, sim_tex, sim_depth):
                    if _obj is not None:
                        _obj.release()
                sim_tex = ctx.texture((vp_w, vp_h), 4)
                sim_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                sim_depth = ctx.depth_renderbuffer((vp_w, vp_h))
                sim_fbo = ctx.framebuffer(color_attachments=[sim_tex], depth_attachment=sim_depth)
                globals()["_sim_fbo"] = sim_fbo
                globals()["_sim_tex"] = sim_tex
                globals()["_sim_depth"] = sim_depth
            ui_state.sim_view_tex_glo = sim_tex.glo

            vp_sig = (
                scene_sig,
                vp_w,
                vp_h,
                round(orbit.yaw, 4),
                round(orbit.pitch, 4),
                round(orbit.distance, 4),
                round(float(orbit.target[0]), 4),
                round(float(orbit.target[1]), 4),
                round(float(orbit.target[2]), 4),
                ui_state.show_debug_rays,
                ui_state.show_3d_map,
                len(robot.visited_tiles),
                len(robot.mapped_victims),
                lighting.show_light_fixtures,
                robot.victim_signal.blink_on,
            )
            if globals().get("_last_vp_sig") != vp_sig:
                globals()["_last_vp_sig"] = vp_sig
                aspect = vp_w / max(vp_h, 1)
                cam_pos = orbit.position()
                view = mat4_look_at(cam_pos, orbit.target, np.array([0.0, 1.0, 0.0], dtype=np.float32))
                proj = mat4_perspective(48.0, aspect, 0.03, 25.0)
                vp_main = proj @ view
                renderer.render_scene(
                    fbo=sim_fbo,
                    viewport=(0, 0, vp_w, vp_h),
                    vp_matrix=vp_main,
                    cam_pos=cam_pos,
                    robot_model=robot_model,
                    led_pos=led_pos,
                    led_dir=led_dir,
                    lighting=lighting,
                    include_robot=True,
                )

                # 3b. Visual ToF rays, desired-direction arrow & 3D SLAM map overlay
                if ui_state.show_debug_rays or ui_state.show_3d_map:
                    sim_fbo.use()
                    ctx.viewport = (0, 0, vp_w, vp_h)
                    segs: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
                    if ui_state.show_3d_map:
                        segs.extend(robot.debug_map_lines())
                    if ui_state.show_debug_rays:
                        tof_segs, (arr_orig, arr_tip) = robot.debug_rays()
                        for p0, p1, dist in tof_segs:
                            col = (1.0, 0.25, 0.15) if dist < 0.16 else (0.15, 0.90, 1.0)
                            segs.append((p0, p1, col))
                            segs.append((p1 - np.array([0.0, 0.015, 0.0], dtype=np.float32), p1 + np.array([0.0, 0.015, 0.0], dtype=np.float32), col))

                        arrow_col = (0.25, 1.0, 0.25) if robot.nav_state != "TURN" else (1.0, 0.85, 0.15)
                        segs.append((arr_orig, arr_tip, arrow_col))
                        d_vec = arr_tip - arr_orig
                        d_len = float(np.linalg.norm(d_vec))
                        if d_len > 1e-4:
                            d_unit = d_vec / d_len
                            side = np.array([-d_unit[2], 0.0, d_unit[0]], dtype=np.float32)
                            wing_a = arr_tip - d_unit * 0.045 + side * 0.025
                            wing_b = arr_tip - d_unit * 0.045 - side * 0.025
                            segs.append((arr_tip, wing_a, arrow_col))
                            segs.append((arr_tip, wing_b, arrow_col))
                        if robot.victim_signal.signaling and robot.victim_signal.blink_on:
                            bc = np.array([robot.x, robot.y + 0.14, robot.z], dtype=np.float32)
                            b_col = (1.0, 0.85, 0.10)
                            for a_i in range(12):
                                th0 = a_i * (math.tau / 12.0)
                                th1 = (a_i + 1) * (math.tau / 12.0)
                                p_a = bc + np.array([math.cos(th0) * 0.05, 0.0, math.sin(th0) * 0.05], dtype=np.float32)
                                p_b = bc + np.array([math.cos(th1) * 0.05, 0.0, math.sin(th1) * 0.05], dtype=np.float32)
                                segs.append((p_a, p_b, b_col))
                            segs.append((bc - np.array([0.0, 0.03, 0.0], dtype=np.float32), bc + np.array([0.0, 0.03, 0.0], dtype=np.float32), b_col))
                    if segs:
                        debug_lines.render(vp_main, segs)
        else:
            if ui_state.active_workspace == 3 and ui_state.vision.source_mode in (1, 2, 3):
                ol0 = lighting.overhead_lights[0] if lighting.overhead_lights else None
                vis_sig = (
                    round(robot.x, 4), round(robot.z, 4), round(robot.yaw_rad, 4),
                    len(renderer.static_items), round(lighting.exposure, 2),
                    round(lighting.led_left_brightness, 2), round(lighting.led_right_brightness, 2),
                    round(fisheye.fov_deg, 1), round(fisheye.k1, 4), round(fisheye.k2, 4),
                    round(ol0.intensity, 2) if ol0 else 0.0,
                )
                if globals().get("_last_sim_sig") != vis_sig:
                    globals()["_last_sim_sig"] = vis_sig
                    renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=lighting)
                    rig.render(
                        renderer=renderer,
                        left_pos=l_pos,
                        left_rot=l_rot,
                        right_pos=r_pos,
                        right_rot=r_rot,
                        robot_model=robot_model,
                        led_pos=led_pos,
                        led_dir=led_dir,
                        lighting=lighting,
                        params=fisheye,
                    )
            if ui_state.active_workspace == 3:
                vs = ui_state.vision
                vs.graph.active_calib = fisheye
                sm = vs.source_mode
                if sm == 6:
                    with ui_state.live_server.state.lock:
                        el = ui_state.live_server.state.left_cam_bgr
                        er = ui_state.live_server.state.right_cam_bgr
                        l_bgr = el.copy() if el is not None else np.zeros((240, 320, 3), dtype=np.uint8)
                        r_bgr = er.copy() if er is not None else np.zeros((240, 320, 3), dtype=np.uint8)
                    if vs.dual_show_raw:
                        disp_l, disp_r = l_bgr, r_bgr
                        vs.left_label, vs.right_label = "Ext Left (Raw)", "Ext Right (Raw)"
                    else:
                        disp_l = vs.graph.evaluate(l_bgr)
                        disp_r = vs.graph.evaluate(r_bgr)
                        vs.left_label, vs.right_label = "Ext Left (Processed)", "Ext Right (Processed)"
                elif sm == 4:
                    cm5_bgr, cm5_seq = ui_state.pi_calib.latest_bgr()
                    frame_key = (cm5_seq << 3) | 4
                    inspect_key = (vs.inspect_selected_node, vs.selected_node_id, vs.active_tab_idx)
                    if (
                        vs.graph.is_cache_valid(frame_key)
                        and globals().get("_vision_inspect_key") == inspect_key
                        and globals().get("_vision_tex_l") is not None
                        and globals().get("_vision_tex_r") is not None
                    ):
                        disp_l = disp_r = None
                    else:
                        globals()["_vision_inspect_key"] = inspect_key
                        src_bgr = cm5_bgr if cm5_bgr is not None else np.zeros((480, 640, 3), dtype=np.uint8)
                        out_bgr, _ = vs.graph.evaluate_cached(src_bgr, frame_key)
                        disp_l = src_bgr
                        raw_r = (
                            vs.graph.node_previews[vs.selected_node_id]
                            if (vs.inspect_selected_node and vs.selected_node_id in vs.graph.node_previews)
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
                    if (
                        vs.graph.is_cache_valid(frame_key)
                        and globals().get("_vision_inspect_key") == inspect_key
                        and globals().get("_vision_tex_l") is not None
                        and globals().get("_vision_tex_r") is not None
                    ):
                        disp_l = disp_r = None
                    else:
                        globals()["_vision_inspect_key"] = inspect_key
                        out_bgr, _ = vs.graph.evaluate_cached(src_bgr, frame_key)
                        disp_l = src_bgr
                        disp_r = (
                            vs.graph.node_previews[vs.selected_node_id]
                            if (vs.inspect_selected_node and vs.selected_node_id in vs.graph.node_previews)
                            else out_bgr
                        )
                        vs.left_label = "Ext Right (Raw)"
                        vs.right_label = "Pipeline Output"
                elif sm == 1:
                    l_bgr = read_gl_texture_bgr(rig.left.out_tex)
                    r_bgr = read_gl_texture_bgr(rig.right.out_tex)
                    if vs.dual_show_raw:
                        disp_l, disp_r = l_bgr, r_bgr
                        vs.left_label, vs.right_label = "Left Cam (Raw)", "Right Cam (Raw)"
                    else:
                        disp_l = vs.graph.evaluate(l_bgr)
                        disp_r = vs.graph.evaluate(r_bgr)
                        vs.left_label, vs.right_label = "Left Cam (Processed)", "Right Cam (Processed)"
                else:
                    src_tex = (
                        rig.victim_cam.out_tex
                        if sm == 0
                        else (rig.left.out_tex if sm == 2 else rig.right.out_tex)
                    )
                    victim_gen = globals().get("_victim_frame_gen", 0)
                    live_gen = globals().get("_live_frame_gen", 0) + 1
                    globals()["_live_frame_gen"] = live_gen
                    frame_key = (victim_gen << 2) | sm if sm == 0 else (live_gen << 2) | sm
                    inspect_key = (vs.inspect_selected_node, vs.selected_node_id)
                    if (
                        sm == 0
                        and vs.graph.is_cache_valid(frame_key)
                        and globals().get("_vision_inspect_key") == inspect_key
                        and globals().get("_vision_tex_l") is not None
                        and globals().get("_vision_tex_r") is not None
                    ):
                        # Static Victim View unchanged -> skip GL readback, OpenCV & texture upload (0.0 ms idle)
                        pass
                    else:
                        globals()["_vision_inspect_key"] = inspect_key
                        src_bgr = read_gl_texture_bgr(src_tex)
                        nv = ui_state.noise_var
                        if sm == 0 and nv.enabled:
                            grain = globals().get("_last_victim_grain", 0.0)
                            jq = globals().get("_last_victim_jpeg", 100)
                            mb = globals().get("_last_victim_mb", 0)
                            vig = globals().get("_last_victim_vig", 0.0)
                            ca = globals().get("_last_victim_ca", 0.0)
                            src_bgr = apply_sensor_noise(
                                src_bgr,
                                grain_sigma=grain,
                                jpeg_quality=jq,
                                motion_blur_k=mb,
                                vignette_strength=vig,
                                chromatic_shift_px=ca,
                            )
                        out_bgr, _ = vs.graph.evaluate_cached(src_bgr, frame_key)
                        disp_l = src_bgr
                        vs.left_label = (
                            "Raw Victim View"
                            if sm == 0
                            else ("Raw Left Cam" if sm == 2 else "Raw Right Cam")
                        )
                        if (
                            vs.inspect_selected_node
                            and vs.selected_node_id is not None
                            and vs.selected_node_id in vs.graph.node_previews
                        ):
                            disp_r = vs.graph.node_previews[vs.selected_node_id]
                            sel_title = vs.graph.nodes[vs.selected_node_id].title
                            vs.right_label = f"Inspected: {sel_title}"
                        else:
                            disp_r = out_bgr
                            vs.right_label = "Pipeline Output"
                        _vtex_l = upload_bgr_to_gl_texture(ctx, globals().get("_vision_tex_l"), disp_l)
                        _vtex_r = upload_bgr_to_gl_texture(ctx, globals().get("_vision_tex_r"), disp_r)
                        globals()["_vision_tex_l"] = _vtex_l
                        globals()["_vision_tex_r"] = _vtex_r
                        vs.left_tex_glo = _vtex_l.glo
                        vs.right_tex_glo = _vtex_r.glo
                        vs.right_aspect = disp_r.shape[1] / max(float(disp_r.shape[0]), 1.0)

                        roi_texs = globals().setdefault("_vision_roi_texs", [])
                        vs.roi_crop_glos.clear()
                        for idx, rinfo in enumerate(vs.graph.last_rois[:4]):
                            crop = rinfo.get("crop")
                            if crop is None or crop.size == 0:
                                continue
                            cur_t = roi_texs[idx] if idx < len(roi_texs) else None
                            new_t = upload_bgr_to_gl_texture(ctx, cur_t, crop)
                            if idx < len(roi_texs):
                                roi_texs[idx] = new_t
                            else:
                                roi_texs.append(new_t)
                            vs.roi_crop_glos.append(new_t.glo)
                    disp_l = disp_r = None
                if disp_l is not None and disp_r is not None:
                    _vtex_l = upload_bgr_to_gl_texture(ctx, globals().get("_vision_tex_l"), disp_l)
                    _vtex_r = upload_bgr_to_gl_texture(ctx, globals().get("_vision_tex_r"), disp_r)
                    globals()["_vision_tex_l"] = _vtex_l
                    globals()["_vision_tex_r"] = _vtex_r
                    vs.left_tex_glo = _vtex_l.glo
                    vs.right_tex_glo = _vtex_r.glo
                    vs.right_aspect = disp_r.shape[1] / max(float(disp_r.shape[0]), 1.0)

            if ui_state.active_workspace == 4:
                sync_dataset_textures(ctx, ui_state.dataset_explorer)

            if ui_state.active_workspace == 5:
                pi_rgb = ui_state.pi_calib.pop_latest_rgb()
                if pi_rgb is not None:
                    ph, pw = pi_rgb.shape[:2]
                    if pi_stream_tex is None or pi_stream_tex.size != (pw, ph):
                        if pi_stream_tex is not None:
                            pi_stream_tex.release()
                        pi_stream_tex = ctx.texture((pw, ph), 3)
                        pi_stream_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    pi_stream_tex.write(pi_rgb.tobytes())
                    ui_state.pi_calib.stream_glo = pi_stream_tex.glo
                cm5_rgb = ui_state.cm5_vision.pop_latest_rgb()
                if cm5_rgb is not None:
                    ch, cw = cm5_rgb.shape[:2]
                    if cm5_vis_tex is None or cm5_vis_tex.size != (cw, ch):
                        if cm5_vis_tex is not None:
                            cm5_vis_tex.release()
                        cm5_vis_tex = ctx.texture((cw, ch), 3)
                        cm5_vis_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    cm5_vis_tex.write(cm5_rgb.tobytes())
                    ui_state.cm5_vision.stream_glo = cm5_vis_tex.glo
            ctx.screen.use()
            ctx.viewport = (0, 0, fb_w, fb_h)
            ctx.clear(0.08, 0.09, 0.11, 1.0)

        # RCJ Victim Detection + Stand & Blink state update + 3D Sim Detection Previews
        det_sig = (globals().get("_last_sim_sig"), ui_state.vision.graph.graph_version, ui_state.active_workspace)
        det_due = (now - globals().get("_last_det_t", 0.0)) >= 0.065 or globals().get("_last_det_ver") != ui_state.vision.graph.graph_version
        run_vis_on_cams = (
            ui_state.active_workspace == 0
            and globals().get("_last_det_sig") != det_sig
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
            from .vision_pipeline import read_gl_texture_bgr, upload_bgr_to_gl_texture

            s_tile = maze.settings.tile_size_m
            cur_tile = (
                max(0, min(maze.cols - 1, int(robot.x // s_tile))),
                max(0, min(maze.rows - 1, int(robot.z // s_tile))),
                int(round(robot.y / max(maze.settings.wall_height_m, 0.05))),
            )
            best_det: tuple[str, float] | None = None
            best_cam = "right"
            if run_vis_on_cams:
                globals()["_last_det_sig"] = det_sig
                globals()["_last_det_t"] = now
                globals()["_last_det_ver"] = ui_state.vision.graph.graph_version
                vg = ui_state.vision.graph
                vg.active_calib = fisheye

                out_l = vg.evaluate(read_gl_texture_bgr(rig.left.out_tex))
                if vg.last_detection is not None:
                    best_det = vg.last_detection
                    best_cam = "left"
                if ui_state.active_workspace == 0 and out_l is not None:
                    globals()["_sim_det_l_tex"] = upload_bgr_to_gl_texture(ctx, globals().get("_sim_det_l_tex"), out_l)
                    ui_state.sim_det_left_glo = globals()["_sim_det_l_tex"].glo

                out_r = vg.evaluate(read_gl_texture_bgr(rig.right.out_tex))
                if vg.last_detection is not None and (best_det is None or vg.last_detection[1] > best_det[1]):
                    best_det = vg.last_detection
                    best_cam = "right"
                if ui_state.active_workspace == 0 and out_r is not None:
                    globals()["_sim_det_r_tex"] = upload_bgr_to_gl_texture(ctx, globals().get("_sim_det_r_tex"), out_r)
                    ui_state.sim_det_right_glo = globals()["_sim_det_r_tex"].glo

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

        # 4. ImGui HUD
        imgui.new_frame()
        actions = draw_hud(
            win_w, win_h, fps_smooth, maze, robot, lighting, fisheye, rig, ui_state
        )
        if actions.wall_changed and wall_item is not None:
            wall_item.material = wall_mats[ui_state.wall_preset_idx]
        if actions.alu_changed and posts_item is not None:
            posts_item.material = alu_mats[ui_state.alu_preset_idx]
        if actions.floor_changed and white_floor_item is not None:
            white_floor_item.material = floor_white_mats[ui_state.floor_preset_idx]
        if actions.maze_to_load is not None:
            cand = Path(actions.maze_to_load)
            if not cand.is_absolute():
                cand = root_dir / cand
            try:
                build_maze_scene(cand)
            except Exception as exc:
                ui_state.maze_status = f"Import error: {exc}"
        if actions.generate_requested:
            gen_dict = generate_rcjmaze_2027(ui_state.gen_cfg)
            from .maze_schema import _load_rcjmaze_2027
            rebuild_scene_from_maze_data(_load_rcjmaze_2027(gen_dict), reset_robot=True)
        if actions.rebuild_3d_from_maze:
            rebuild_scene_from_maze_data(maze, reset_robot=False)
        if actions.run_maze_eval:
            from .maze_evaluator import start_eval_session

            selected_combos = [
                c for c, en in zip(ui_state.eval_combos, ui_state.eval_combo_enabled) if en
            ]
            for sc in selected_combos:
                sc.target_speed = float(ui_state.eval_speed)
            if selected_combos:
                ui_state.eval_results = []
                ui_state.eval_selected_idx = 0
                ui_state.eval_session = start_eval_session(
                    maze=maze,
                    combos=selected_combos,
                    renderer=renderer,
                    rig=rig,
                    wall_aabbs=robot.wall_aabbs,
                    lighting=lighting,
                    fisheye=fisheye,
                    max_sim_s=float(ui_state.eval_max_sim_s),
                    cam_hz=float(ui_state.eval_cam_hz),
                )
        if actions.cancel_maze_eval and ui_state.eval_session is not None:
            ui_state.eval_session.cancelled = True
            ui_state.eval_session.done = True
        if ui_state.eval_session is not None and not ui_state.eval_session.done:
            from .maze_evaluator import step_eval_session

            step_eval_session(ui_state.eval_session, budget_ms=14.0)
            ui_state.eval_results = list(ui_state.eval_session.results)
        if actions.jump_to_pose is not None:
            jx, jy, jz, jyaw = actions.jump_to_pose
            robot.auto_explore = False
            ui_state.replay_playing = False
            robot.x, robot.y, robot.z, robot.yaw_rad = float(jx), float(jy), float(jz), float(jyaw)
            orbit.target = np.array([robot.x, robot.y + 0.05, robot.z], dtype=np.float32)
            ui_state.active_workspace = 0
        if actions.load_eval_replay and ui_state.eval_results:
            sel_r = ui_state.eval_results[max(0, min(ui_state.eval_selected_idx, len(ui_state.eval_results) - 1))]
            if sel_r.replay_frames:
                robot.auto_explore = False
                robot.replay_frames = list(sel_r.replay_frames)
                ui_state.replay_idx = 0
                ui_state.replay_playing = True
                robot.apply_replay_frame(0)
                ui_state.active_workspace = 0
        if ui_state.active_workspace == 6 and ui_state.eval_results:
            sel_r = ui_state.eval_results[max(0, min(ui_state.eval_selected_idx, len(ui_state.eval_results) - 1))]
            if sel_r.victim_matches:
                v_i = max(0, min(ui_state.eval_selected_victim_idx, len(sel_r.victim_matches) - 1))
                snap_sig = (ui_state.eval_selected_idx, v_i, sel_r.combo_name)
                if globals().get("_last_eval_snap_sig") != snap_sig:
                    globals()["_last_eval_snap_sig"] = snap_sig
                    from .vision_pipeline import upload_bgr_to_gl_texture

                    vm = sel_r.victim_matches[v_i]
                    sb = vm.get("snapshot_bgr")
                    ab = vm.get("ann_bgr")
                    if sb is not None:
                        globals()["_eval_snap_tex"] = upload_bgr_to_gl_texture(ctx, globals().get("_eval_snap_tex"), sb)
                        ui_state.eval_snap_glo = globals()["_eval_snap_tex"].glo
                    else:
                        ui_state.eval_snap_glo = 0
                    if ab is not None:
                        globals()["_eval_ann_tex"] = upload_bgr_to_gl_texture(ctx, globals().get("_eval_ann_tex"), ab)
                        ui_state.eval_ann_glo = globals()["_eval_ann_tex"].glo
                    else:
                        ui_state.eval_ann_glo = 0
        if actions.center_camera:
            orbit.target = np.array(
                [
                    maze.cols * maze.settings.tile_size_m * 0.5,
                    0.05,
                    maze.rows * maze.settings.tile_size_m * 0.5,
                ],
                dtype=np.float32,
            )
            orbit.distance = max(1.4, max(maze.cols, maze.rows) * maze.settings.tile_size_m * 0.95)
        if actions.export_path is not None:
            out_p = Path(actions.export_path)
            if not out_p.is_absolute():
                out_p = root_dir / out_p
            try:
                saved = save_rcjmaze_json(maze_data_to_rcjmaze_2027(maze), out_p)
                refresh_available_mazes()
                ui_state.maze_status = f"Saved: {saved.name}"
            except Exception as exc:
                ui_state.maze_status = f"Export error: {exc}"
        if actions.capture_victim_view:
            save_last_victim_preset(root_dir, ui_state)
            pool = filter_victims_by_category(maze.victims, ui_state.victim_category_idx)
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
                        maze.settings.tile_size_m, maze.settings.wall_height_m, random.Random(),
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
                        ctx, cfg_idx, v, maze.settings, rig, fisheye,
                        robot_model, ui_state.pose_range, ui_state.light_var, ui_state.noise_var, lighting,
                    )
                    loc_str = f"Studio: {cfg_name}"
                else:
                    sp = None
                    tile = maze.tiles.get((v.col, v.row, v.elevation_level))
                    base_y = tile.elevation_m if tile else 0.0
                    for _ in range(12):
                        cand_sp = sample_victim_render_pose(
                            maze, v, robot.wall_aabbs, ui_state.pose_range,
                            ui_state.light_var, ui_state.noise_var, lighting,
                        )
                        gt = project_victim_bbox_fisheye(
                            cand_sp.v_pos, cand_sp.r_wall, max(0.015, v.diameter_m * 0.5),
                            cand_sp.c_pos, cand_sp.c_rot, fisheye, rig.out_width, rig.out_height,
                        )
                        if gt is not None and (gt[2] - gt[0]) >= 10 and (gt[3] - gt[1]) >= 10:
                            if _is_segment_clear_of_walls(cand_sp.c_pos, cand_sp.v_pos, robot.wall_aabbs, base_y, maze.settings.wall_height_m):
                                sp = cand_sp
                                break
                    if sp is None:
                        sp = sample_victim_render_pose(
                            maze, v, robot.wall_aabbs, ui_state.pose_range,
                            ui_state.light_var, ui_state.noise_var, lighting,
                        )
                    if ui_state.dataset_synth_all:
                        randomize_victim_in_place(v, vary_subtype=(ui_state.victim_view_idx == 0), smiley_var=ui_state.smiley_var)
                        if v.id in victim_items:
                            refresh_victim_gpu_material(renderer, victim_items[v.id], v)  # type: ignore[arg-type]
                            globals()["_last_sim_sig"] = None
                    renderer.render_shadow_map(robot_model, led_pos=sp.led_pos, led_dir=sp.led_dir, lighting=sp.lighting)
                    rig.render_victim_pose(renderer, sp.c_pos, sp.c_rot, robot_model, sp.led_pos, sp.led_dir, sp.lighting, fisheye)
                    loc_str = f"Floor {v.elevation_level} | Cell ({v.col},{v.row}) {v.wall_side}"

                globals()["_last_victim_grain"] = sp.grain_sigma
                globals()["_last_victim_jpeg"] = sp.jpeg_quality
                globals()["_last_victim_mb"] = sp.motion_blur_k
                globals()["_last_victim_vig"] = sp.vignette_strength
                globals()["_last_victim_ca"] = sp.chromatic_shift_px
                globals()["_victim_frame_gen"] = globals().get("_victim_frame_gen", 0) + 1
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
            globals()["_export_gen"] = iter_generate_fast_2d_dataset(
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
            pool = filter_victims_by_category(maze.victims, ui_state.victim_category_idx)
            if not ui_state.dataset_include_wall_fakes and ui_state.victim_category_idx == 0:
                pool = [pv for pv in pool if not pv.subtype.startswith("fake")]
            if pool or ui_state.dataset_studio_1wall:
                roi_graph = resolve_dataset_roi_graph(ui_state, root_dir)
                roi_graph.active_calib = fisheye
                globals()["_export_gen"] = iter_export_32x32_dataset(
                    maze=maze,
                    victims=pool,
                    renderer=renderer,
                    rig=rig,
                    fisheye=fisheye,
                    robot_model=robot_model,
                    wall_aabbs=robot.wall_aabbs,
                    base_lighting=lighting,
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
                    victim_items=victim_items,  # type: ignore[arg-type]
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

        if actions.cancel_export and globals().get("_export_gen") is not None:
            globals()["_export_gen"].close()
            globals()["_export_gen"] = None
            ui_state.dataset_exporting = False
            ui_state.dataset_status = "Export cancelled."

        exp_gen = globals().get("_export_gen")
        if exp_gen is not None:
            t_slice = time.perf_counter()
            try:
                while time.perf_counter() - t_slice < 0.025:
                    done, tot, gt_v, fp_v, miss_v, res = next(exp_gen)
                    ui_state.dataset_progress = done / max(float(tot), 1.0)
                    ui_state.dataset_progress_text = f"{done}/{tot} (GT:{gt_v} FP:{fp_v} Miss:{miss_v})"
                    if res is not None:
                        globals()["_export_gen"] = None
                        ui_state.dataset_exporting = False
                        if "added" in res:
                            ui_state.dataset_status = (
                                f"Generated {res['added']} Fast-2D {res['size']}x{res['size']} "
                                f"(Total: {res['total']} | Classes: {', '.join(res['classes'])})"
                            )
                        else:
                            ui_state.dataset_status = (
                                f"Exported {res['count']} samples (GT:{res['gt_valid']} FP:{res['fp_saved']} Miss:{res['missed']})"
                            )
                        ui_state.dataset_explorer.dataset_dir = ui_state.dataset_out_dir.strip()
                        ui_state.dataset_explorer.train_state.dataset_dir = ui_state.dataset_out_dir.strip()
                        load_dataset(ui_state.dataset_explorer, root_dir)
                        break
            except StopIteration:
                globals()["_export_gen"] = None
                ui_state.dataset_exporting = False
        ctx.screen.use()
        imgui.render()
        impl.render(imgui.get_draw_data())

        glfw.swap_buffers(window)

    stop_pi_stream_polling(ui_state.pi_calib)
    stop_cm5_vision_polling(ui_state.cm5_vision)
    ui_state.live_server.stop()
    if globals().get("_export_gen") is not None:
        try:
            globals()["_export_gen"].close()
        except Exception:
            pass
        globals()["_export_gen"] = None
    renderer.release()
    rig.release()
    for _gk in ("_sim_fbo", "_sim_tex", "_sim_depth", "_vision_tex_l", "_vision_tex_r", "_sim_det_l_tex", "_sim_det_r_tex"):
        _obj = globals().pop(_gk, None)
        if _obj is not None:
            try:
                _obj.release()
            except Exception:
                pass
    for _tx in (pi_stream_tex, cm5_vis_tex):
        if _tx is not None:
            try:
                _tx.release()
            except Exception:
                pass
    impl.shutdown()
    glfw.terminate()


def main() -> None:
    parser = argparse.ArgumentParser(description="RCJ Rescue Maze 2027 3D Fisheye Simulator")
    parser.add_argument("--maze", type=Path, default=_default_maze_path(), help="Path to maze JSON")
    parser.add_argument("--calib", type=Path, default=None, help="Optional OpenCV fisheye JSON")
    args = parser.parse_args()
    run_app(args.maze, args.calib)


if __name__ == "__main__":
    main()
