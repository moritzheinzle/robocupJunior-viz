"""Entrypoint for the RCJ Rescue Maze 2027 3D Simulator & Dual Fisheye Viewer."""

from __future__ import annotations
import argparse
import copy
import math
from pathlib import Path
import random
import time

import glfw
from imgui_bundle import imgui
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer
import moderngl
import numpy as np

from .fisheye_rig import DualFisheyeRig, FisheyeParams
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
from .pbr_renderer import DebugLinesRenderer, LightingSettings, PBRRenderer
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
from .ui_overlay import UIState, apply_ui_theme, draw_hud, filter_victims_by_category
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
    orbit = OrbitCamera(
        target=np.array([maze_extent * 0.5, 0.05, maze_extent * 0.5], dtype=np.float32),
        distance=max(1.4, maze_extent * 0.95),
    )

    white_floor_item = None
    wall_item = None
    posts_item = None
    robot: RobotController

    def refresh_available_mazes() -> None:
        ui_state.available_mazes = sorted(
            str(p.relative_to(root_dir))
            for p in assets_dir.iterdir()
            if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".rcjmaze"))
        )

    def rebuild_scene_from_maze_data(new_maze: MazeData, reset_robot: bool = True) -> None:
        nonlocal maze, white_floor_item, wall_item, posts_item, robot
        renderer.static_items.clear()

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

        maze = new_maze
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
        glfw.poll_events()
        impl.process_inputs()

        now = time.perf_counter()
        dt = max(1e-4, now - prev_time)
        prev_time = now
        fps_smooth = fps_smooth * 0.9 + (1.0 / dt) * 0.1

        io = imgui.get_io()
        orbit.handle_mouse(window, io.want_capture_mouse and not ui_state.sim_view_hovered)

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

        robot.update(dt, fwd_in, turn_in)
        robot_model = robot.model_matrix()
        l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = robot.side_cameras_and_leds()

        fb_w, fb_h = glfw.get_framebuffer_size(window)
        win_w, win_h = glfw.get_window_size(window)

        if ui_state.active_workspace == 0:
            # 1. Shadow passes (overhead diffuser + robot side LEDs)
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
            if sim_tex is None or sim_tex.size != (vp_w, vp_h):
                if sim_fbo is not None:
                    sim_fbo.release()
                if sim_tex is not None:
                    sim_tex.release()
                sim_tex = ctx.texture((vp_w, vp_h), 4)
                sim_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                sim_depth = ctx.depth_renderbuffer((vp_w, vp_h))
                sim_fbo = ctx.framebuffer(color_attachments=[sim_tex], depth_attachment=sim_depth)
                globals()["_sim_fbo"] = sim_fbo
                globals()["_sim_tex"] = sim_tex
            ui_state.sim_view_tex_glo = sim_tex.glo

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

            # 3b. Visual ToF rays & desired-direction arrow
            if ui_state.show_debug_rays:
                sim_fbo.use()
                ctx.viewport = (0, 0, vp_w, vp_h)
                tof_segs, (arr_orig, arr_tip) = robot.debug_rays()
                segs: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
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
                debug_lines.render(vp_main, segs)
        else:
            if ui_state.active_workspace == 3 and ui_state.vision.source_mode in (1, 2, 3):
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
                sm = vs.source_mode
                if sm == 1:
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
                            src_bgr = apply_sensor_noise(src_bgr, grain_sigma=grain, jpeg_quality=jq)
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

            ctx.screen.use()
            ctx.viewport = (0, 0, fb_w, fb_h)
            ctx.clear(0.08, 0.09, 0.11, 1.0)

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
            pool = filter_victims_by_category(maze.victims, ui_state.victim_category_idx)
            if not pool:
                ui_state.victim_view_info = "No victims in selected category."
            else:
                v = (
                    random.choice(pool)
                    if ui_state.victim_view_idx == 0
                    else pool[min(ui_state.victim_view_idx - 1, len(pool) - 1)]
                )
                tile = maze.tiles.get((v.col, v.row, v.elevation_level))
                if tile is None:
                    tile = next((t for t in maze.tiles.values() if t.col == v.col and t.row == v.row), None)
                base_y = tile.elevation_m if tile else 0.0
                s_m = maze.settings.tile_size_m
                half_t = maze.settings.wall_thickness_m * 0.5
                cx_t, cz_t = (v.col + 0.5) * s_m, (v.row + 0.5) * s_m
                mount_y = base_y + (v.mount_y_m if v.mount_y_m is not None else 0.070) + v.offset_xy[1]
                along = v.offset_xy[0]
                if v.wall_side == "north":
                    v_pos = np.array([cx_t + along, mount_y, v.row * s_m + half_t], dtype=np.float32)
                    n_in = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                    r_wall = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                elif v.wall_side == "south":
                    v_pos = np.array([cx_t - along, mount_y, (v.row + 1) * s_m - half_t], dtype=np.float32)
                    n_in = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                    r_wall = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
                elif v.wall_side == "west":
                    v_pos = np.array([v.col * s_m + half_t, mount_y, cz_t - along], dtype=np.float32)
                    n_in = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                    r_wall = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                else:
                    v_pos = np.array([(v.col + 1) * s_m - half_t, mount_y, cz_t + along], dtype=np.float32)
                    n_in = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
                    r_wall = np.array([0.0, 0.0, 1.0], dtype=np.float32)

                def _is_robot_clear(rx: float, rz: float, rad: float = 0.085) -> bool:
                    for w in robot.wall_aabbs:
                        if abs(w.elevation_y - base_y) > maze.settings.wall_height_m:
                            continue
                        cx = max(w.min_x, min(rx, w.max_x))
                        cz = max(w.min_z, min(rz, w.max_z))
                        if (rx - cx) ** 2 + (rz - cz) ** 2 < rad * rad:
                            return False
                    return True

                pr = ui_state.pose_range
                d_lo = max(0.015, pr.dist_min_cm * 0.01)
                d_hi = max(d_lo, pr.dist_max_cm * 0.01)
                yaw_j = math.radians(random.uniform(-pr.yaw_max_deg, pr.yaw_max_deg))
                pitch_j = math.radians(random.uniform(-4.0, 4.0))
                roll_j = math.radians(random.uniform(-3.0, 3.0))
                cy_j, sy_j = math.cos(yaw_j), math.sin(yaw_j)
                base_fwd = -n_in
                side_dir = np.array(
                    [base_fwd[0] * cy_j + base_fwd[2] * sy_j, 0.0, -base_fwd[0] * sy_j + base_fwd[2] * cy_j],
                    dtype=np.float32,
                )
                side_dir /= max(float(np.linalg.norm(side_dir)), 1e-6)

                # Sample a physically reachable robot center whose 7.5 cm side cam is within [d_lo, d_hi]
                r_x, r_z = cx_t, cz_t
                for _ in range(80):
                    tgt_d = random.uniform(d_lo, d_hi)
                    tgt_lat = random.uniform(-s_m * 0.22, s_m * 0.22)
                    cand_cam = v_pos + n_in * tgt_d + r_wall * tgt_lat
                    cand_rx = float(cand_cam[0]) - float(side_dir[0]) * 0.075
                    cand_rz = float(cand_cam[2]) - float(side_dir[2]) * 0.075
                    if _is_robot_clear(cand_rx, cand_rz, 0.085):
                        r_x, r_z = cand_rx, cand_rz
                        break
                else:
                    margin = 0.095
                    for _ in range(40):
                        cand_rx = random.uniform(v.col * s_m + margin, (v.col + 1) * s_m - margin)
                        cand_rz = random.uniform(v.row * s_m + margin, (v.row + 1) * s_m - margin)
                        if _is_robot_clear(cand_rx, cand_rz, 0.085):
                            r_x, r_z = cand_rx, cand_rz
                            break
                cam_y = base_y + 0.070 + random.uniform(-0.006, 0.006)
                c_pos = np.array([r_x + side_dir[0] * 0.075, cam_y, r_z + side_dir[2] * 0.075], dtype=np.float32)
                if not _is_robot_clear(float(c_pos[0]), float(c_pos[2]), 0.020):
                    c_pos = np.array([r_x, cam_y, r_z], dtype=np.float32)

                fwd = np.array([side_dir[0], math.sin(pitch_j), side_dir[2]], dtype=np.float32)
                fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
                up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                cam_r = np.cross(fwd, up_w)
                cam_r /= max(float(np.linalg.norm(cam_r)), 1e-6)
                cam_u = np.cross(cam_r, fwd)
                cam_u /= max(float(np.linalg.norm(cam_u)), 1e-6)
                cr, sr = math.cos(roll_j), math.sin(roll_j)
                cam_r_r = cam_r * cr + cam_u * sr
                cam_u_r = -cam_r * sr + cam_u * cr
                c_rot = np.column_stack([cam_r_r, cam_u_r, fwd]).astype(np.float32)

                dist = float(np.linalg.norm(v_pos - c_pos))
                led_c = np.array([r_x + side_dir[0] * 0.065, base_y + 0.052, r_z + side_dir[2] * 0.065], dtype=np.float32)
                v_led_pos = (led_c + cam_r_r * 0.015, led_c - cam_r_r * 0.015)
                v_led_dir = (fwd, fwd)

                cap_light = copy.deepcopy(lighting)
                lv = ui_state.light_var
                if lv.enabled:
                    ov_scale = random.uniform(lv.overhead_scale_min, max(lv.overhead_scale_min, lv.overhead_scale_max))
                    kv = random.uniform(lv.kelvin_min, max(lv.kelvin_min, lv.kelvin_max))
                    for ol in cap_light.overhead_lights:
                        ol.intensity *= ov_scale
                        ol.kelvin = kv
                        if lv.diffuser_jitter:
                            ol.offset_x += random.uniform(-0.45, 0.45)
                            ol.offset_z += random.uniform(-0.45, 0.45)
                    led_val = random.uniform(lv.led_min, max(lv.led_min, lv.led_max))
                    cap_light.led_left_brightness = led_val
                    cap_light.led_right_brightness = led_val
                    cap_light.exposure = random.uniform(lv.exposure_min, max(lv.exposure_min, lv.exposure_max))

                nv = ui_state.noise_var
                if nv.enabled:
                    cap_light.surface_noise = random.uniform(nv.surface_noise_min, max(nv.surface_noise_min, nv.surface_noise_max))
                    cap_light.noise_seed = random.uniform(0.0, 1000.0)
                    globals()["_last_victim_grain"] = random.uniform(nv.cam_grain_min, max(nv.cam_grain_min, nv.cam_grain_max))
                    globals()["_last_victim_jpeg"] = random.randint(min(100, nv.jpeg_quality_min), 100)
                else:
                    globals()["_last_victim_grain"] = 0.0
                    globals()["_last_victim_jpeg"] = 100

                renderer.render_shadow_map(robot_model, led_pos=v_led_pos, led_dir=v_led_dir, lighting=cap_light)
                rig.render_victim_pose(renderer, c_pos, c_rot, robot_model, v_led_pos, v_led_dir, cap_light, fisheye)
                globals()["_victim_frame_gen"] = globals().get("_victim_frame_gen", 0) + 1
                ui_state.victim_view_info = (
                    f"Victim: {v.id} ({v.type}: {v.subtype})\n"
                    f"Floor {v.elevation_level} | Cell ({v.col},{v.row}) {v.wall_side}\n"
                    f"Dist: {dist*100:.1f} cm | H: {(cam_y-base_y)*100:.1f} cm | Yaw: {math.degrees(yaw_j):+.1f} deg\n"
                    f"LED: {cap_light.led_left_brightness:.2f} | Exp: {cap_light.exposure:.2f} | "
                    f"Temp: {cap_light.overhead_lights[0].kelvin:.0f}K"
                )
        ctx.screen.use()
        imgui.render()
        impl.render(imgui.get_draw_data())

        glfw.swap_buffers(window)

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
