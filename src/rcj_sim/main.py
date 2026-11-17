"""Entrypoint for the RCJ Rescue Maze 2027 3D Simulator & Dual Fisheye Viewer."""

from __future__ import annotations
import argparse
import math
from pathlib import Path
import time

import glfw
from imgui_bundle import imgui
from imgui_bundle.python_backends.glfw_backend import GlfwRenderer
import moderngl
import numpy as np

from .fisheye_rig import DualFisheyeRig, FisheyeParams
from .math3d import mat4_look_at, mat4_perspective
from .maze_schema import load_maze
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
from .ui_overlay import UIState, draw_hud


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
        pressed = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        cx, cy = glfw.get_cursor_pos(window)
        if pressed:
            if self._dragging:
                dx = cx - self._last_x
                dy = cy - self._last_y
                self.yaw -= dx * 0.006
                self.pitch = max(0.15, min(1.48, self.pitch + dy * 0.006))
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

    # Upload compact CM5 robot meshes
    robot_meshes = build_robot_meshes()
    chassis_mat = renderer.upload_solid_material((45, 118, 210), roughness_val=0.38, metallic=0.2)
    dark_mat = renderer.upload_solid_material((28, 30, 34), roughness_val=0.72, metallic=0.05)
    accent_mat = renderer.upload_solid_material((245, 248, 255), roughness_val=0.20, metallic=0.0)
    for part, mat in (("chassis", chassis_mat), ("dark", dark_mat), ("accent", accent_mat)):
        item = renderer.create_draw_item(robot_meshes[part], mat)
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

    def build_maze_scene(target_path: Path) -> None:
        nonlocal maze, white_floor_item, wall_item, posts_item, robot
        new_maze = load_maze(target_path)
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
        robot = RobotController(maze=new_maze, wall_aabbs=w_aabbs)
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

    build_maze_scene(maze_path)

    def on_scroll(win: glfw._GLFWwindow, xoff: float, yoff: float) -> None:
        impl.scroll_callback(win, xoff, yoff)
        if not imgui.get_io().want_capture_mouse:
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
        orbit.handle_mouse(window, io.want_capture_mouse)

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

        # 3. Main 3rd-person viewport pass
        fb_w, fb_h = glfw.get_framebuffer_size(window)
        win_w, win_h = glfw.get_window_size(window)
        aspect = fb_w / max(fb_h, 1)
        cam_pos = orbit.position()
        view = mat4_look_at(cam_pos, orbit.target, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        proj = mat4_perspective(48.0, aspect, 0.03, 25.0)
        vp_main = proj @ view
        renderer.render_scene(
            fbo=ctx.screen,
            viewport=(0, 0, fb_w, fb_h),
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
            tof_segs, (arr_orig, arr_tip) = robot.debug_rays()
            segs: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
            for p0, p1, dist in tof_segs:
                col = (1.0, 0.25, 0.15) if dist < 0.16 else (0.15, 0.90, 1.0)
                segs.append((p0, p1, col))
                # Small hit cross
                segs.append((p1 - np.array([0.0, 0.015, 0.0], dtype=np.float32), p1 + np.array([0.0, 0.015, 0.0], dtype=np.float32), col))

            # Desired navigation direction arrow (lime-green)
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

        # 4. ImGui HUD
        imgui.new_frame()
        wall_changed, alu_changed, floor_changed, maze_to_load = draw_hud(
            win_w, win_h, fps_smooth, robot, lighting, fisheye, rig, ui_state
        )
        if wall_changed and wall_item is not None:
            wall_item.material = wall_mats[ui_state.wall_preset_idx]
        if alu_changed and posts_item is not None:
            posts_item.material = alu_mats[ui_state.alu_preset_idx]
        if floor_changed and white_floor_item is not None:
            white_floor_item.material = floor_white_mats[ui_state.floor_preset_idx]
        if maze_to_load is not None:
            cand = Path(maze_to_load)
            if not cand.is_absolute():
                cand = root_dir / cand
            try:
                build_maze_scene(cand)
            except Exception as exc:
                ui_state.maze_status = f"Import error: {exc}"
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
