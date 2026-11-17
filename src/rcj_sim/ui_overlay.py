"""ImGui HUD overlay: Responsive 4:3 Fisheye PiP feeds, 4K wall toggle, lighting, and PID."""

from __future__ import annotations
from dataclasses import dataclass, field
import math
from imgui_bundle import imgui
from .fisheye_rig import DualFisheyeRig, FisheyeParams
from .pbr_renderer import LightingSettings, MAX_OVERHEAD_LIGHTS, OverheadLight
from .robot_controller import RobotController


WALL_PRESETS = [
    "White-Painted 4K Plywood",
    "Raw 4K Plywood",
    "Matte White Melamine",
    "Textured White Plaster",
]
ALU_PRESETS = [
    "4K Aluminum 1 (Brushed)",
    "4K Aluminum 2 (Metal009)",
    "Anodized Silver (Proc)",
    "Black Anodized 2020",
]
FLOOR_PRESETS = [
    "Matte Competition White",
    "Glossy Laminate White",
    "Scuffed Arena White",
]


@dataclass
class UIState:
    wall_preset_idx: int = 0
    alu_preset_idx: int = 0
    floor_preset_idx: int = 0
    selected_light_idx: int = 0
    show_debug_rays: bool = True
    available_mazes: list[str] = field(default_factory=list)
    selected_maze_idx: int = 0
    custom_maze_path: str = ""
    maze_status: str = ""


def _draw_responsive_cam_window(
    title: str,
    tex_glo: int,
    default_pos: tuple[float, float],
    default_size: tuple[float, float],
    aspect: float = 4.0 / 3.0,
) -> None:
    imgui.set_next_window_pos(default_pos, imgui.Cond_.first_use_ever)
    imgui.set_next_window_size(default_size, imgui.Cond_.first_use_ever)
    if imgui.begin(title):
        avail = imgui.get_content_region_avail()
        aw = max(32.0, avail.x)
        ah = max(24.0, avail.y)
        if aw / ah > aspect:
            img_h = ah
            img_w = img_h * aspect
        else:
            img_w = aw
            img_h = img_w / aspect
        cur = imgui.get_cursor_pos()
        imgui.set_cursor_pos((cur.x + (aw - img_w) * 0.5, cur.y + (ah - img_h) * 0.5))
        imgui.image(
            imgui.ImTextureRef(tex_glo),
            (img_w, img_h),
            uv0=(0, 1),
            uv1=(1, 0),
        )
    imgui.end()


def draw_hud(
    win_w: int,
    win_h: int,
    fps: float,
    robot: RobotController,
    lighting: LightingSettings,
    fisheye: FisheyeParams,
    rig: DualFisheyeRig,
    ui_state: UIState,
) -> tuple[bool, bool, bool, str | None]:
    """Render ImGui HUD. Returns (wall_changed, alu_changed, floor_changed, maze_to_load)."""
    wall_changed = False
    alu_changed = False
    floor_changed = False
    maze_to_load: str | None = None

    imgui.set_next_window_pos((12, 12), imgui.Cond_.first_use_ever)
    imgui.set_next_window_size((360, 740), imgui.Cond_.first_use_ever)
    if imgui.begin("RCJ 2027 Simulator Controls"):
        imgui.text(f"FPS: {fps:.1f}")
        imgui.text_disabled("Drive: WASD / Arrows | Orbit: Drag + Scroll")
        imgui.separator()

        if imgui.collapsing_header("Maze Import (.rcjmaze / .json)", imgui.TreeNodeFlags_.default_open):
            if ui_state.available_mazes:
                _, ui_state.selected_maze_idx = imgui.combo(
                    "Preset", ui_state.selected_maze_idx, ui_state.available_mazes
                )
                imgui.same_line()
                if imgui.button("Load"):
                    maze_to_load = ui_state.available_mazes[ui_state.selected_maze_idx]
            _, ui_state.custom_maze_path = imgui.input_text(
                "File Path", ui_state.custom_maze_path
            )
            imgui.same_line()
            if imgui.button("Import") and ui_state.custom_maze_path.strip():
                maze_to_load = ui_state.custom_maze_path.strip()
            if ui_state.maze_status:
                imgui.text_wrapped(ui_state.maze_status)

        if imgui.collapsing_header("Materials (4K PBR & Presets)", imgui.TreeNodeFlags_.default_open):
            wc, w_idx = imgui.combo("Wall", ui_state.wall_preset_idx, WALL_PRESETS)
            if wc:
                ui_state.wall_preset_idx = w_idx
                wall_changed = True

            ac, a_idx = imgui.combo("2020 Alu", ui_state.alu_preset_idx, ALU_PRESETS)
            if ac:
                ui_state.alu_preset_idx = a_idx
                alu_changed = True

            fc, f_idx = imgui.combo("Floor", ui_state.floor_preset_idx, FLOOR_PRESETS)
            if fc:
                ui_state.floor_preset_idx = f_idx
                floor_changed = True

        if imgui.collapsing_header("Navigation & PID Controller", imgui.TreeNodeFlags_.default_open):
            _, robot.auto_explore = imgui.checkbox("Auto-PID Maze Nav (Space)", robot.auto_explore)
            imgui.same_line()
            if imgui.button("Reset"):
                robot.reset_to_spawn()

            _, ui_state.show_debug_rays = imgui.checkbox(
                "Show ToF & Nav Arrows", ui_state.show_debug_rays
            )
            _, robot.pid.manual_speed = imgui.slider_float(
                "Manual Speed (m/s)", robot.pid.manual_speed, 0.05, 0.40, "%.2f"
            )
            imgui.text(
                f"State: {robot.nav_state} | Yaw: {math.degrees(robot.yaw_rad):.1f} deg | "
                f"Pos: ({robot.x:.2f}, {robot.z:.2f})"
            )
            imgui.text(
                f"ToF (cm) L:{robot.tof_left*100:.1f} FL:{robot.tof_fl*100:.1f} "
                f"F:{robot.tof_front*100:.1f} FR:{robot.tof_fr*100:.1f} R:{robot.tof_right*100:.1f}"
            )

            if imgui.tree_node("PID Gains & Imperfections"):
                _, robot.pid.target_speed = imgui.slider_float(
                    "Auto Speed (m/s)", robot.pid.target_speed, 0.06, 0.36, "%.2f"
                )
                _, robot.pid.kp = imgui.slider_float("Kp", robot.pid.kp, 0.5, 10.0, "%.2f")
                _, robot.pid.ki = imgui.slider_float("Ki", robot.pid.ki, 0.0, 2.0, "%.2f")
                _, robot.pid.kd = imgui.slider_float("Kd", robot.pid.kd, 0.0, 3.0, "%.2f")
                imgui.separator()
                _, robot.pid.sensor_noise_mm = imgui.slider_float(
                    "ToF Noise (mm)", robot.pid.sensor_noise_mm, 0.0, 15.0, "%.1f"
                )
                _, robot.pid.steering_bias = imgui.slider_float(
                    "Steering Bias", robot.pid.steering_bias, -0.5, 0.5, "%.2f"
                )
                _, robot.pid.wobble_amp = imgui.slider_float(
                    "Motor Wobble", robot.pid.wobble_amp, 0.0, 0.6, "%.2f"
                )
                _, robot.pid.wall_offset_cm = imgui.slider_float(
                    "Wall Offset (cm)", robot.pid.wall_offset_cm, -5.0, 5.0, "%.1f"
                )
                imgui.tree_pop()

        if imgui.collapsing_header("Overhead Diffusers & Lights", imgui.TreeNodeFlags_.default_open):
            _, lighting.show_light_fixtures = imgui.checkbox(
                "Show Overhead Light Fixtures", lighting.show_light_fixtures
            )

            lights = lighting.overhead_lights
            if len(lights) < MAX_OVERHEAD_LIGHTS and imgui.button("+ Add Diffuser"):
                # Place new diffuser offset from center so it's immediately visible
                n = len(lights)
                ox = 0.55 if n % 2 == 1 else -0.55
                oz = 0.45 if (n // 2) % 2 == 0 else -0.45
                lights.append(OverheadLight(offset_x=ox, offset_z=oz, intensity=2.4, size=0.8))
                ui_state.selected_light_idx = len(lights) - 1
            if len(lights) > 1:
                imgui.same_line()
                if imgui.button("Remove Selected"):
                    lights.pop(ui_state.selected_light_idx)
                    ui_state.selected_light_idx = min(ui_state.selected_light_idx, len(lights) - 1)

            ui_state.selected_light_idx = min(ui_state.selected_light_idx, len(lights) - 1)
            names = [f"Diffuser {i + 1}" + (" (Shadow)" if i == 0 else "") for i in range(len(lights))]
            _, ui_state.selected_light_idx = imgui.combo(
                "Edit Light", ui_state.selected_light_idx, names
            )
            cur_l = lights[ui_state.selected_light_idx]
            _, cur_l.enabled = imgui.checkbox("Enabled", cur_l.enabled)
            _, cur_l.intensity = imgui.slider_float("Intensity", cur_l.intensity, 0.0, 6.0, "%.2f")
            _, cur_l.height = imgui.slider_float("Height (m)", cur_l.height, 0.4, 3.5, "%.2f")
            _, cur_l.offset_x = imgui.slider_float("Offset X (m)", cur_l.offset_x, -1.5, 1.5, "%.2f")
            _, cur_l.offset_z = imgui.slider_float("Offset Z (m)", cur_l.offset_z, -1.5, 1.5, "%.2f")
            _, cur_l.size = imgui.slider_float("Panel Size (m)", cur_l.size, 0.25, 2.5, "%.2f")
            _, cur_l.kelvin = imgui.slider_float("Color Temp (K)", cur_l.kelvin, 2700.0, 8500.0, "%.0f K")

            imgui.separator()
            _, lighting.shadow_softness = imgui.slider_float(
                "Shadow Softness", lighting.shadow_softness, 0.5, 4.0, "%.2f"
            )
            _, lighting.bounce_intensity = imgui.slider_float(
                "Floor Bounce", lighting.bounce_intensity, 0.0, 1.0, "%.2f"
            )
            _, lighting.led_left_brightness = imgui.slider_float(
                "Left Robot LED", lighting.led_left_brightness, 0.0, 4.0, "%.2f"
            )
            _, lighting.led_right_brightness = imgui.slider_float(
                "Right Robot LED", lighting.led_right_brightness, 0.0, 4.0, "%.2f"
            )
            _, lighting.led_falloff = imgui.slider_float(
                "LED Falloff", lighting.led_falloff, 0.2, 3.0, "%.2f"
            )
            _, lighting.led_cone_deg = imgui.slider_float(
                "LED Cone (deg)", lighting.led_cone_deg, 60.0, 170.0, "%.0f"
            )

        if imgui.collapsing_header("Fisheye Lens (Kannala-Brandt)"):
            _, fisheye.fov_deg = imgui.slider_float("FOV (deg)", fisheye.fov_deg, 100.0, 190.0, "%.1f")
            _, fisheye.k1 = imgui.slider_float("k1", fisheye.k1, -0.25, 0.25, "%.4f")
            _, fisheye.k2 = imgui.slider_float("k2", fisheye.k2, -0.10, 0.10, "%.4f")
            _, fisheye.k3 = imgui.slider_float("k3", fisheye.k3, -0.05, 0.05, "%.4f")
            _, fisheye.k4 = imgui.slider_float("k4", fisheye.k4, -0.02, 0.02, "%.4f")
            if imgui.button("Reset Lens Defaults"):
                fisheye.reset_defaults()

    imgui.end()

    # Rectangular 4:3 PiP feeds that follow window resizing
    pip_w = min(380.0, max(240.0, win_w * 0.26))
    pip_h = pip_w * (3.0 / 4.0) + 34.0
    pad = 12.0
    x_pos = max(350.0, win_w - pip_w - pad)

    sensor_aspect = rig.out_width / max(float(rig.out_height), 1.0)
    _draw_responsive_cam_window(
        "Left Fisheye Feed (4:3, 160 deg)",
        rig.left.out_tex.glo,
        (x_pos, pad),
        (pip_w, pip_h),
        aspect=sensor_aspect,
    )
    _draw_responsive_cam_window(
        "Right Fisheye Feed (4:3, 160 deg)",
        rig.right.out_tex.glo,
        (x_pos, pad + pip_h + 10.0),
        (pip_w, pip_h),
        aspect=sensor_aspect,
    )

    return wall_changed, alu_changed, floor_changed, maze_to_load
