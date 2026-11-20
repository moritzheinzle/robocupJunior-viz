"""Clean docked ImGui HUD: 3D Simulator tab, 2D Maze & Generator tab, and 4:3 PiP feeds."""

from __future__ import annotations
from dataclasses import dataclass, field
import math
from pathlib import Path
import random
from imgui_bundle import imgui
from .dataset_explorer import DatasetExplorerState, draw_dataset_studio_tabs, load_dataset
from .victim_presets import (
    delete_victim_preset,
    list_victim_presets,
    load_victim_preset,
    save_victim_preset,
)
from .dataset_exporter import SYNTH_CLASS_PRESETS
from .fisheye_rig import DualFisheyeRig, FisheyeParams, calibrate_fisheye_from_checkerboards
from .cm5_vision_hub import CM5VisionState, draw_cm5_vision_panel
from .live_api import LiveRunServer
from .maze_2d_view import Editor2DState, draw_2d_maze_canvas
from .maze_generator import GeneratorConfig
from .maze_schema import MazeData
from .pbr_renderer import LightingSettings, MAX_OVERHEAD_LIGHTS, OverheadLight
from .pi_calib_hub import PiCalibState, draw_cm5_lens_calib_controls, draw_cm5_tab
from .robot_controller import RobotController
from .vision_pipeline import VISION_PRESETS, VisionGraph, build_preset_graph, load_vision_graph
from .vision_ui import VisionState, draw_vision_tab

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

_TOOL_NAMES = ["Inspect", "Toggle Wall", "Paint Tile", "Place / Remove Victim", "Set Start Tile"]
_SURFACE_LIST = ["white", "silver", "blue", "red", "black"]
_VICTIM_PRESETS = [
    "Smiley (Happy / Unharmed)",
    "Smiley (Sad / Harmed)",
    "Cognitive (Harmed, +2)",
    "Cognitive (Stable, +1)",
    "Cognitive (Fake Decoy)",
    "Cognitive (Custom Rings)",
]


@dataclass
class LightingVarianceConfig:
    enabled: bool = True
    overhead_scale_min: float = 0.65
    overhead_scale_max: float = 1.95
    led_min: float = 1.10
    led_max: float = 3.40
    kelvin_min: float = 3600.0
    kelvin_max: float = 7000.0
    exposure_min: float = 1.15
    exposure_max: float = 1.85
    diffuser_jitter: bool = True


@dataclass
class RobotPoseRangeConfig:
    dist_min_cm: float = 2.0
    dist_max_cm: float = 14.0
    yaw_max_deg: float = 24.0


@dataclass
class NoiseVarianceConfig:
    enabled: bool = True
    surface_noise_min: float = 0.0
    surface_noise_max: float = 0.45
    cam_grain_min: float = 0.0
    cam_grain_max: float = 8.0
    jpeg_quality_min: int = 85
    motion_blur_max: int = 3
    vignette_max: float = 0.25
    chromatic_max: float = 1.0


@dataclass
class SmileyVarianceConfig:
    enabled: bool = True
    stroke_min: float = 1.6
    stroke_max: float = 7.2
    color_mode: int = 0  # 0=High-Contrast All, 1=Dark/Black Only, 2=Vibrant Colors, 3=Low-Contrast/Pastel
    rot_max_deg: float = 45.0
    vary_eye_shape: bool = True


@dataclass
class UIState:
    active_workspace: int = 0  # 0 = 3D Simulator, 1 = 2D Maze & Generator
    wall_preset_idx: int = 0
    alu_preset_idx: int = 0
    floor_preset_idx: int = 0
    selected_light_idx: int = 0
    show_debug_rays: bool = True
    available_mazes: list[str] = field(default_factory=list)
    selected_maze_idx: int = 0
    custom_maze_path: str = ""
    maze_status: str = ""
    export_filename: str = "assets/generated-2027.rcjmaze.json"
    gen_cfg: GeneratorConfig = field(default_factory=GeneratorConfig)
    editor_2d: Editor2DState = field(default_factory=Editor2DState)
    dirty_2d: bool = False
    follow_robot: bool = False
    victim_category_idx: int = 0  # 0=All, 1=Valid Smileys, 2=Valid Cognitive, 3=Fake/Decoys
    victim_view_idx: int = 0
    victim_view_info: str = "Press the button to capture a randomized 3D fisheye view of a victim."
    victim_preset_name: str = "default"
    victim_preset_idx: int = 0
    victim_preset_status: str = ""
    light_var: LightingVarianceConfig = field(default_factory=LightingVarianceConfig)
    pose_range: RobotPoseRangeConfig = field(default_factory=RobotPoseRangeConfig)
    noise_var: NoiseVarianceConfig = field(default_factory=NoiseVarianceConfig)
    smiley_var: SmileyVarianceConfig = field(default_factory=SmileyVarianceConfig)
    dataset_out_dir: str = "datasets/smiley_32x32"
    dataset_samples: int = 200
    dataset_seed: int = 123
    dataset_roi_mode: int = 0  # 0=Vision+IoU, 1=GT 3D ROI, 2=Vision Raw
    dataset_roi_script_idx: int = 0  # 0=Active Vision Tab, 1..N=Presets, N+1..=Saved JSONs
    dataset_gt_bw: int = 1     # 0=Grayscale, 1=Otsu BW
    dataset_save_fp: bool = True
    dataset_group_unknown: bool = True
    dataset_synth_all: bool = True
    dataset_synth_preset_idx: int = 2  # 2 = Valid Smileys (happy/sad/neutral) only on wall
    dataset_studio_1wall: bool = False
    dataset_include_wall_fakes: bool = False
    dataset_gen_mode: int = 0  # 0=Fast Synthetic 2D (No 3D/ROI), 1=3D PBR + Fisheye/ROI
    dataset_fast2d_size_idx: int = 0  # 0=32x32, 1=64x64
    dataset_fast2d_bw: bool = False
    dataset_fast2d_persp_deg: float = 28.0
    dataset_fast2d_noise_max: float = 10.0
    dataset_fast2d_preset_idx: int = 0
    dataset_fast2d_white_outside: bool = True
    dataset_fast2d_fake_white_ratio: float = 0.50
    dataset_fast2d_rim_pad_min: float = 1.01
    sim_speed: float = 1.0
    show_3d_map: bool = True
    eval_max_sim_s: float = 45.0
    eval_cam_hz: float = 12.0
    eval_speed: float = 0.28
    eval_file_input: str = ""
    eval_combos: list = field(default_factory=list)
    eval_combo_enabled: list[bool] = field(default_factory=list)
    eval_results: list = field(default_factory=list)
    eval_selected_idx: int = 0
    eval_selected_tile: tuple[int, int, int] | None = None
    eval_session: Any = None
    dataset_fast2d_rim_pad_max: float = 1.06
    dataset_fast2d_blur_prob: float = 0.60
    dataset_fast2d_jpeg_min: int = 55
    dataset_fast2d_gain_min: float = 0.78
    dataset_fast2d_gain_max: float = 1.18
    dataset_append: bool = False
    dataset_curriculum_idx: int = 0  # 0=off, 1=easy, 2=medium, 3=hard
    dataset_curriculum_seed: int = 123
    dataset_status: str = ""
    dataset_exporting: bool = False
    dataset_progress: float = 0.0
    dataset_progress_text: str = ""
    calib_json_path: str = "assets/fisheye_calib.json"
    calib_board_dir: str = "assets/checkerboards"
    calib_cols: int = 9
    calib_rows: int = 6
    calib_square_mm: float = 25.0
    calib_status: str = ""
    live_server: LiveRunServer = field(default_factory=LiveRunServer)
    dataset_explorer: DatasetExplorerState = field(default_factory=DatasetExplorerState)
    vision: VisionState = field(default_factory=VisionState)
    pi_calib: PiCalibState = field(default_factory=PiCalibState)
    cm5_vision: CM5VisionState = field(default_factory=CM5VisionState)
    dark_theme: bool = False
    sim_view_tex_glo: int = 0
    sim_det_left_glo: int = 0
    sim_det_right_glo: int = 0
    sim_view_size: tuple[int, int] = (800, 600)
    sim_view_hovered: bool = False
    dock_inited: set[int] = field(default_factory=set)


def get_dataset_roi_script_options(root_dir: Path) -> list[tuple[str, str, int | Path | None]]:
    """Return (label, kind, ref) tuples for selecting the ROI Vision script in dataset export."""
    opts: list[tuple[str, str, int | Path | None]] = [("Active Vision Tab", "active", None)]
    for i, pname in enumerate(VISION_PRESETS):
        opts.append((f"Preset: {pname}", "preset", i))
    pdir = root_dir / "assets" / "vision_pipelines"
    if pdir.exists():
        for jp in sorted(pdir.glob("*.json")):
            opts.append((f"File: {jp.name}", "file", jp))
    return opts


def resolve_dataset_roi_graph(ui_state: UIState, root_dir: Path) -> VisionGraph:
    """Build or return the VisionGraph selected in Batch Dataset Export."""
    opts = get_dataset_roi_script_options(root_dir)
    idx = max(0, min(ui_state.dataset_roi_script_idx, len(opts) - 1))
    _, kind, ref = opts[idx]
    if kind == "preset" and isinstance(ref, int):
        return build_preset_graph(ref)
    if kind == "file" and isinstance(ref, Path):
        return load_vision_graph(ref)
    return ui_state.vision.graph


def filter_victims_by_category(victims: list, category_idx: int) -> list:
    if category_idx == 1:
        return [v for v in victims if v.type == "smiley" and not v.subtype.startswith("fake")]
    if category_idx == 2:
        return [v for v in victims if v.type == "cognitive" and not v.subtype.startswith("fake")]
    if category_idx == 3:
        return [v for v in victims if v.subtype.startswith("fake")]
    return list(victims)


@dataclass
class UIActions:
    wall_changed: bool = False
    alu_changed: bool = False
    floor_changed: bool = False
    maze_to_load: str | None = None
    generate_requested: bool = False
    export_path: str | None = None
    rebuild_3d_from_maze: bool = False
    center_camera: bool = False
    capture_victim_view: bool = False
    export_dataset: bool = False
    generate_fast2d: bool = False
    cancel_export: bool = False
    run_maze_eval: bool = False
    cancel_maze_eval: bool = False


def apply_ui_theme(dark: bool = False) -> bool:
    """Apply a simple, clean Slate (dark) / Cream (light) ImGui theme."""
    style = imgui.get_style()
    style.window_rounding = 6.0
    style.child_rounding = 6.0
    style.frame_rounding = 5.0
    style.popup_rounding = 6.0
    style.scrollbar_rounding = 6.0
    style.grab_rounding = 4.0
    style.tab_rounding = 5.0
    style.window_padding = (11.0, 9.0)
    style.frame_padding = (8.0, 5.0)
    style.item_spacing = (8.0, 6.0)
    style.indent_spacing = 14.0
    style.scrollbar_size = 13.0
    style.window_border_size = 1.0
    style.frame_border_size = 1.0
    style.tab_bar_border_size = 1.0

    accent_main = (0.235, 0.255, 0.290, 1.0) if not dark else (0.330, 0.400, 0.500, 1.0)
    accent_hov = (0.310, 0.335, 0.380, 1.0) if not dark else (0.410, 0.490, 0.600, 1.0)
    accent_hi = (0.450, 0.480, 0.530, 1.0) if not dark else (0.550, 0.630, 0.740, 1.0)

    if not dark:
        # Cream (Light)
        bg_win = (0.969, 0.961, 0.941, 1.0)    # #f7f5f0
        bg_child = (0.988, 0.984, 0.973, 1.0)  # #fcfbf8
        bg_frame = (0.918, 0.910, 0.886, 1.0)  # #eae8e2
        bg_hover = (0.855, 0.847, 0.820, 1.0)
        bg_active = (0.780, 0.773, 0.745, 1.0)
        btn_bg = (0.863, 0.855, 0.831, 1.0)
        btn_hov = (0.776, 0.769, 0.741, 1.0)
        border = (0.820, 0.812, 0.788, 1.0)
        text = (0.118, 0.161, 0.231, 1.0)      # #1e293b
        text_dim = (0.392, 0.455, 0.545, 1.0)
        title_bg = (0.933, 0.925, 0.902, 1.0)
        title_act = (0.886, 0.878, 0.851, 1.0)
        tab_bg = (0.902, 0.894, 0.871, 1.0)
    else:
        # Slate (Dark)
        bg_win = (0.059, 0.090, 0.165, 1.0)    # #0f172a
        bg_child = (0.118, 0.161, 0.231, 1.0)  # #1e293b
        bg_frame = (0.200, 0.255, 0.333, 1.0)  # #334155
        bg_hover = (0.278, 0.333, 0.412, 1.0)  # #475569
        bg_active = (0.392, 0.455, 0.545, 1.0) # #64748b
        btn_bg = (0.200, 0.255, 0.333, 1.0)
        btn_hov = (0.278, 0.333, 0.412, 1.0)
        border = (0.200, 0.255, 0.333, 1.0)
        text = (0.945, 0.961, 0.976, 1.0)      # #f1f5f9
        text_dim = (0.580, 0.639, 0.722, 1.0)  # #94a3b8
        title_bg = (0.047, 0.067, 0.114, 1.0)
        title_act = (0.118, 0.161, 0.231, 1.0)
        tab_bg = (0.118, 0.161, 0.231, 1.0)

    style.set_color_(imgui.Col_.text, text)
    style.set_color_(imgui.Col_.text_disabled, text_dim)
    style.set_color_(imgui.Col_.window_bg, bg_win)
    style.set_color_(imgui.Col_.child_bg, bg_child)
    style.set_color_(imgui.Col_.popup_bg, bg_child)
    style.set_color_(imgui.Col_.border, border)
    style.set_color_(imgui.Col_.border_shadow, (0.0, 0.0, 0.0, 0.0))
    style.set_color_(imgui.Col_.docking_empty_bg, bg_child)

    style.set_color_(imgui.Col_.frame_bg, bg_frame)
    style.set_color_(imgui.Col_.frame_bg_hovered, bg_hover)
    style.set_color_(imgui.Col_.frame_bg_active, bg_active)

    style.set_color_(imgui.Col_.title_bg, title_bg)
    style.set_color_(imgui.Col_.title_bg_active, title_act)
    style.set_color_(imgui.Col_.title_bg_collapsed, title_bg)
    style.set_color_(imgui.Col_.menu_bar_bg, title_bg)

    style.set_color_(imgui.Col_.scrollbar_bg, bg_win)
    style.set_color_(imgui.Col_.scrollbar_grab, bg_active)
    style.set_color_(imgui.Col_.scrollbar_grab_hovered, text_dim)
    style.set_color_(imgui.Col_.scrollbar_grab_active, accent_hi)

    style.set_color_(imgui.Col_.check_mark, accent_main if not dark else accent_hi)
    style.set_color_(imgui.Col_.slider_grab, accent_main if not dark else accent_hi)
    style.set_color_(imgui.Col_.slider_grab_active, accent_hov)

    style.set_color_(imgui.Col_.button, btn_bg)
    style.set_color_(imgui.Col_.button_hovered, btn_hov)
    style.set_color_(imgui.Col_.button_active, accent_hov)

    style.set_color_(imgui.Col_.header, bg_frame)
    style.set_color_(imgui.Col_.header_hovered, bg_hover)
    style.set_color_(imgui.Col_.header_active, accent_hov)

    style.set_color_(imgui.Col_.separator, border)
    style.set_color_(imgui.Col_.separator_hovered, accent_hov)
    style.set_color_(imgui.Col_.separator_active, accent_hi)

    style.set_color_(imgui.Col_.tab, tab_bg)
    style.set_color_(imgui.Col_.tab_hovered, bg_hover)
    style.set_color_(imgui.Col_.tab_selected, bg_frame if not dark else (0.24, 0.30, 0.39, 1.0))
    style.set_color_(imgui.Col_.tab_selected_overline, accent_main if not dark else accent_hi)
    style.set_color_(imgui.Col_.tab_dimmed, title_bg)
    style.set_color_(imgui.Col_.tab_dimmed_selected, bg_hover)
    style.set_color_(imgui.Col_.plot_histogram, (0.24, 0.52, 0.36, 1.0) if not dark else (0.28, 0.62, 0.44, 1.0))
    style.set_color_(imgui.Col_.plot_histogram_hovered, (0.28, 0.60, 0.42, 1.0))
    style.set_color_(imgui.Col_.table_header_bg, bg_frame)
    style.set_color_(imgui.Col_.table_border_strong, border)
    style.set_color_(imgui.Col_.table_border_light, border)
    style.set_color_(imgui.Col_.table_row_bg_alt, (0.0, 0.0, 0.0, 0.025) if not dark else (1.0, 1.0, 1.0, 0.03))
    return dark


def _draw_theme_icon_button(dark: bool) -> bool:
    """Draw a vector Sun/Moon icon button to toggle between Dark and Light modes."""
    clicked = imgui.invisible_button("##ThemeIconBtn", (30.0, 24.0))
    hovered = imgui.is_item_hovered()
    r_min = imgui.get_item_rect_min()
    r_max = imgui.get_item_rect_max()
    dl = imgui.get_window_draw_list()
    bg_col = imgui.get_color_u32((0.30, 0.22, 0.13, 1.0) if hovered else (0.216, 0.157, 0.086, 1.0))
    dl.add_rect_filled(r_min, r_max, bg_col, 5.0)
    cx = (r_min.x + r_max.x) * 0.5
    cy = (r_min.y + r_max.y) * 0.5
    fg_u32 = imgui.get_color_u32((0.733, 0.733, 0.733, 1.0))
    if dark:
        # Sun icon (click to switch to Light mode)
        dl.add_circle_filled((cx, cy), 4.2, fg_u32)
        for i in range(8):
            ang = i * (math.pi / 4.0)
            p0 = (cx + math.cos(ang) * 6.0, cy + math.sin(ang) * 6.0)
            p1 = (cx + math.cos(ang) * 8.2, cy + math.sin(ang) * 8.2)
            dl.add_line(p0, p1, fg_u32, 1.5)
    else:
        # Moon crescent icon (click to switch to Dark mode)
        dl.add_circle_filled((cx, cy), 6.2, fg_u32)
        dl.add_circle_filled((cx + 3.0, cy - 2.0), 5.2, bg_col)
    if hovered:
        imgui.set_tooltip("Switch to Light Mode" if dark else "Switch to Dark Mode")
    return clicked


def _draw_fitted_cam(tex_glo: int, label: str, aspect: float, max_h: float) -> None:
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


def _draw_top_bar(
    win_w: int,
    fps: float,
    maze: MazeData,
    robot: RobotController,
    ui_state: UIState,
) -> bool:
    center_cam = False
    flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_scrollbar
        | imgui.WindowFlags_.no_docking
    )
    imgui.set_next_window_pos((0, 0), imgui.Cond_.always)
    imgui.set_next_window_size((float(win_w), 46.0), imgui.Cond_.always)
    if imgui.begin("##TopNavBar", None, flags):
        # Left: Workspace Navigation Tabs
        for idx, title in enumerate(("  3D Simulator  ", "  2D Maze & Generator  ", "  View Victims  ", "  Vision  ", "  Dataset  ", "  CM5  ", "  Maze Eval  ")):
            if idx > 0:
                imgui.same_line()
            is_active = ui_state.active_workspace == idx
            if is_active:
                act_bg = (0.24, 0.26, 0.30, 1.0) if not ui_state.dark_theme else (0.27, 0.34, 0.44, 1.0)
                imgui.push_style_color(imgui.Col_.button, act_bg)
                imgui.push_style_color(imgui.Col_.text, (0.98, 0.98, 0.96, 1.0))
            if imgui.button(title):
                ui_state.active_workspace = idx
            if is_active:
                imgui.pop_style_color(2)

        # Right-aligned: Robot Controls + Theme + Reset Layout + FPS (clearly separated from tabs)
        fps_text = f"{fps:.0f} FPS"
        right_w = 520.0 if ui_state.active_workspace == 0 else 360.0
        target_x = max(imgui.get_cursor_pos_x() + 24.0, float(win_w) - right_w)
        imgui.same_line()
        imgui.set_cursor_pos_x(target_x)

        was_auto = robot.auto_explore
        auto_lbl = "Auto-Drive: ON" if was_auto else "Auto-Drive: OFF"
        if was_auto:
            imgui.push_style_color(imgui.Col_.button, (0.14, 0.62, 0.36, 1.0))
            imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
        if imgui.button(auto_lbl):
            robot.auto_explore = not robot.auto_explore
        if was_auto:
            imgui.pop_style_color(2)

        imgui.same_line()
        if imgui.button("Reset"):
            robot.reset_to_spawn()

        imgui.same_line()
        blink_en = robot.victim_signal.cfg.enabled
        if not blink_en:
            imgui.push_style_color(imgui.Col_.button, (0.55, 0.25, 0.25, 0.85))
            imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
        if imgui.button("Blink: ON" if blink_en else "Blink: OFF"):
            robot.victim_signal.cfg.enabled = not blink_en
            if not robot.victim_signal.cfg.enabled:
                robot.victim_signal.signaling = False
                robot.victim_signal.signal_timer_s = 0.0
        if not blink_en:
            imgui.pop_style_color(2)

        if ui_state.active_workspace == 0:
            imgui.same_line()
            was_follow = ui_state.follow_robot
            if was_follow:
                imgui.push_style_color(imgui.Col_.button, (0.24, 0.26, 0.30, 1.0) if not ui_state.dark_theme else (0.27, 0.34, 0.44, 1.0))
                imgui.push_style_color(imgui.Col_.text, (0.98, 0.98, 0.96, 1.0))
            if imgui.button("Follow"):
                ui_state.follow_robot = not ui_state.follow_robot
            if was_follow:
                imgui.pop_style_color(2)
            imgui.same_line()
            if imgui.button("Center"):
                ui_state.follow_robot = False
                center_cam = True

        imgui.same_line(spacing=12.0)
        if _draw_theme_icon_button(ui_state.dark_theme):
            ui_state.dark_theme = not ui_state.dark_theme
            apply_ui_theme(ui_state.dark_theme)

        imgui.same_line()
        if imgui.button("Layout"):
            ui_state.dock_inited.discard(ui_state.active_workspace)

        imgui.same_line(spacing=10.0)
        if robot.victim_signal.signaling:
            sig_col = (0.88, 0.56, 0.12, 1.0) if robot.victim_signal.blink_on else (0.35, 0.25, 0.10, 1.0)
            imgui.text_colored(
                sig_col,
                f"BLINK: {robot.victim_signal.signal_label.upper()} ({robot.victim_signal.signal_timer_s:.1f}s)",
            )
            imgui.same_line(spacing=10.0)
        imgui.text_disabled(fps_text)
    imgui.end()
    return center_cam


def _setup_workspace_dockspace(
    ws_id: int,
    win_w: int,
    win_h: int,
    top_h: float,
    ui_state: UIState,
) -> None:
    """Create a full-body DockSpace host window and initialize default splits per workspace."""
    host_flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_collapse
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_bring_to_front_on_focus
        | imgui.WindowFlags_.no_nav_focus
        | imgui.WindowFlags_.no_docking
    )
    body_h = max(200.0, float(win_h) - top_h)
    imgui.set_next_window_pos((0.0, top_h), imgui.Cond_.always)
    imgui.set_next_window_size((float(win_w), body_h), imgui.Cond_.always)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (0.0, 0.0))
    imgui.push_style_var(imgui.StyleVar_.window_border_size, 0.0)
    imgui.begin(f"##DockHost_{ws_id}", None, host_flags)
    imgui.pop_style_var(2)

    dockspace_id = imgui.get_id(f"DockSpace_{ws_id}")
    imgui.dock_space(dockspace_id, (0.0, 0.0))

    if ws_id not in ui_state.dock_inited:
        ui_state.dock_inited.add(ws_id)
        db = imgui.internal
        db.dock_builder_remove_node(dockspace_id)
        db.dock_builder_add_node(dockspace_id, imgui.internal.DockNodeFlagsPrivate_.dock_space)
        db.dock_builder_set_node_size(dockspace_id, (float(win_w), body_h))

        if ws_id == 0:
            _, left_id, rem_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.24)
            _, right_id, center_id = db.dock_builder_split_node_py(rem_id, imgui.Dir.right, 0.30)
            _, r_top_id, r_bot_id = db.dock_builder_split_node_py(right_id, imgui.Dir.up, 0.50)
            db.dock_builder_dock_window("Simulator Controls", left_id)
            db.dock_builder_dock_window("3D Viewport", center_id)
            db.dock_builder_dock_window("Left Fisheye (160°)", r_top_id)
            db.dock_builder_dock_window("Right Fisheye (160°)", r_bot_id)
        elif ws_id == 1:
            _, left_id, right_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.25)
            db.dock_builder_dock_window("Maze & Generator", left_id)
            db.dock_builder_dock_window("2D Maze Canvas", right_id)
        elif ws_id == 2:
            _, left_id, right_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.25)
            db.dock_builder_dock_window("Victim Inspector", left_id)
            db.dock_builder_dock_window("Victim 3D Render", right_id)
        elif ws_id == 3:
            _, left_id, right_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.48)
            db.dock_builder_dock_window("Vision Cameras", left_id)
            db.dock_builder_dock_window("Vision Node Graph", right_id)
        elif ws_id == 4:
            _, left_id, right_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.56)
            _, r_top_id, r_bot_id = db.dock_builder_split_node_py(right_id, imgui.Dir.up, 0.38)
            db.dock_builder_dock_window("Dataset Grid", left_id)
            db.dock_builder_dock_window("Sample Inspector", r_top_id)
            db.dock_builder_dock_window("Dataset Generator", r_bot_id)
            db.dock_builder_dock_window("Train CNN & Export ONNX", r_bot_id)
            db.dock_builder_dock_window("CNN Tester (ONNX)", r_bot_id)

        db.dock_builder_finish(dockspace_id)

    imgui.end()


def draw_hud(
    win_w: int,
    win_h: int,
    fps: float,
    maze: MazeData,
    robot: RobotController,
    lighting: LightingSettings,
    fisheye: FisheyeParams,
    rig: DualFisheyeRig,
    ui_state: UIState,
) -> UIActions:
    """Render dockable HUD across all 4 workspaces."""
    actions = UIActions()
    top_h = 46.0
    body_h = max(200.0, float(win_h) - top_h)

    actions.center_camera = _draw_top_bar(win_w, fps, maze, robot, ui_state)
    if ui_state.active_workspace not in (4, 5, 6):
        _setup_workspace_dockspace(ui_state.active_workspace, win_w, win_h, top_h, ui_state)

    if ui_state.active_workspace == 0:
        # ---- 3D SIMULATOR MODE ----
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
                    imgui.text(
                        f"State: {robot.nav_state} | Yaw: {math.degrees(robot.yaw_rad):.1f} deg"
                    )
                    imgui.text(f"Pos: ({robot.x:.2f}, {robot.y:.2f}, {robot.z:.2f}) m")
                    imgui.text(
                        f"ToF (cm) F:{robot.tof_front_left*100:.1f}/{robot.tof_front_right*100:.1f} "
                        f"L:{robot.tof_left_front*100:.1f}/{robot.tof_left_rear*100:.1f} "
                        f"R:{robot.tof_right_front*100:.1f}/{robot.tof_right_rear*100:.1f} B:{robot.tof_back*100:.1f}"
                    )
                    _, ui_state.sim_speed = imgui.slider_float("Sim Speed##sim", ui_state.sim_speed, 1.0, 20.0, "%.0fx")
                    _, ui_state.show_3d_map = imgui.checkbox("Show 3D SLAM Map##sim", ui_state.show_3d_map)
                    imgui.same_line()
                    if imgui.small_button("Clear Map##sim"):
                        robot.clear_map()
                    mstats = robot.map_stats()
                    imgui.text_disabled(
                        f"Map: {mstats['visited_tiles']}/{mstats['total_tiles']} ({mstats['coverage_pct']:.0f}%) | "
                        f"Walls: {mstats['wall_accuracy_pct']:.0f}% | Victims: {mstats['mapped_victims']}"
                    )
                    if imgui.collapsing_header("Live Interactive 2D Map"):
                        avail_m = imgui.get_content_region_avail()
                        side_m = max(110.0, min(avail_m.x - 8.0, 210.0))
                        c_px = side_m / max(1, max(maze.cols, maze.rows))
                        mp0 = imgui.get_cursor_screen_pos()
                        mdl = imgui.get_window_draw_list()
                        cur_flr = robot.current_tile()[2]
                        for (mc, mr, me), tile in maze.tiles.items():
                            if me != cur_flr:
                                continue
                            x0, y0 = mp0.x + mc * c_px, mp0.y + mr * c_px
                            x1, y1 = x0 + c_px, y0 + c_px
                            is_vis = (mc, mr, me) in robot.visited_tiles
                            mdl.add_rect_filled((x0 + 1, y0 + 1), (x1 - 1, y1 - 1), imgui.get_color_u32((0.18, 0.48, 0.30, 0.72) if is_vis else (0.16, 0.16, 0.18, 0.55)))
                            dw = robot.discovered_walls.get((mc, mr, me), set())
                            dc = imgui.get_color_u32((0.12, 0.88, 0.98, 0.95))
                            if "north" in dw:
                                mdl.add_line((x0, y0 + 1), (x1, y0 + 1), dc, 2.0)
                            if "south" in dw:
                                mdl.add_line((x0, y1 - 1), (x1, y1 - 1), dc, 2.0)
                            if "west" in dw:
                                mdl.add_line((x0 + 1, y0), (x0 + 1, y1), dc, 2.0)
                            if "east" in dw:
                                mdl.add_line((x1 - 1, y0), (x1 - 1, y1), dc, 2.0)
                        for mv in robot.mapped_victims:
                            mdl.add_circle_filled((mp0.x + (mv["col"] + 0.5) * c_px, mp0.y + (mv["row"] + 0.5) * c_px), 3.5, imgui.get_color_u32((0.95, 0.25, 0.75, 1.0)))
                        s_t = max(maze.settings.tile_size_m, 1e-4)
                        rx_m = mp0.x + (robot.x / s_t) * c_px
                        rz_m = mp0.y + (robot.z / s_t) * c_px
                        mdl.add_circle_filled((rx_m, rz_m), 4.5, imgui.get_color_u32((1.0, 0.85, 0.15, 1.0)))
                        imgui.invisible_button("##LiveSimMapBtn", (side_m, side_m))
                        if imgui.is_item_hovered() and imgui.is_mouse_clicked(0):
                            mpos = imgui.get_mouse_pos()
                            tc = max(0, min(maze.cols - 1, int((mpos.x - mp0.x) / max(c_px, 1e-3))))
                            tr = max(0, min(maze.rows - 1, int((mpos.y - mp0.y) / max(c_px, 1e-3))))
                            tx, tz = maze.tile_center_xz(tc, tr)
                            robot.x, robot.z = tx, tz
                            robot.y = maze.elevation_at(tx, tz, ref_y=robot.y)
                        if imgui.is_item_hovered():
                            imgui.set_tooltip("Click any tile to teleport robot there")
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
                            imgui.text_colored(sc, f"SIGNALING: {vs_obj.signal_label.upper()} ({vs_obj.signal_timer_s:.1f}s) | Found: {vs_obj.total_victims_found}")
                        elif not vs_obj.armed:
                            imgui.text_disabled(f"Waiting for New Field | Found: {vs_obj.total_victims_found}")
                        else:
                            imgui.text_disabled(f"Armed (Ready) | Found: {vs_obj.total_victims_found}")
                    if imgui.collapsing_header("PID Gains & Sensor Imperfections"):
                        _, robot.pid.target_speed = imgui.slider_float(
                            "Auto Speed", robot.pid.target_speed, 0.06, 0.36, "%.2f m/s"
                        )
                        _, robot.pid.kp = imgui.slider_float("Kp", robot.pid.kp, 0.5, 10.0, "%.2f")
                        _, robot.pid.ki = imgui.slider_float("Ki", robot.pid.ki, 0.0, 2.0, "%.2f")
                        _, robot.pid.kd = imgui.slider_float("Kd", robot.pid.kd, 0.0, 3.0, "%.2f")
                        _, robot.pid.sensor_noise_mm = imgui.slider_float(
                            "ToF Noise", robot.pid.sensor_noise_mm, 0.0, 15.0, "%.1f mm"
                        )
                        _, robot.pid.steering_bias = imgui.slider_float(
                            "Steering Bias", robot.pid.steering_bias, -0.5, 0.5, "%.2f"
                        )
                        _, robot.pid.wobble_amp = imgui.slider_float(
                            "Motor Wobble", robot.pid.wobble_amp, 0.0, 0.6, "%.2f"
                        )
                        _, robot.pid.wall_offset_cm = imgui.slider_float(
                            "Wall Offset", robot.pid.wall_offset_cm, -5.0, 5.0, "%.1f cm"
                        )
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
                        Path(__file__).resolve().parents[2],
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
                    if imgui.button("Calibrate from Checkerboards", (-1, 0)):
                        try:
                            res = calibrate_fisheye_from_checkerboards(
                                Path(ui_state.calib_board_dir.strip()),
                                ui_state.calib_cols,
                                ui_state.calib_rows,
                                ui_state.calib_square_mm * 0.001,
                                fisheye,
                            )
                            ui_state.calib_status = f"RMS={res['rms']:.3f} ({res['used']}/{res['total']} imgs)"
                        except Exception as exc:
                            ui_state.calib_status = f"Calib err: {exc}"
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
                _draw_fitted_cam(rig.left.out_tex.glo, "Left Cam (4:3, 160°)", sensor_aspect, max(90.0, avail_l.y * 0.50 - 22.0))
                imgui.separator()
                _draw_fitted_cam(ui_state.sim_det_left_glo, "Left Detection Output", 1.0, max(90.0, avail_l.y * 0.45 - 22.0))
            else:
                _draw_fitted_cam(rig.left.out_tex.glo, "Left Cam (4:3, 160°)", sensor_aspect, max(120.0, avail_l.y - 24.0))
        imgui.end()

        if imgui.begin("Right Fisheye (160°)"):
            avail_r = imgui.get_content_region_avail()
            if ui_state.sim_det_right_glo != 0:
                _draw_fitted_cam(rig.right.out_tex.glo, "Right Cam (4:3, 160°)", sensor_aspect, max(90.0, avail_r.y * 0.50 - 22.0))
                imgui.separator()
                _draw_fitted_cam(ui_state.sim_det_right_glo, "Right Detection Output", 1.0, max(90.0, avail_r.y * 0.45 - 22.0))
            else:
                _draw_fitted_cam(rig.right.out_tex.glo, "Right Cam (4:3, 160°)", sensor_aspect, max(120.0, avail_r.y - 24.0))
        imgui.end()

    elif ui_state.active_workspace == 1:
        # ---- 2D MAZE & GENERATOR MODE ----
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

        # Dockable 2D Top-Down Maze Canvas
        if imgui.begin("2D Maze Canvas"):
            if draw_2d_maze_canvas(maze, robot.x, robot.z, robot.yaw_rad, ui_state.editor_2d, slam_robot=robot):
                if ui_state.editor_2d.auto_sync_3d:
                    actions.rebuild_3d_from_maze = True
                else:
                    ui_state.dirty_2d = True
        imgui.end()

    elif ui_state.active_workspace == 2:
        # ---- VIEW VICTIMS MODE ----
        if imgui.begin("Victim Inspector"):
            imgui.text("Victim 3D Fisheye Inspector")
            imgui.text_disabled("Captures a real 3D PBR fisheye view from a")
            imgui.text_disabled("physically valid, randomized camera pose.")
            if imgui.collapsing_header("Victim View Presets (Save / Load)##vp", imgui.TreeNodeFlags_.default_open):
                root_p = Path(__file__).resolve().parents[2]
                vp_list = list_victim_presets(root_p)
                if vp_list:
                    ui_state.victim_preset_idx = min(ui_state.victim_preset_idx, len(vp_list) - 1)
                    imgui.push_item_width(150.0)
                    _, ui_state.victim_preset_idx = imgui.combo("##vp_sel", ui_state.victim_preset_idx, vp_list)
                    imgui.pop_item_width()
                    imgui.same_line()
                    if imgui.button("Load##vp"):
                        sel_name = vp_list[ui_state.victim_preset_idx]
                        if load_victim_preset(root_p, sel_name, ui_state):
                            ui_state.victim_preset_name = sel_name
                            ui_state.victim_preset_status = f"Loaded '{sel_name}'"
                    imgui.same_line()
                    if imgui.button("Del##vp"):
                        sel_name = vp_list[ui_state.victim_preset_idx]
                        if delete_victim_preset(root_p, sel_name):
                            ui_state.victim_preset_status = f"Deleted '{sel_name}'"
                else:
                    imgui.text_disabled("No saved presets yet.")
                imgui.push_item_width(150.0)
                _, ui_state.victim_preset_name = imgui.input_text("##vp_name", ui_state.victim_preset_name)
                imgui.pop_item_width()
                imgui.same_line()
                if imgui.button("Save Preset##vp"):
                    p_out = save_victim_preset(root_p, ui_state.victim_preset_name, ui_state)
                    ui_state.victim_preset_status = f"Saved '{p_out.stem}'"
                if ui_state.victim_preset_status:
                    imgui.text_disabled(ui_state.victim_preset_status)
            imgui.separator()
            cat_labels = [
                f"All Victims ({len(maze.victims)})",
                f"Valid Smileys ({len(filter_victims_by_category(maze.victims, 1))})",
                f"Valid Cognitive ({len(filter_victims_by_category(maze.victims, 2))})",
                f"Fake / Decoys ({len(filter_victims_by_category(maze.victims, 3))})",
            ]
            cat_c, new_cat = imgui.combo("Category", ui_state.victim_category_idx, cat_labels)
            if cat_c:
                ui_state.victim_category_idx = new_cat
                ui_state.victim_view_idx = 0

            filtered_v = filter_victims_by_category(maze.victims, ui_state.victim_category_idx)
            v_labels = ["Random in Category"] + [
                f"{v.id} ({v.type}: {v.subtype})" for v in filtered_v
            ]
            ui_state.victim_view_idx = min(ui_state.victim_view_idx, len(v_labels) - 1)
            _, ui_state.victim_view_idx = imgui.combo(
                "Target", ui_state.victim_view_idx, v_labels
            )
            _, ui_state.dataset_synth_all = imgui.checkbox("Vary Victim Image After Every Visit", ui_state.dataset_synth_all)
            _, ui_state.dataset_studio_1wall = imgui.checkbox("Use 3-Tile Studio (Instead of Maze)", ui_state.dataset_studio_1wall)
            if ui_state.dataset_studio_1wall and ui_state.dataset_synth_all:
                _, ui_state.dataset_synth_preset_idx = imgui.combo(
                    "Classes##ds",
                    ui_state.dataset_synth_preset_idx,
                    [p[0] for p in SYNTH_CLASS_PRESETS],
                )
            imgui.spacing()
            if imgui.button("Capture Random Victim View (N)", (-1, 34.0)):
                actions.capture_victim_view = True
            if not imgui.get_io().want_capture_keyboard and imgui.is_key_pressed(imgui.Key.n, False):
                actions.capture_victim_view = True
            imgui.spacing()
            imgui.separator()
            pr = ui_state.pose_range
            if imgui.collapsing_header("Pose Variance (Physical Limits)", imgui.TreeNodeFlags_.default_open):
                _, pr.dist_min_cm = imgui.slider_float("Dist Min", pr.dist_min_cm, 1.5, 14.0, "%.1f cm")
                _, pr.dist_max_cm = imgui.slider_float("Dist Max", pr.dist_max_cm, 2.5, 22.0, "%.1f cm")
                _, pr.yaw_max_deg = imgui.slider_float("Angle +/-", pr.yaw_max_deg, 0.0, 45.0, "%.0f deg")
            lv = ui_state.light_var
            if imgui.collapsing_header("Lighting Variance", imgui.TreeNodeFlags_.default_open):
                _, lv.enabled = imgui.checkbox("Randomize Lighting", lv.enabled)
                if lv.enabled:
                    _, lv.diffuser_jitter = imgui.checkbox("Jitter Overhead Position", lv.diffuser_jitter)
                    _, lv.overhead_scale_min = imgui.slider_float("Overhead Min", lv.overhead_scale_min, 0.1, 1.5, "%.2fx")
                    _, lv.overhead_scale_max = imgui.slider_float("Overhead Max", lv.overhead_scale_max, 0.5, 3.0, "%.2fx")
                    _, lv.led_min = imgui.slider_float("LED Min", lv.led_min, 0.0, 2.0, "%.2f")
                    _, lv.led_max = imgui.slider_float("LED Max", lv.led_max, 0.5, 4.5, "%.2f")
                    _, lv.kelvin_min = imgui.slider_float("Kelvin Min", lv.kelvin_min, 2700.0, 6000.0, "%.0f K")
                    _, lv.kelvin_max = imgui.slider_float("Kelvin Max", lv.kelvin_max, 4000.0, 8500.0, "%.0f K")
                    _, lv.exposure_min = imgui.slider_float("Exposure Min", lv.exposure_min, 0.5, 1.5, "%.2f")
                    _, lv.exposure_max = imgui.slider_float("Exposure Max", lv.exposure_max, 0.8, 2.5, "%.2f")
            nv = ui_state.noise_var
            if imgui.collapsing_header("Wall / Victim / Cam Noise", imgui.TreeNodeFlags_.default_open):
                _, nv.enabled = imgui.checkbox("Randomize Noise", nv.enabled)
                if nv.enabled:
                    _, nv.surface_noise_min = imgui.slider_float("Surface Min", nv.surface_noise_min, 0.0, 1.0, "%.2f")
                    _, nv.surface_noise_max = imgui.slider_float("Surface Max", nv.surface_noise_max, 0.0, 1.5, "%.2f")
                    _, nv.cam_grain_min = imgui.slider_float("Cam Grain Min", nv.cam_grain_min, 0.0, 15.0, "%.1f")
                    _, nv.cam_grain_max = imgui.slider_float("Cam Grain Max", nv.cam_grain_max, 0.0, 25.0, "%.1f")
                    _, nv.jpeg_quality_min = imgui.slider_int("JPEG Min Q", nv.jpeg_quality_min, 40, 100)
                    _, nv.motion_blur_max = imgui.slider_int("Motion Blur Max", nv.motion_blur_max, 0, 9)
                    _, nv.vignette_max = imgui.slider_float("Vignette Max", nv.vignette_max, 0.0, 0.65, "%.2f")
                    _, nv.chromatic_max = imgui.slider_float("Chromatic Shift", nv.chromatic_max, 0.0, 2.5, "%.1f px")
            sv = ui_state.smiley_var
            if imgui.collapsing_header("Smiley Style Variance", imgui.TreeNodeFlags_.default_open):
                _, sv.enabled = imgui.checkbox("Randomize Smiley Style", sv.enabled)
                if sv.enabled:
                    _, sv.stroke_min = imgui.slider_float("Stroke Min##sv", sv.stroke_min, 1.0, 6.0, "%.1f")
                    _, sv.stroke_max = imgui.slider_float("Stroke Max##sv", sv.stroke_max, 1.5, 9.5, "%.1f")
                    sv.stroke_max = max(sv.stroke_min, sv.stroke_max)
                    _, sv.color_mode = imgui.combo(
                        "Colors##sv",
                        sv.color_mode,
                        ["High-Contrast All", "Dark / Charcoal Only", "Vibrant Colors", "Low-Contrast / Pastel"],
                    )
                    _, sv.rot_max_deg = imgui.slider_float("Rotation +/-##sv", sv.rot_max_deg, 0.0, 180.0, "%.0f deg")
                    _, sv.vary_eye_shape = imgui.checkbox("Vary Eye Shape##sv", sv.vary_eye_shape)
            imgui.spacing()
            if imgui.button("Open Dataset Generator ->", (-1, 28.0)):
                ui_state.active_workspace = 4
            imgui.separator()
            imgui.text_wrapped(ui_state.victim_view_info)
        imgui.end()

        if imgui.begin("Victim 3D Render"):
            sensor_aspect = rig.out_width / max(float(rig.out_height), 1.0)
            avail_v = imgui.get_content_region_avail()
            _draw_fitted_cam(
                rig.victim_cam.out_tex.glo,
                "Real 3D PBR 160° Fisheye Render (640x480)",
                sensor_aspect,
                max(200.0, avail_v.y - 28.0),
            )
        imgui.end()

    elif ui_state.active_workspace == 3:
        if draw_vision_tab(ui_state.vision, ui_state.dark_theme):
            actions.capture_victim_view = True

    elif ui_state.active_workspace in (4, 5):
        root_p = Path(__file__).resolve().parents[2]
        imgui.set_next_window_pos((0.0, top_h), imgui.Cond_.always)
        imgui.set_next_window_size((float(win_w), body_h), imgui.Cond_.always)
        wflags = (
            imgui.WindowFlags_.no_title_bar
            | imgui.WindowFlags_.no_resize
            | imgui.WindowFlags_.no_move
            | imgui.WindowFlags_.no_collapse
            | imgui.WindowFlags_.no_bring_to_front_on_focus
            | imgui.WindowFlags_.no_docking
        )
        win_name = "##WorkspaceDataset" if ui_state.active_workspace == 4 else "##WorkspaceCM5"
        if imgui.begin(win_name, None, wflags):
            if ui_state.active_workspace == 4:
                if not ui_state.dataset_explorer.samples and not getattr(ui_state, "_ds_auto_loaded", False):
                    ui_state._ds_auto_loaded = True  # type: ignore[attr-defined]
                    ds_check = Path(ui_state.dataset_explorer.dataset_dir.strip())
                    if not ds_check.is_absolute():
                        ds_check = root_p / ds_check
                    if (ds_check / "metadata.jsonl").is_file() or (ds_check / "dataset.npz").is_file():
                        load_dataset(ui_state.dataset_explorer, root_p)
                draw_dataset_studio_tabs(
                    ui_state,
                    actions,
                    root_p,
                    get_dataset_roi_script_options(root_p),
                )
            else:
                if imgui.begin_tab_bar("##CM5SubTabs"):
                    if imgui.begin_tab_item("C++ Vision Streamer (8090)")[0]:
                        draw_cm5_vision_panel(ui_state.cm5_vision, ui_state.vision.graph, root_p)
                        imgui.end_tab_item()
                    if imgui.begin_tab_item("Camera Calibration (8766)")[0]:
                        draw_cm5_tab(ui_state.pi_calib, root_p)
                        imgui.end_tab_item()
                    imgui.end_tab_bar()
        imgui.end()

    elif ui_state.active_workspace == 6:
        from .maze_evaluator import EvalCombo, default_eval_combos, discover_pipeline_combos

        root_p = Path(__file__).resolve().parents[2]
        if not ui_state.eval_combos:
            file_combos = discover_pipeline_combos(root_p)
            ui_state.eval_combos = file_combos + default_eval_combos()
            ui_state.eval_combo_enabled = [True] * len(file_combos) + [False] * (len(ui_state.eval_combos) - len(file_combos))
            if not file_combos:
                ui_state.eval_combo_enabled = [True] * len(ui_state.eval_combos)

        sess = ui_state.eval_session
        is_running = sess is not None and not getattr(sess, "done", True)

        imgui.set_next_window_pos((0.0, top_h), imgui.Cond_.always)
        imgui.set_next_window_size((float(win_w), body_h), imgui.Cond_.always)
        wflags = (
            imgui.WindowFlags_.no_title_bar
            | imgui.WindowFlags_.no_resize
            | imgui.WindowFlags_.no_move
            | imgui.WindowFlags_.no_collapse
            | imgui.WindowFlags_.no_bring_to_front_on_focus
            | imgui.WindowFlags_.no_docking
        )
        if imgui.begin("##WorkspaceMazeEval", None, wflags):
            avail = imgui.get_content_region_avail()
            left_w = min(400.0, avail.x * 0.35)
            if imgui.begin_child("##EvalLeft", (left_w, avail.y), True):
                imgui.text_colored((0.20, 0.72, 0.95, 1.0), "Fast Maze Eval & Mapping")
                imgui.separator()
                _, ui_state.eval_max_sim_s = imgui.slider_float("Max Sim Time", ui_state.eval_max_sim_s, 10.0, 120.0, "%.0f s")
                _, ui_state.eval_cam_hz = imgui.slider_float("Camera Rate", ui_state.eval_cam_hz, 4.0, 30.0, "%.0f Hz")
                _, ui_state.eval_speed = imgui.slider_float("Robot Speed", ui_state.eval_speed, 0.14, 0.40, "%.2f m/s")
                imgui.spacing()
                if is_running:
                    c_idx = min(sess.combo_idx + 1, len(sess.combos))
                    c_name = sess.combos[min(sess.combo_idx, len(sess.combos) - 1)].name
                    frac = (sess.combo_idx + sess.active_step / max(1, sess.total_steps)) / max(1, len(sess.combos))
                    imgui.progress_bar(frac, (-1.0, 22.0), f"Running {c_idx}/{len(sess.combos)}: {c_name}")
                    if imgui.button("Cancel Evaluation", (-1.0, 28.0)):
                        actions.cancel_maze_eval = True
                else:
                    if imgui.button("Run Evaluation (Non-Blocking)", (-1.0, 32.0)):
                        actions.run_maze_eval = True

                imgui.spacing()
                imgui.set_next_item_width(-95.0)
                _, ui_state.eval_file_input = imgui.input_text_with_hint("##EvalFileIn", "path/to/pipeline.json", ui_state.eval_file_input)
                imgui.same_line()
                if imgui.button("+ Add File", (88.0, 0.0)) and ui_state.eval_file_input.strip():
                    fp = Path(ui_state.eval_file_input.strip())
                    if not fp.is_absolute():
                        fp = root_p / fp
                    if fp.is_file():
                        ui_state.eval_combos.insert(0, EvalCombo(name=f"File: {fp.stem}", preset_idx=-1, file_path=str(fp)))
                        ui_state.eval_combo_enabled.insert(0, True)
                        ui_state.eval_file_input = ""
                if imgui.button("+ Add Active Vision Tab", (-1.0, 0.0)):
                    ui_state.eval_combos.insert(
                        0,
                        EvalCombo(
                            name=f"Active Vision Tab ({len(ui_state.eval_combos) + 1})",
                            preset_idx=0,
                            custom_graph=ui_state.vision.graph,
                            target_speed=ui_state.eval_speed,
                        ),
                    )
                    ui_state.eval_combo_enabled.insert(0, True)
                if imgui.small_button("Rescan Files"):
                    existing_paths = {c.file_path for c in ui_state.eval_combos if c.file_path}
                    for fc in discover_pipeline_combos(root_p):
                        if fc.file_path not in existing_paths:
                            ui_state.eval_combos.insert(0, fc)
                            ui_state.eval_combo_enabled.insert(0, True)
                imgui.same_line()
                if imgui.small_button("All"):
                    ui_state.eval_combo_enabled = [True] * len(ui_state.eval_combos)
                imgui.same_line()
                if imgui.small_button("None"):
                    ui_state.eval_combo_enabled = [False] * len(ui_state.eval_combos)
                imgui.separator()
                imgui.text("Combinations to Evaluate:")
                for ci, combo in enumerate(ui_state.eval_combos):
                    if ci >= len(ui_state.eval_combo_enabled):
                        ui_state.eval_combo_enabled.append(True)
                    _, ui_state.eval_combo_enabled[ci] = imgui.checkbox(f"{combo.name}##evc_{ci}", ui_state.eval_combo_enabled[ci])
            imgui.end_child()

            imgui.same_line()
            if imgui.begin_child("##EvalRight", (0.0, avail.y), True):
                results = ui_state.eval_results
                if not results and not is_running:
                    imgui.text_disabled("Select pipeline files or presets on the left and click 'Run Evaluation (Non-Blocking)'.")
                else:
                    tflags = imgui.TableFlags_.borders | imgui.TableFlags_.row_bg | imgui.TableFlags_.resizable
                    if results:
                        imgui.text(f"Comparison Results ({len(results)} completed, sorted by F1 -> Coverage -> Speed):")
                        if imgui.begin_table("##EvalTable", 8, tflags, (0.0, 195.0)):
                            for col_name in ("Combination", "F1", "TP/FP/FN", "Subtypes", "Map Cov", "Wall Acc", "Vis ms", "Sim/Wall"):
                                imgui.table_setup_column(col_name)
                            imgui.table_headers_row()
                            for ri, r in enumerate(results):
                                imgui.table_next_row()
                                imgui.table_next_column()
                                sel = ri == ui_state.eval_selected_idx
                                if imgui.selectable(f"{r.combo_name}##er_{ri}", sel, imgui.SelectableFlags_.span_all_columns)[0]:
                                    ui_state.eval_selected_idx = ri
                                imgui.table_next_column()
                                imgui.text(f"{r.f1:.3f}")
                                imgui.table_next_column()
                                imgui.text(f"{r.tp}/{r.fp}/{r.fn}")
                                imgui.table_next_column()
                                imgui.text(f"{r.subtype_matches}/{r.subtype_total}")
                                imgui.table_next_column()
                                imgui.text(f"{r.coverage_pct:.1f}%")
                                imgui.table_next_column()
                                imgui.text(f"{r.wall_accuracy_pct:.1f}%")
                                imgui.table_next_column()
                                imgui.text(f"{r.avg_vision_ms:.2f}")
                                imgui.table_next_column()
                                imgui.text(f"{r.sim_time_s:.1f}s / {r.wall_time_s:.2f}s ({r.speedup:.1f}x)")
                            imgui.end_table()

                    # Show live running robot map OR selected result map
                    imgui.separator()
                    rem = imgui.get_content_region_avail()
                    map_w = min(350.0, rem.x * 0.43)
                    if imgui.begin_child("##EvalMapView", (map_w, rem.y), True):
                        if is_running and sess.active_robot is not None:
                            ar = sess.active_robot
                            m_title = f"LIVE Map: {sess.combos[sess.combo_idx].name} ({ar._sim_time:.1f}s)"
                            vis_set = ar.visited_tiles
                            dw_dict = {k: list(v) for k, v in ar.discovered_walls.items()}
                            mv_list = ar.mapped_victims
                            live_rpos = (ar.x, ar.z)
                        elif results:
                            ui_state.eval_selected_idx = max(0, min(ui_state.eval_selected_idx, len(results) - 1))
                            sel_r = results[ui_state.eval_selected_idx]
                            m_title = f"2D Discovered Map: {sel_r.combo_name}"
                            vis_set = set(sel_r.visited_tiles)
                            dw_dict = sel_r.discovered_walls
                            mv_list = sel_r.mapped_victims
                            live_rpos = None
                        else:
                            m_title = "2D Discovered Map"
                            vis_set, dw_dict, mv_list, live_rpos = set(), {}, [], None

                        imgui.text(m_title)
                        canvas_sz = imgui.get_content_region_avail()
                        side_px = max(120.0, min(canvas_sz.x - 12.0, canvas_sz.y - 48.0))
                        cell_px = side_px / max(1, max(maze.cols, maze.rows))
                        p0 = imgui.get_cursor_screen_pos()
                        dl = imgui.get_window_draw_list()
                        for (mc, mr, me), tile in maze.tiles.items():
                            if me != 0:
                                continue
                            x0, y0 = p0.x + mc * cell_px, p0.y + mr * cell_px
                            x1, y1 = x0 + cell_px, y0 + cell_px
                            is_vis = (mc, mr, me) in vis_set
                            is_sel_t = ui_state.eval_selected_tile == (mc, mr, me)
                            bg_col = imgui.get_color_u32((0.18, 0.46, 0.30, 0.72) if is_vis else (0.16, 0.16, 0.18, 0.55))
                            dl.add_rect_filled((x0 + 1, y0 + 1), (x1 - 1, y1 - 1), bg_col)
                            if is_sel_t:
                                dl.add_rect((x0 + 1, y0 + 1), (x1 - 1, y1 - 1), imgui.get_color_u32((1.0, 0.90, 0.25, 1.0)), 0.0, 0, 2.0)
                            gt_col = imgui.get_color_u32((0.45, 0.45, 0.48, 0.45))
                            if tile.walls.get("north"):
                                dl.add_line((x0, y0), (x1, y0), gt_col, 1.0)
                            if tile.walls.get("south"):
                                dl.add_line((x0, y1), (x1, y1), gt_col, 1.0)
                            if tile.walls.get("west"):
                                dl.add_line((x0, y0), (x0, y1), gt_col, 1.0)
                            if tile.walls.get("east"):
                                dl.add_line((x1, y0), (x1, y1), gt_col, 1.0)
                            dw = dw_dict.get((mc, mr, me), [])
                            dw_col = imgui.get_color_u32((0.15, 0.85, 0.95, 0.95))
                            if "north" in dw:
                                dl.add_line((x0, y0 + 1), (x1, y0 + 1), dw_col, 2.5)
                            if "south" in dw:
                                dl.add_line((x0, y1 - 1), (x1, y1 - 1), dw_col, 2.5)
                            if "west" in dw:
                                dl.add_line((x0 + 1, y0), (x0 + 1, y1), dw_col, 2.5)
                            if "east" in dw:
                                dl.add_line((x1 - 1, y0), (x1 - 1, y1), dw_col, 2.5)
                        for gv in maze.victims:
                            gx = p0.x + (gv.col + 0.5) * cell_px
                            gy = p0.y + (gv.row + 0.5) * cell_px
                            dl.add_rect((gx - 5, gy - 5), (gx + 5, gy + 5), imgui.get_color_u32((1.0, 0.85, 0.1, 1.0)), 0.0, 0, 2.0)
                        for mv in mv_list:
                            mx = p0.x + (mv["col"] + 0.5) * cell_px
                            my = p0.y + (mv["row"] + 0.5) * cell_px
                            dl.add_circle_filled((mx, my), 4.0, imgui.get_color_u32((0.95, 0.25, 0.75, 1.0)))
                        if live_rpos is not None:
                            s_t = max(maze.settings.tile_size_m, 1e-4)
                            dl.add_circle_filled((p0.x + (live_rpos[0] / s_t) * cell_px, p0.y + (live_rpos[1] / s_t) * cell_px), 5.0, imgui.get_color_u32((1.0, 0.9, 0.15, 1.0)))
                        imgui.invisible_button("##EvalMapCanvas", (side_px, side_px))
                        if imgui.is_item_hovered() and imgui.is_mouse_clicked(0):
                            mpos = imgui.get_mouse_pos()
                            tc = max(0, min(maze.cols - 1, int((mpos.x - p0.x) / max(cell_px, 1e-3))))
                            tr = max(0, min(maze.rows - 1, int((mpos.y - p0.y) / max(cell_px, 1e-3))))
                            ui_state.eval_selected_tile = (tc, tr, 0)
                        if ui_state.eval_selected_tile is not None:
                            st_k = ui_state.eval_selected_tile
                            gt_t = maze.tiles.get(st_k)
                            gt_ws = sorted(s for s, has_w in gt_t.walls.items() if has_w) if gt_t else []
                            disc_ws = sorted(dw_dict.get(st_k, []))
                            imgui.text_disabled(f"Tile {st_k[:2]}: GT={gt_ws} | ToF={disc_ws}")
                        else:
                            imgui.text_disabled("Click any tile to inspect GT vs ToF walls")
                    imgui.end_child()

                    imgui.same_line()
                    if imgui.begin_child("##EvalVictimBreakdown", (0.0, rem.y), True):
                        if results:
                            sel_r = results[ui_state.eval_selected_idx]
                            imgui.text(f"Per-Victim Match Breakdown ({sel_r.combo_name}):")
                            if imgui.begin_table("##VictimMatches", 4, tflags):
                                for cn in ("Ground Truth", "Detected", "Status", "Conf"):
                                    imgui.table_setup_column(cn)
                                imgui.table_headers_row()
                                for vm in sel_r.victim_matches:
                                    imgui.table_next_row()
                                    imgui.table_next_column()
                                    imgui.text(vm["gt"])
                                    imgui.table_next_column()
                                    imgui.text(vm["detected"])
                                    imgui.table_next_column()
                                    st = vm["status"]
                                    col = (
                                        (0.25, 0.85, 0.40, 1.0) if st == "MATCH"
                                        else (0.95, 0.75, 0.20, 1.0) if st == "WRONG_TYPE"
                                        else (0.95, 0.30, 0.30, 1.0)
                                    )
                                    imgui.text_colored(col, st)
                                    imgui.table_next_column()
                                    imgui.text(f"{vm['conf']:.2f}")
                                imgui.end_table()
                        else:
                            imgui.text_disabled("Waiting for first combination to complete...")
                    imgui.end_child()
            imgui.end_child()
        imgui.end()

    return actions
