"""Docked ImGui HUD shell: theme, top navigation bar, dockspace builder, and workspace dispatch."""

from __future__ import annotations

import math
from pathlib import Path

from imgui_bundle import imgui

from ..cm5_vision_hub import draw_cm5_vision_panel
from ..fisheye_rig import DualFisheyeRig, FisheyeParams
from ..maze_schema import MazeData
from ..pbr_renderer import LightingSettings
from ..pi_calib_hub import draw_cm5_tab
from ..robot_controller import RobotController
from .panels.dataset_panel import draw_dataset_studio_tabs, load_dataset_async
from .panels.eval_panel import draw_eval_workspace
from .panels.maze_panel import draw_maze_workspace
from .panels.sim_panel import draw_fitted_cam as _draw_fitted_cam, draw_sim_workspace
from .panels.victim_panel import draw_victim_workspace
from .panels.vision_ui import draw_vision_tab
from .state import UIActions, UIState, get_dataset_roi_script_options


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
        dl.add_circle_filled((cx, cy), 4.2, fg_u32)
        for i in range(8):
            ang = i * (math.pi / 4.0)
            p0 = (cx + math.cos(ang) * 6.0, cy + math.sin(ang) * 6.0)
            p1 = (cx + math.cos(ang) * 8.2, cy + math.sin(ang) * 8.2)
            dl.add_line(p0, p1, fg_u32, 1.5)
    else:
        dl.add_circle_filled((cx, cy), 6.2, fg_u32)
        dl.add_circle_filled((cx + 3.0, cy - 2.0), 5.2, bg_col)
    if hovered:
        imgui.set_tooltip("Switch to Light Mode" if dark else "Switch to Dark Mode")
    return clicked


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
        for idx, title in enumerate(("  3D Sim  ", "  2D Maze  ", "  Victims  ", "  Vision  ", "  Dataset  ", "  CM5  ", "  Maze Eval  ")):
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
    """Create a full-body DockSpace host window and initialize default splits for dockable workspaces."""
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
    """Render dockable HUD across all workspaces."""
    ui_state.tasks.poll_completed()
    ui_state.dataset_explorer._tasks.poll_completed()

    actions = UIActions()
    top_h = 46.0
    body_h = max(200.0, float(win_h) - top_h)
    root_p = Path(__file__).resolve().parents[3]

    actions.center_camera = _draw_top_bar(win_w, fps, maze, robot, ui_state)
    if ui_state.active_workspace not in (4, 5, 6):
        _setup_workspace_dockspace(ui_state.active_workspace, win_w, win_h, top_h, ui_state)

    if ui_state.active_workspace == 0:
        draw_sim_workspace(maze, robot, lighting, fisheye, rig, ui_state, actions, root_p)
    elif ui_state.active_workspace == 1:
        draw_maze_workspace(maze, robot, ui_state, actions)
    elif ui_state.active_workspace == 2:
        draw_victim_workspace(maze, rig, ui_state, actions, root_p)
    elif ui_state.active_workspace == 3:
        if draw_vision_tab(ui_state.vision, ui_state.dark_theme):
            actions.capture_victim_view = True
    elif ui_state.active_workspace in (4, 5):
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
                if not ui_state.dataset_explorer.samples and not ui_state.ds_auto_loaded:
                    ui_state.ds_auto_loaded = True
                    ds_check = Path(ui_state.dataset_explorer.dataset_dir.strip())
                    if not ds_check.is_absolute():
                        ds_check = root_p / ds_check
                    if (ds_check / "metadata.jsonl").is_file() or (ds_check / "dataset.npz").is_file():
                        load_dataset_async(ui_state.dataset_explorer, root_p)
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
        draw_eval_workspace(win_w, top_h, body_h, maze, ui_state, actions, root_p)

    return actions
