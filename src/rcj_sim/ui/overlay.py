"""Modern ImGui HUD shell: left icon rail, slim top bar, bottom status bar, and DockSpace."""

from __future__ import annotations

from pathlib import Path

from imgui_bundle import icons_fontawesome_6 as fa6
from imgui_bundle import imgui

from ..cm5_vision_hub import draw_cm5_vision_panel
from ..fisheye_rig import DualFisheyeRig, FisheyeParams
from ..maze_schema import MazeData
from ..pbr_renderer import LightingSettings
from ..pi_calib_hub import draw_cm5_tab
from ..robot_controller import RobotController
from .components import badge, bold_font, mono_font, toggle_pill
from .panels.dataset_panel import draw_dataset_studio_tabs, load_dataset_async
from .panels.eval_panel import draw_eval_workspace
from .panels.maze_panel import draw_maze_workspace
from .panels.sim_panel import draw_fitted_cam as _draw_fitted_cam, draw_sim_workspace
from .panels.victim_panel import draw_victim_workspace
from .panels.vision_ui import draw_vision_tab
from .state import UIActions, UIState, get_dataset_roi_script_options
from .theme import apply_ui_theme, get_fonts, get_palette, init_ui_fonts

RAIL_WIDTH = 56.0
TOP_BAR_HEIGHT = 40.0
STATUS_BAR_HEIGHT = 26.0

# 5 Consolidated Rail Workspaces:
# 0 -> Simulate (ws 0)
# 1 -> Maze Editor (ws 1)
# 2 -> Vision & CM5 (ws 3 = Vision Lab, ws 5 = CM5 Hub)
# 3 -> ML Studio (ws 4 = Dataset & CNN, ws 2 = Victim Inspector)
# 4 -> Evaluate (ws 6)
_RAIL_ITEMS = (
    (0, fa6.ICON_FA_CUBE, "Simulate", "3D Simulator & Dual 160° Fisheye"),
    (1, fa6.ICON_FA_MAP, "Maze Editor", "2D Maze Editor & Procedural Generator"),
    (2, fa6.ICON_FA_EYE, "Vision & CM5", "OpenCV Node Graph, Live Cams & CM5 Hub"),
    (3, fa6.ICON_FA_BRAIN, "ML Studio", "Dataset Generator, Explorer, Victims & CNN Trainer"),
    (4, fa6.ICON_FA_CHART_LINE, "Evaluate", "Automated Maze Benchmark & Run Replay"),
)


def _rail_index_for_workspace(ws: int) -> int:
    if ws == 0:
        return 0
    if ws == 1:
        return 1
    if ws in (3, 5):
        return 2
    if ws in (2, 4):
        return 3
    return 4


def _draw_left_rail(win_h: int, ui_state: UIState) -> None:
    """VS Code / Rerun.io style 56px vertical icon navigation rail."""
    pal = get_palette()
    fonts = get_fonts()
    active_rail = _rail_index_for_workspace(ui_state.active_workspace)

    flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_scrollbar
        | imgui.WindowFlags_.no_docking
    )
    imgui.set_next_window_pos((0.0, 0.0), imgui.Cond_.always)
    imgui.set_next_window_size((RAIL_WIDTH, float(win_h)), imgui.Cond_.always)
    imgui.push_style_color(imgui.Col_.window_bg, pal.rail_bg)
    imgui.push_style_color(imgui.Col_.border, pal.border)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (6.0, 10.0))
    imgui.push_style_var(imgui.StyleVar_.window_rounding, 0.0)
    imgui.push_style_var(imgui.StyleVar_.item_spacing, (0.0, 6.0))

    if imgui.begin("##LeftIconRail", None, flags):
        dl = imgui.get_window_draw_list()

        # Brand mark at top
        p0 = imgui.get_cursor_screen_pos()
        brand_sz = (44.0, 34.0)
        cx = p0.x + brand_sz[0] * 0.5
        cy = p0.y + brand_sz[1] * 0.5
        dl.add_rect_filled(
            (p0.x + 5.0, p0.y + 1.0),
            (p0.x + brand_sz[0] - 5.0, p0.y + brand_sz[1] - 1.0),
            imgui.get_color_u32((pal.accent[0], pal.accent[1], pal.accent[2], 0.22)),
            8.0,
        )
        if fonts.icon_lg is not None:
            imgui.push_font(fonts.icon_lg, 18.0)
        ic_sz = imgui.calc_text_size(fa6.ICON_FA_ROBOT)
        dl.add_text(
            (cx - ic_sz.x * 0.5, cy - ic_sz.y * 0.5),
            imgui.get_color_u32(pal.accent),
            fa6.ICON_FA_ROBOT,
        )
        if fonts.icon_lg is not None:
            imgui.pop_font()
        imgui.dummy(brand_sz)
        if imgui.is_item_hovered():
            imgui.set_tooltip("RCJ Rescue Maze 2027 Simulator")

        imgui.spacing()

        # 5 Workspace icon buttons
        for rail_id, icon, title, desc in _RAIL_ITEMS:
            is_act = active_rail == rail_id
            btn_p0 = imgui.get_cursor_screen_pos()
            if is_act:
                bg = (pal.accent[0], pal.accent[1], pal.accent[2], 0.20)
                fg = pal.accent if pal.dark else pal.accent
            else:
                bg = (0.0, 0.0, 0.0, 0.0)
                fg = pal.text_muted

            imgui.push_style_color(imgui.Col_.button, bg)
            imgui.push_style_color(imgui.Col_.button_hovered, (pal.accent[0], pal.accent[1], pal.accent[2], 0.14))
            imgui.push_style_color(imgui.Col_.button_active, (pal.accent[0], pal.accent[1], pal.accent[2], 0.26))
            imgui.push_style_color(imgui.Col_.text, fg)
            imgui.push_style_var(imgui.StyleVar_.frame_rounding, 8.0)
            if fonts.icon_lg is not None:
                imgui.push_font(fonts.icon_lg, 18.0)
            clicked = imgui.button(f"{icon}##rail_{rail_id}", (44.0, 42.0))
            if fonts.icon_lg is not None:
                imgui.pop_font()
            imgui.pop_style_var()
            imgui.pop_style_color(4)

            if is_act:
                dl.add_rect_filled(
                    (0.0, btn_p0.y + 7.0),
                    (3.5, btn_p0.y + 35.0),
                    imgui.get_color_u32(pal.accent),
                    2.0,
                )

            if imgui.is_item_hovered():
                imgui.set_tooltip(f"{title}\n{desc}")

            if clicked:
                if rail_id == 0:
                    ui_state.active_workspace = 0
                elif rail_id == 1:
                    ui_state.active_workspace = 1
                elif rail_id == 2:
                    ui_state.active_workspace = 3 if ui_state.vision_submode == 0 else 5
                elif rail_id == 3:
                    ui_state.active_workspace = 4 if ui_state.ml_submode == 0 else 2
                elif rail_id == 4:
                    ui_state.active_workspace = 6

        # Bottom utility icons: Theme toggle + Reset Layout
        bottom_y = max(imgui.get_cursor_pos_y() + 12.0, float(win_h) - 102.0)
        imgui.set_cursor_pos_y(bottom_y)
        imgui.push_style_color(imgui.Col_.button, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_color(imgui.Col_.button_hovered, (pal.text_muted[0], pal.text_muted[1], pal.text_muted[2], 0.18))
        imgui.push_style_color(imgui.Col_.text, pal.text_muted)
        imgui.push_style_var(imgui.StyleVar_.frame_rounding, 8.0)

        theme_ic = fa6.ICON_FA_SUN if ui_state.dark_theme else fa6.ICON_FA_MOON
        if imgui.button(f"{theme_ic}##rail_theme", (44.0, 38.0)):
            ui_state.dark_theme = not ui_state.dark_theme
            apply_ui_theme(ui_state.dark_theme)
        if imgui.is_item_hovered():
            imgui.set_tooltip("Switch to Light Mode" if ui_state.dark_theme else "Switch to Dark Mode")

        if imgui.button(f"{fa6.ICON_FA_TABLE_COLUMNS}##rail_layout", (44.0, 38.0)):
            ui_state.dock_inited.discard(ui_state.active_workspace)
        if imgui.is_item_hovered():
            imgui.set_tooltip("Reset Workspace Layout")

        imgui.pop_style_var()
        imgui.pop_style_color(3)

    imgui.end()
    imgui.pop_style_var(3)
    imgui.pop_style_color(2)


def _draw_top_bar(
    win_w: int,
    maze: MazeData,
    robot: RobotController,
    ui_state: UIState,
) -> None:
    """Slim 40px contextual header bar with sub-mode pills and live status badges."""
    pal = get_palette()
    active_rail = _rail_index_for_workspace(ui_state.active_workspace)
    _, rail_icon, rail_title, _ = _RAIL_ITEMS[active_rail]

    flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_scrollbar
        | imgui.WindowFlags_.no_docking
    )
    imgui.set_next_window_pos((RAIL_WIDTH, 0.0), imgui.Cond_.always)
    imgui.set_next_window_size((max(200.0, float(win_w) - RAIL_WIDTH), TOP_BAR_HEIGHT), imgui.Cond_.always)
    imgui.push_style_color(imgui.Col_.window_bg, pal.rail_bg)
    imgui.push_style_color(imgui.Col_.border, pal.border)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (14.0, 6.0))
    imgui.push_style_var(imgui.StyleVar_.window_rounding, 0.0)

    if imgui.begin("##TopContextBar", None, flags):
        imgui.align_text_to_frame_padding()
        with bold_font():
            imgui.text_colored(pal.accent, rail_icon)
            imgui.same_line(spacing=8.0)
            imgui.text_colored(pal.text, rail_title)

        # Sub-mode segmented pills for consolidated workspaces
        if active_rail == 2:  # Vision & CM5
            imgui.same_line(spacing=18.0)
            if toggle_pill("Node Lab", ui_state.active_workspace == 3, icon=fa6.ICON_FA_DIAGRAM_PROJECT, height=26.0):
                ui_state.vision_submode = 0
                ui_state.active_workspace = 3
            imgui.same_line(spacing=6.0)
            if toggle_pill("CM5 Hardware", ui_state.active_workspace == 5, icon=fa6.ICON_FA_MICROCHIP, height=26.0):
                ui_state.vision_submode = 1
                ui_state.active_workspace = 5
        elif active_rail == 3:  # ML Studio
            imgui.same_line(spacing=18.0)
            if toggle_pill("Dataset & CNN", ui_state.active_workspace == 4, icon=fa6.ICON_FA_DATABASE, height=26.0):
                ui_state.ml_submode = 0
                ui_state.active_workspace = 4
            imgui.same_line(spacing=6.0)
            if toggle_pill("Victim Inspector", ui_state.active_workspace == 2, icon=fa6.ICON_FA_CROSSHAIRS, height=26.0):
                ui_state.ml_submode = 1
                ui_state.active_workspace = 2

        # Right-aligned status pills
        right_pills: list[tuple[str, str, str]] = []
        if robot.victim_signal.signaling:
            right_pills.append((
                f"BLINK: {robot.victim_signal.signal_label.upper()} ({robot.victim_signal.signal_timer_s:.1f}s)",
                "warn" if robot.victim_signal.blink_on else "neutral",
                fa6.ICON_FA_BOLT,
            ))
        if ui_state.live_server.running:
            right_pills.append((f"API :{ui_state.live_server.port}", "ok", fa6.ICON_FA_SATELLITE_DISH))
        if ui_state.cm5_vision._polling or ui_state.pi_calib._polling:
            right_pills.append(("CM5 Live", "teal", fa6.ICON_FA_VIDEO))
        right_pills.append((f"{maze.name} ({maze.cols}x{maze.rows})", "neutral", fa6.ICON_FA_BORDER_ALL))

        est_w = sum(imgui.calc_text_size(f"{ic} {txt}" if ic else txt).x + 22.0 for txt, _, ic in right_pills)
        avail_w = imgui.get_window_width()
        target_x = max(imgui.get_cursor_pos_x() + 16.0, avail_w - est_w - 14.0)
        imgui.same_line()
        imgui.set_cursor_pos_x(target_x)
        for idx, (txt, tone, ic) in enumerate(right_pills):
            if idx > 0:
                imgui.same_line(spacing=6.0)
            badge(txt, tone=tone, icon=ic)

    imgui.end()
    imgui.pop_style_var(2)
    imgui.pop_style_color(2)


def _draw_status_bar(
    win_w: int,
    win_h: int,
    fps: float,
    robot: RobotController,
    ui_state: UIState,
) -> None:
    """Slim 26px bottom telemetry & background-task status bar."""
    pal = get_palette()
    flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_scrollbar
        | imgui.WindowFlags_.no_docking
    )
    imgui.set_next_window_pos((RAIL_WIDTH, float(win_h) - STATUS_BAR_HEIGHT), imgui.Cond_.always)
    imgui.set_next_window_size((max(200.0, float(win_w) - RAIL_WIDTH), STATUS_BAR_HEIGHT), imgui.Cond_.always)
    imgui.push_style_color(imgui.Col_.window_bg, pal.rail_bg)
    imgui.push_style_color(imgui.Col_.border, pal.border)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (12.0, 4.0))
    imgui.push_style_var(imgui.StyleVar_.window_rounding, 0.0)

    if imgui.begin("##BottomStatusBar", None, flags):
        mstats = robot.map_stats()
        with mono_font():
            imgui.text_colored(pal.teal if robot.auto_explore else pal.text_muted, f"{fa6.ICON_FA_COMPASS} {robot.nav_state}")
            imgui.same_line(spacing=14.0)
            imgui.text_colored(
                pal.text_muted,
                f"{fa6.ICON_FA_MAP_PIN} {mstats['visited_tiles']}/{mstats['total_tiles']} ({mstats['coverage_pct']:.0f}%)",
            )
            imgui.same_line(spacing=14.0)
            imgui.text_colored(pal.text_muted, f"{fa6.ICON_FA_USER_INJURED} {mstats['mapped_victims']}")

            if ui_state.tasks.has_running() or ui_state.dataset_explorer._tasks.has_running():
                imgui.same_line(spacing=18.0)
                imgui.text_colored(pal.info, f"{fa6.ICON_FA_SPINNER} Background task running...")
            elif ui_state.dataset_exporting:
                imgui.same_line(spacing=18.0)
                imgui.text_colored(pal.info, f"{fa6.ICON_FA_DOWNLOAD} {ui_state.dataset_progress_text}")

            fps_str = f"{fps:4.0f} FPS"
            fps_w = imgui.calc_text_size(fps_str).x
            imgui.same_line()
            imgui.set_cursor_pos_x(max(imgui.get_cursor_pos_x() + 12.0, imgui.get_window_width() - fps_w - 14.0))
            fps_col = pal.ok if fps >= 45.0 else (pal.warn if fps >= 25.0 else pal.err)
            imgui.text_colored(fps_col, fps_str)

    imgui.end()
    imgui.pop_style_var(2)
    imgui.pop_style_color(2)


def _setup_workspace_dockspace(
    ws_id: int,
    win_w: int,
    win_h: int,
    ui_state: UIState,
) -> None:
    """Create a DockSpace host window bounded cleanly by rail, top bar, and status bar."""
    host_flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_collapse
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_bring_to_front_on_focus
        | imgui.WindowFlags_.no_nav_focus
        | imgui.WindowFlags_.no_docking
    )
    body_w = max(200.0, float(win_w) - RAIL_WIDTH)
    body_h = max(200.0, float(win_h) - TOP_BAR_HEIGHT - STATUS_BAR_HEIGHT)
    imgui.set_next_window_pos((RAIL_WIDTH, TOP_BAR_HEIGHT), imgui.Cond_.always)
    imgui.set_next_window_size((body_w, body_h), imgui.Cond_.always)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (0.0, 0.0))
    imgui.push_style_var(imgui.StyleVar_.window_border_size, 0.0)
    imgui.begin(f"##DockHost_{ws_id}", None, host_flags)
    imgui.pop_style_var(2)

    dockspace_id = imgui.get_id(f"DockSpace_v2_{ws_id}")
    imgui.dock_space(dockspace_id, (0.0, 0.0))

    if ws_id not in ui_state.dock_inited:
        ui_state.dock_inited.add(ws_id)
        db = imgui.internal
        db.dock_builder_remove_node(dockspace_id)
        db.dock_builder_add_node(dockspace_id, imgui.internal.DockNodeFlagsPrivate_.dock_space)
        db.dock_builder_set_node_size(dockspace_id, (body_w, body_h))

        if ws_id == 0:
            _, left_id, rem_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.25)
            _, right_id, center_id = db.dock_builder_split_node_py(rem_id, imgui.Dir.right, 0.28)
            _, r_top_id, r_bot_id = db.dock_builder_split_node_py(right_id, imgui.Dir.up, 0.50)
            db.dock_builder_dock_window("Inspector", left_id)
            db.dock_builder_dock_window("3D Viewport", center_id)
            db.dock_builder_dock_window("Left Fisheye (160°)", r_top_id)
            db.dock_builder_dock_window("Right Fisheye (160°)", r_bot_id)
        elif ws_id == 1:
            _, left_id, right_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.25)
            db.dock_builder_dock_window("Maze & Generator", left_id)
            db.dock_builder_dock_window("2D Maze Canvas", right_id)
        elif ws_id == 2:
            _, left_id, right_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.26)
            db.dock_builder_dock_window("Victim Inspector", left_id)
            db.dock_builder_dock_window("Victim 3D Render", right_id)
        elif ws_id == 3:
            _, left_id, right_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.46)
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
    """Render the redesigned HUD shell across all workspaces."""
    ui_state.tasks.poll_completed()
    ui_state.dataset_explorer._tasks.poll_completed()

    actions = UIActions()
    body_w = max(200.0, float(win_w) - RAIL_WIDTH)
    body_h = max(200.0, float(win_h) - TOP_BAR_HEIGHT - STATUS_BAR_HEIGHT)
    root_p = Path(__file__).resolve().parents[3]

    _draw_left_rail(win_h, ui_state)
    _draw_top_bar(win_w, maze, robot, ui_state)
    _draw_status_bar(win_w, win_h, fps, robot, ui_state)

    if ui_state.active_workspace not in (4, 5, 6):
        _setup_workspace_dockspace(ui_state.active_workspace, win_w, win_h, ui_state)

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
        imgui.set_next_window_pos((RAIL_WIDTH, TOP_BAR_HEIGHT), imgui.Cond_.always)
        imgui.set_next_window_size((body_w, body_h), imgui.Cond_.always)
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
                    if imgui.begin_tab_item(f"{fa6.ICON_FA_VIDEO} C++ Vision Streamer (8090)")[0]:
                        draw_cm5_vision_panel(ui_state.cm5_vision, ui_state.vision.graph, root_p)
                        imgui.end_tab_item()
                    if imgui.begin_tab_item(f"{fa6.ICON_FA_CAMERA} Camera Calibration (8766)")[0]:
                        draw_cm5_tab(ui_state.pi_calib, root_p)
                        imgui.end_tab_item()
                    imgui.end_tab_bar()
        imgui.end()
    elif ui_state.active_workspace == 6:
        draw_eval_workspace(
            int(body_w),
            TOP_BAR_HEIGHT,
            body_h,
            maze,
            ui_state,
            actions,
            root_p,
            left_x=RAIL_WIDTH,
        )

    return actions


__all__ = [
    "RAIL_WIDTH",
    "STATUS_BAR_HEIGHT",
    "TOP_BAR_HEIGHT",
    "_draw_fitted_cam",
    "apply_ui_theme",
    "draw_hud",
    "init_ui_fonts",
]
