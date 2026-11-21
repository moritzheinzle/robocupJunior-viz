"""DaVinci Resolve 3-Studio ImGui HUD: ARENA | PERCEPTION | HARDWARE + Ctrl+K Command Palette."""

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
from .command_palette import draw_command_palette
from .components import badge, bold_font, mono_font, primary_button, section_card, stat_row, toggle_pill
from .panels.dataset_panel import draw_dataset_studio_tabs, load_dataset_async
from .panels.eval_panel import draw_eval_workspace
from .panels.evolve_panel import draw_evolve_workspace
from .panels.maze_panel import draw_maze_workspace
from .panels.sim_panel import draw_fitted_cam as _draw_fitted_cam, draw_sim_workspace
from .panels.victim_panel import draw_victim_workspace
from .panels.vision_ui import draw_vision_tab
from .state import UIActions, UIState, get_dataset_roi_script_options
from .theme import apply_ui_theme, get_palette, init_ui_fonts

TOP_BAR_HEIGHT = 40.0
BOTTOM_BAR_HEIGHT = 42.0


def _studio_index_for_workspace(ws: int) -> int:
    """Map internal active_workspace (0..7) to the 3 DaVinci Resolve Studios."""
    if ws in (0, 1, 6):
        return 0  # ARENA
    if ws in (2, 3, 4, 7):
        return 1  # PERCEPTION
    return 2      # HARDWARE


def _draw_top_bar(
    win_w: int,
    maze: MazeData,
    robot: RobotController,
    ui_state: UIState,
) -> None:
    """Slim 40px contextual top bar adapting to ARENA, PERCEPTION, or HARDWARE."""
    pal = get_palette()
    studio = _studio_index_for_workspace(ui_state.active_workspace)

    flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_scrollbar
        | imgui.WindowFlags_.no_docking
    )
    imgui.set_next_window_pos((0.0, 0.0), imgui.Cond_.always)
    imgui.set_next_window_size((float(win_w), TOP_BAR_HEIGHT), imgui.Cond_.always)
    imgui.push_style_color(imgui.Col_.window_bg, pal.rail_bg)
    imgui.push_style_color(imgui.Col_.border, pal.border)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (14.0, 6.0))
    imgui.push_style_var(imgui.StyleVar_.window_rounding, 0.0)

    if imgui.begin("##TopContextBar", None, flags):
        # Brand mark
        imgui.align_text_to_frame_padding()
        with bold_font():
            imgui.text_colored(pal.accent, fa6.ICON_FA_ROBOT)
            imgui.same_line(spacing=7.0)
            imgui.text_colored(pal.text, "RCJ 2027")

        imgui.same_line(spacing=16.0)

        # Contextual segmented controls per studio
        if studio == 0:  # ARENA
            for mode_idx, (ic, lbl) in enumerate((
                (fa6.ICON_FA_CUBE, "3D View"),
                (fa6.ICON_FA_MAP, "2D Map"),
                (fa6.ICON_FA_TABLE_COLUMNS, "Split 3D+2D"),
            )):
                if mode_idx > 0:
                    imgui.same_line(spacing=5.0)
                active = ui_state.active_workspace == 0 and ui_state.arena_view_mode == mode_idx
                if toggle_pill(lbl, active, icon=ic, height=26.0):
                    ui_state.active_workspace = 0
                    if ui_state.arena_view_mode != mode_idx:
                        ui_state.arena_view_mode = mode_idx
                        ui_state.dock_inited.discard(0)

            imgui.same_line(spacing=14.0)
            if toggle_pill("Fisheye", ui_state.arena_show_fisheye, icon=fa6.ICON_FA_CAMERA, tone="teal", height=26.0, tooltip="Toggle Dual 160° Fisheye Panels"):
                ui_state.arena_show_fisheye = not ui_state.arena_show_fisheye
                ui_state.dock_inited.discard(0)

            imgui.same_line(spacing=6.0)
            if toggle_pill("Benchmark", ui_state.arena_show_benchmark, icon=fa6.ICON_FA_CHART_LINE, tone="info", height=26.0, tooltip="Toggle Bottom Benchmark & Replay Drawer"):
                ui_state.arena_show_benchmark = not ui_state.arena_show_benchmark
                ui_state.dock_inited.discard(0)

        elif studio == 1:  # PERCEPTION
            for st_idx, (ws_target, ic, lbl) in enumerate((
                (3, fa6.ICON_FA_DIAGRAM_PROJECT, "1. Vision Graph"),
                (7, fa6.ICON_FA_DNA, "2. Evolve (GA)"),
                (2, fa6.ICON_FA_CROSSHAIRS, "3. Victim Studio"),
                (4, fa6.ICON_FA_BRAIN, "4. Dataset & CNN"),
            )):
                if st_idx > 0:
                    imgui.same_line(spacing=6.0)
                if toggle_pill(lbl, ui_state.active_workspace == ws_target, icon=ic, height=26.0):
                    ui_state.perception_stage = st_idx
                    ui_state.active_workspace = ws_target

        else:  # HARDWARE
            for hw_idx, (ic, lbl) in enumerate((
                (fa6.ICON_FA_VIDEO, "CM5 Streamer"),
                (fa6.ICON_FA_CAMERA, "Calibration"),
                (fa6.ICON_FA_SATELLITE_DISH, "Live Run API"),
            )):
                if hw_idx > 0:
                    imgui.same_line(spacing=6.0)
                if toggle_pill(lbl, ui_state.hardware_stage == hw_idx, icon=ic, height=26.0):
                    ui_state.hardware_stage = hw_idx

        # Right-aligned badges + Ctrl+K button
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

        cmd_w = 112.0
        pills_w = sum(imgui.calc_text_size(f"{ic} {txt}" if ic else txt).x + 22.0 for txt, _, ic in right_pills)
        total_right = pills_w + cmd_w + 18.0
        target_x = max(imgui.get_cursor_pos_x() + 16.0, float(win_w) - total_right - 14.0)
        imgui.same_line()
        imgui.set_cursor_pos_x(target_x)

        for idx, (txt, tone, ic) in enumerate(right_pills):
            if idx > 0:
                imgui.same_line(spacing=6.0)
            badge(txt, tone=tone, icon=ic)

        imgui.same_line(spacing=10.0)
        if toggle_pill("Ctrl+K", ui_state.cmd_palette_open, icon=fa6.ICON_FA_MAGNIFYING_GLASS, tone="accent", height=26.0, tooltip="Open Command Palette (Ctrl+K)"):
            ui_state.cmd_palette_open = not ui_state.cmd_palette_open
            ui_state.cmd_palette_query = ""
            ui_state.cmd_palette_idx = 0
            ui_state.cmd_palette_just_opened = True

    imgui.end()
    imgui.pop_style_var(2)
    imgui.pop_style_color(2)


def _draw_bottom_studio_bar(
    win_w: int,
    win_h: int,
    fps: float,
    robot: RobotController,
    ui_state: UIState,
) -> None:
    """DaVinci Resolve style 42px bottom bar: Telemetry (L) | ARENA PERCEPTION HARDWARE (C) | Utils+FPS (R)."""
    pal = get_palette()
    studio = _studio_index_for_workspace(ui_state.active_workspace)

    flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_scrollbar
        | imgui.WindowFlags_.no_docking
    )
    imgui.set_next_window_pos((0.0, float(win_h) - BOTTOM_BAR_HEIGHT), imgui.Cond_.always)
    imgui.set_next_window_size((float(win_w), BOTTOM_BAR_HEIGHT), imgui.Cond_.always)
    imgui.push_style_color(imgui.Col_.window_bg, pal.rail_bg)
    imgui.push_style_color(imgui.Col_.border, pal.border)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (14.0, 6.0))
    imgui.push_style_var(imgui.StyleVar_.window_rounding, 0.0)

    if imgui.begin("##BottomStudioBar", None, flags):
        mstats = robot.map_stats()
        imgui.align_text_to_frame_padding()
        with mono_font():
            imgui.text_colored(pal.teal if robot.auto_explore else pal.text_muted, f"{fa6.ICON_FA_COMPASS} {robot.nav_state}")
            imgui.same_line(spacing=12.0)
            imgui.text_colored(pal.text_muted, f"{fa6.ICON_FA_MAP_PIN} {mstats['coverage_pct']:.0f}%")
            imgui.same_line(spacing=12.0)
            imgui.text_colored(pal.text_muted, f"{fa6.ICON_FA_USER_INJURED} {mstats['mapped_victims']}")
            if ui_state.tasks.has_running() or ui_state.dataset_explorer._tasks.has_running():
                imgui.same_line(spacing=14.0)
                imgui.text_colored(pal.info, f"{fa6.ICON_FA_SPINNER} Working...")
            elif ui_state.dataset_exporting:
                imgui.same_line(spacing=14.0)
                imgui.text_colored(pal.info, f"{fa6.ICON_FA_DOWNLOAD} {ui_state.dataset_progress_text}")

        # Centered DaVinci Resolve 3-Studio Pill Switcher
        studios = (
            (0, fa6.ICON_FA_CUBE, "ARENA"),
            (1, fa6.ICON_FA_EYE, "PERCEPTION"),
            (2, fa6.ICON_FA_MICROCHIP, "HARDWARE"),
        )
        switcher_w = 345.0
        center_x = max(imgui.get_cursor_pos_x() + 14.0, (float(win_w) - switcher_w) * 0.5)
        imgui.same_line()
        imgui.set_cursor_pos_x(center_x)

        for idx, ic, label in studios:
            if idx > 0:
                imgui.same_line(spacing=6.0)
            if toggle_pill(label, studio == idx, icon=ic, tone="accent", height=28.0):
                if idx == 0:
                    ui_state.active_workspace = 0
                elif idx == 1:
                    ws_map = (3, 7, 2, 4)
                    ui_state.active_workspace = ws_map[max(0, min(3, ui_state.perception_stage))]
                else:
                    ui_state.active_workspace = 5

        # Right-aligned Theme + Reset Layout + FPS
        fps_str = f"{fps:4.0f} FPS"
        right_block_w = 152.0
        imgui.same_line()
        imgui.set_cursor_pos_x(max(imgui.get_cursor_pos_x() + 14.0, float(win_w) - right_block_w - 14.0))

        theme_ic = fa6.ICON_FA_SUN if ui_state.dark_theme else fa6.ICON_FA_MOON
        if toggle_pill("", False, icon=theme_ic, height=26.0, tooltip="Toggle Dark / Light Theme"):
            ui_state.dark_theme = not ui_state.dark_theme
            apply_ui_theme(ui_state.dark_theme)

        imgui.same_line(spacing=6.0)
        if toggle_pill("", False, icon=fa6.ICON_FA_TABLE_COLUMNS, height=26.0, tooltip="Reset Workspace Layout"):
            ui_state.dock_inited.discard(ui_state.active_workspace)

        imgui.same_line(spacing=12.0)
        with mono_font():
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
    """Create full-width DockSpace between the slim Top Bar and DaVinci Resolve Bottom Bar."""
    host_flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_collapse
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_bring_to_front_on_focus
        | imgui.WindowFlags_.no_nav_focus
        | imgui.WindowFlags_.no_docking
    )
    body_w = max(200.0, float(win_w))
    body_h = max(200.0, float(win_h) - TOP_BAR_HEIGHT - BOTTOM_BAR_HEIGHT)
    imgui.set_next_window_pos((0.0, TOP_BAR_HEIGHT), imgui.Cond_.always)
    imgui.set_next_window_size((body_w, body_h), imgui.Cond_.always)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (0.0, 0.0))
    imgui.push_style_var(imgui.StyleVar_.window_border_size, 0.0)
    imgui.begin(f"##DockHost_v3_{ws_id}", None, host_flags)
    imgui.pop_style_var(2)

    dockspace_id = imgui.get_id(f"DockSpace_v3_{ws_id}")
    imgui.dock_space(dockspace_id, (0.0, 0.0))

    if ws_id not in ui_state.dock_inited:
        ui_state.dock_inited.add(ws_id)
        db = imgui.internal
        db.dock_builder_remove_node(dockspace_id)
        db.dock_builder_add_node(dockspace_id, imgui.internal.DockNodeFlagsPrivate_.dock_space)
        db.dock_builder_set_node_size(dockspace_id, (body_w, body_h))

        if ws_id == 0:
            root_id = dockspace_id
            if ui_state.arena_show_benchmark:
                _, bot_id, root_id = db.dock_builder_split_node_py(root_id, imgui.Dir.down, 0.30)
                db.dock_builder_dock_window("Benchmark & Eval", bot_id)

            _, insp_id, main_id = db.dock_builder_split_node_py(root_id, imgui.Dir.right, 0.24)
            db.dock_builder_dock_window("Inspector", insp_id)

            if ui_state.arena_show_fisheye:
                _, fish_id, center_id = db.dock_builder_split_node_py(main_id, imgui.Dir.right, 0.27)
                _, f_top, f_bot = db.dock_builder_split_node_py(fish_id, imgui.Dir.up, 0.50)
                db.dock_builder_dock_window("Left Fisheye (160°)", f_top)
                db.dock_builder_dock_window("Right Fisheye (160°)", f_bot)
            else:
                center_id = main_id

            if ui_state.arena_view_mode == 2:  # Split 3D + 2D
                _, left_vp, right_vp = db.dock_builder_split_node_py(center_id, imgui.Dir.left, 0.56)
                db.dock_builder_dock_window("3D Viewport", left_vp)
                db.dock_builder_dock_window("2D Maze Canvas", right_vp)
            elif ui_state.arena_view_mode == 1:  # 2D Map
                db.dock_builder_dock_window("2D Maze Canvas", center_id)
            else:  # 3D View
                db.dock_builder_dock_window("3D Viewport", center_id)

        elif ws_id == 1:
            _, left_id, right_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.25)
            db.dock_builder_dock_window("Maze & Generator", left_id)
            db.dock_builder_dock_window("2D Maze Canvas", right_id)
        elif ws_id == 2:
            _, left_id, right_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.26)
            db.dock_builder_dock_window("Victim Inspector", left_id)
            db.dock_builder_dock_window("Victim 3D Render", right_id)
        elif ws_id == 3:
            _, left_id, right_id = db.dock_builder_split_node_py(dockspace_id, imgui.Dir.left, 0.45)
            db.dock_builder_dock_window("Vision Cameras", left_id)
            db.dock_builder_dock_window("Vision Node Graph", right_id)

        db.dock_builder_finish(dockspace_id)

    imgui.end()


def _draw_hardware_workspace(
    win_w: int,
    body_h: float,
    ui_state: UIState,
    root_p: Path,
) -> None:
    """Render HARDWARE Studio (CM5 Vision Streamer, Camera Calibration, Live Run API)."""
    pal = get_palette()
    imgui.set_next_window_pos((0.0, TOP_BAR_HEIGHT), imgui.Cond_.always)
    imgui.set_next_window_size((float(win_w), body_h), imgui.Cond_.always)
    wflags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_collapse
        | imgui.WindowFlags_.no_bring_to_front_on_focus
        | imgui.WindowFlags_.no_docking
    )
    if imgui.begin("##WorkspaceHardware", None, wflags):
        if ui_state.hardware_stage == 0:
            draw_cm5_vision_panel(ui_state.cm5_vision, ui_state.vision.graph, root_p)
        elif ui_state.hardware_stage == 1:
            draw_cm5_tab(ui_state.pi_calib, root_p)
        else:
            srv = ui_state.live_server
            with section_card("Live Run HTTP API Server", fa6.ICON_FA_SATELLITE_DISH, id_suffix="hw_api"):
                if srv.running:
                    badge(f"Listening on http://{srv.host}:{srv.port}", tone="ok", icon=fa6.ICON_FA_CIRCLE_CHECK)
                    imgui.spacing()
                    if primary_button("Stop Live API Server", fa6.ICON_FA_STOP, width=260.0, tone="err"):
                        srv.stop()
                else:
                    badge("Server Offline", tone="neutral")
                    imgui.spacing()
                    if primary_button("Start Live API Server (Port 8765)", fa6.ICON_FA_PLAY, width=280.0):
                        srv.start()
                with srv.state.lock:
                    pkts = srv.state.packet_count
                    tiles_n = len(srv.state.discovered_tiles)
                    has_l = srv.state.left_cam_bgr is not None
                    has_r = srv.state.right_cam_bgr is not None
                imgui.spacing()
                stat_row([
                    ("Packets", str(pkts), "info"),
                    ("Discovered Tiles", str(tiles_n), "teal"),
                    ("External Cams", f"{'L' if has_l else '-'} / {'R' if has_r else '-'}", "ok" if (has_l or has_r) else "neutral"),
                ])
                with mono_font():
                    imgui.text_colored(pal.text_muted, "Endpoints: POST /api/run/pose  |  /api/run/tiles  |  /api/run/cam/{left|right}")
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
    """Render the 3-Studio DaVinci Resolve ImGui HUD across all workspaces."""
    ui_state.tasks.poll_completed()
    ui_state.dataset_explorer._tasks.poll_completed()

    actions = UIActions()
    body_h = max(200.0, float(win_h) - TOP_BAR_HEIGHT - BOTTOM_BAR_HEIGHT)
    root_p = Path(__file__).resolve().parents[3]

    _draw_top_bar(win_w, maze, robot, ui_state)
    _draw_bottom_studio_bar(win_w, win_h, fps, robot, ui_state)

    if ui_state.active_workspace not in (4, 5, 6, 7):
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
    elif ui_state.active_workspace == 4:
        imgui.set_next_window_pos((0.0, TOP_BAR_HEIGHT), imgui.Cond_.always)
        imgui.set_next_window_size((float(win_w), body_h), imgui.Cond_.always)
        wflags = (
            imgui.WindowFlags_.no_title_bar
            | imgui.WindowFlags_.no_resize
            | imgui.WindowFlags_.no_move
            | imgui.WindowFlags_.no_collapse
            | imgui.WindowFlags_.no_bring_to_front_on_focus
            | imgui.WindowFlags_.no_docking
        )
        if imgui.begin("##WorkspaceDataset", None, wflags):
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
        imgui.end()
    elif ui_state.active_workspace == 5:
        _draw_hardware_workspace(win_w, body_h, ui_state, root_p)
    elif ui_state.active_workspace == 6:
        draw_eval_workspace(win_w, TOP_BAR_HEIGHT, body_h, maze, ui_state, actions, root_p, left_x=0.0)
    elif ui_state.active_workspace == 7:
        draw_evolve_workspace(win_w, TOP_BAR_HEIGHT, body_h, ui_state, root_p, left_x=0.0)

    # Global Ctrl+K Command Palette
    draw_command_palette(win_w, win_h, maze, robot, ui_state, actions)
    return actions


__all__ = [
    "BOTTOM_BAR_HEIGHT",
    "TOP_BAR_HEIGHT",
    "_draw_fitted_cam",
    "_draw_top_bar",
    "_setup_workspace_dockspace",
    "apply_ui_theme",
    "draw_hud",
    "init_ui_fonts",
]
