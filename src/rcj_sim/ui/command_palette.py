"""Global Ctrl+K fuzzy Command Palette modal for Dear ImGui."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from imgui_bundle import icons_fontawesome_6 as fa6
from imgui_bundle import imgui

from ..maze_schema import MazeData
from ..robot_controller import RobotController
from .theme import apply_ui_theme, get_palette

if TYPE_CHECKING:
    from .state import UIActions, UIState


@dataclass
class ImGuiCommand:
    title: str
    category: str
    icon: str
    shortcut: str
    action: Callable[[], None]


def _build_commands(
    maze: MazeData,
    robot: RobotController,
    ui_state: UIState,
    actions: UIActions,
) -> list[ImGuiCommand]:
    def _set_arena_mode(mode: int) -> None:
        ui_state.active_workspace = 0
        if ui_state.arena_view_mode != mode:
            ui_state.arena_view_mode = mode
            ui_state.dock_inited.discard(0)

    def _toggle_fisheye() -> None:
        ui_state.active_workspace = 0
        ui_state.arena_show_fisheye = not ui_state.arena_show_fisheye
        ui_state.dock_inited.discard(0)

    def _toggle_benchmark() -> None:
        ui_state.active_workspace = 0
        ui_state.arena_show_benchmark = not ui_state.arena_show_benchmark
        ui_state.dock_inited.discard(0)

    def _toggle_theme() -> None:
        ui_state.dark_theme = not ui_state.dark_theme
        apply_ui_theme(ui_state.dark_theme)

    cmds: list[ImGuiCommand] = [
        ImGuiCommand("Switch to ARENA Studio", "Studio", fa6.ICON_FA_CUBE, "1", lambda: setattr(ui_state, "active_workspace", 0)),
        ImGuiCommand("Switch to PERCEPTION — Vision Node Graph", "Studio", fa6.ICON_FA_DIAGRAM_PROJECT, "2", lambda: (setattr(ui_state, "perception_stage", 0), setattr(ui_state, "active_workspace", 3))),
        ImGuiCommand("Switch to PERCEPTION — Evolve (Genetic Algorithm)", "Studio", fa6.ICON_FA_DNA, "", lambda: (setattr(ui_state, "perception_stage", 1), setattr(ui_state, "active_workspace", 7))),
        ImGuiCommand("Switch to PERCEPTION — Victim Studio", "Studio", fa6.ICON_FA_CROSSHAIRS, "", lambda: (setattr(ui_state, "perception_stage", 2), setattr(ui_state, "active_workspace", 2))),
        ImGuiCommand("Switch to PERCEPTION — Dataset & CNN", "Studio", fa6.ICON_FA_BRAIN, "", lambda: (setattr(ui_state, "perception_stage", 3), setattr(ui_state, "active_workspace", 4))),
        ImGuiCommand("Switch to HARDWARE Studio (CM5 & API)", "Studio", fa6.ICON_FA_MICROCHIP, "3", lambda: setattr(ui_state, "active_workspace", 5)),
        ImGuiCommand("Arena: 3D View Only", "View", fa6.ICON_FA_CUBE, "", lambda: _set_arena_mode(0)),
        ImGuiCommand("Arena: 2D Maze Editor Only", "View", fa6.ICON_FA_MAP, "", lambda: _set_arena_mode(1)),
        ImGuiCommand("Arena: Split 3D + 2D (Live Sync)", "View", fa6.ICON_FA_TABLE_COLUMNS, "", lambda: _set_arena_mode(2)),
        ImGuiCommand("Arena: Toggle Dual Fisheye Cams", "View", fa6.ICON_FA_CAMERA, "", _toggle_fisheye),
        ImGuiCommand("Arena: Toggle Benchmark / Eval Drawer", "Eval", fa6.ICON_FA_CHART_LINE, "", _toggle_benchmark),
        ImGuiCommand("Toggle Auto-Explore Drive", "Robot", fa6.ICON_FA_PLAY, "Space", lambda: setattr(robot, "auto_explore", not robot.auto_explore)),
        ImGuiCommand("Reset Robot to Spawn", "Robot", fa6.ICON_FA_ROTATE_LEFT, "", robot.reset_to_spawn),
        ImGuiCommand("Toggle Victim Stand & Blink", "Robot", fa6.ICON_FA_BOLT, "", lambda: setattr(robot.victim_signal.cfg, "enabled", not robot.victim_signal.cfg.enabled)),
        ImGuiCommand("Toggle Follow Robot Camera", "Camera", fa6.ICON_FA_CROSSHAIRS, "", lambda: setattr(ui_state, "follow_robot", not ui_state.follow_robot)),
        ImGuiCommand("Center 3D Camera on Maze", "Camera", fa6.ICON_FA_EXPAND, "", lambda: (setattr(ui_state, "follow_robot", False), setattr(actions, "center_camera", True))),
        ImGuiCommand("Capture Random Victim View", "Perception", fa6.ICON_FA_CAMERA_RETRO, "N", lambda: setattr(actions, "capture_victim_view", True)),
        ImGuiCommand("Toggle Dark / Light Theme", "Theme", fa6.ICON_FA_CIRCLE_HALF_STROKE, "", _toggle_theme),
        ImGuiCommand("Reset Current Workspace Layout", "Layout", fa6.ICON_FA_TABLE_COLUMNS, "", lambda: ui_state.dock_inited.discard(ui_state.active_workspace)),
    ]

    for mpath in ui_state.available_mazes:
        cmds.append(
            ImGuiCommand(
                f"Load Maze: {mpath}",
                "Maze",
                fa6.ICON_FA_FOLDER_OPEN,
                "",
                lambda p=mpath: setattr(actions, "maze_to_load", p),
            )
        )
    return cmds


def draw_command_palette(
    win_w: int,
    win_h: int,
    maze: MazeData,
    robot: RobotController,
    ui_state: UIState,
    actions: UIActions,
) -> None:
    """Handle Ctrl+K shortcut and render the floating fuzzy Command Palette modal."""
    io = imgui.get_io()
    if io.key_ctrl and imgui.is_key_pressed(imgui.Key.k, False):
        ui_state.cmd_palette_open = not ui_state.cmd_palette_open
        ui_state.cmd_palette_query = ""
        ui_state.cmd_palette_idx = 0
        ui_state.cmd_palette_just_opened = True

    if not ui_state.cmd_palette_open:
        return

    if imgui.is_key_pressed(imgui.Key.escape, False):
        ui_state.cmd_palette_open = False
        return

    pal = get_palette()
    w = min(540.0, max(320.0, float(win_w) - 40.0))
    h = min(400.0, max(240.0, float(win_h) - 120.0))
    px = (float(win_w) - w) * 0.5
    py = max(56.0, float(win_h) * 0.14)

    flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_docking
        | imgui.WindowFlags_.no_saved_settings
    )
    imgui.set_next_window_pos((px, py), imgui.Cond_.always)
    imgui.set_next_window_size((w, h), imgui.Cond_.always)
    imgui.push_style_color(imgui.Col_.window_bg, pal.card_bg)
    imgui.push_style_color(imgui.Col_.border, pal.accent)
    imgui.push_style_var(imgui.StyleVar_.window_rounding, 12.0)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (14.0, 12.0))
    imgui.push_style_var(imgui.StyleVar_.window_border_size, 1.5)

    if imgui.begin("##CommandPaletteModal", None, flags):
        if ui_state.cmd_palette_just_opened:
            imgui.set_keyboard_focus_here()
            ui_state.cmd_palette_just_opened = False

        imgui.set_next_item_width(-1.0)
        chg, new_q = imgui.input_text_with_hint(
            "##CmdPaletteInput",
            f"{fa6.ICON_FA_MAGNIFYING_GLASS}  Type a command, studio, view, or maze...",
            ui_state.cmd_palette_query,
        )
        if chg:
            ui_state.cmd_palette_query = new_q
            ui_state.cmd_palette_idx = 0

        cmds = _build_commands(maze, robot, ui_state, actions)
        q = ui_state.cmd_palette_query.strip().lower()
        tokens = q.split() if q else []
        filtered = [
            c for c in cmds
            if not tokens or all(tok in f"{c.category} {c.title} {c.shortcut}".lower() for tok in tokens)
        ]

        if filtered:
            if imgui.is_key_pressed(imgui.Key.down_arrow, True):
                ui_state.cmd_palette_idx = min(len(filtered) - 1, ui_state.cmd_palette_idx + 1)
            if imgui.is_key_pressed(imgui.Key.up_arrow, True):
                ui_state.cmd_palette_idx = max(0, ui_state.cmd_palette_idx - 1)
            ui_state.cmd_palette_idx = max(0, min(ui_state.cmd_palette_idx, len(filtered) - 1))

            if imgui.is_key_pressed(imgui.Key.enter, False) or imgui.is_key_pressed(imgui.Key.keypad_enter, False):
                chosen = filtered[ui_state.cmd_palette_idx]
                ui_state.cmd_palette_open = False
                chosen.action()

        imgui.separator()
        list_h = max(80.0, imgui.get_content_region_avail().y - 24.0)
        if imgui.begin_child("##CmdPaletteList", (0.0, list_h), False):
            for idx, cmd in enumerate(filtered):
                sel = idx == ui_state.cmd_palette_idx
                lbl = f"{cmd.icon}  [{cmd.category}]  {cmd.title}"
                if cmd.shortcut:
                    lbl += f"   ({cmd.shortcut})"
                clicked, _ = imgui.selectable(f"{lbl}##cmd_{idx}", sel)
                if clicked:
                    ui_state.cmd_palette_open = False
                    cmd.action()
            if not filtered:
                imgui.text_colored(pal.text_muted, "No matching commands.")
        imgui.end_child()

        imgui.text_colored(pal.text_muted, "Enter to run  •  Up/Down to select  •  Esc to close")

        # Click outside closes palette
        if imgui.is_mouse_clicked(0) and not imgui.is_window_hovered(imgui.HoveredFlags_.root_and_child_windows):
            ui_state.cmd_palette_open = False

    imgui.end()
    imgui.pop_style_var(3)
    imgui.pop_style_color(2)
