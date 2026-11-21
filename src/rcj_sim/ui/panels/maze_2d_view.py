"""Clean, high-contrast 2D top-down RCJMaze 2027.1 viewer, editor & reusable eval map helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from imgui_bundle import imgui

from ...maze_generator import _COGNITIVE_RING_PRESETS
from ...maze_schema import CardinalDir, MazeData, SmileyStyle, VictimSpec

_SURFACE_COLORS = {
    "white": imgui.IM_COL32(238, 240, 244, 255),
    "silver": imgui.IM_COL32(178, 192, 208, 255),
    "blue": imgui.IM_COL32(58, 126, 222, 255),
    "red": imgui.IM_COL32(212, 62, 62, 255),
    "black": imgui.IM_COL32(26, 28, 34, 255),
    "ramp": imgui.IM_COL32(188, 208, 176, 255),
}

_OPPOSITE: dict[CardinalDir, CardinalDir] = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}
_DELTA: dict[CardinalDir, tuple[int, int]] = {
    "north": (0, -1),
    "east": (1, 0),
    "south": (0, 1),
    "west": (-1, 0),
}


@dataclass
class Editor2DState:
    tool_mode: int = 1        # 0=Inspect, 1=Toggle Wall, 2=Paint Tile, 3=Victim, 4=Set Start
    paint_surface: str = "white"
    victim_preset: int = 0    # 0=Smiley Happy, 1=Smiley Sad, 2=Cog Harmed, 3=Cog Stable, 4=Fake
    auto_sync_3d: bool = True
    layer_filter: int = 0     # 0=Floor 0, 1=Floor 1, ..., -1=All
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    custom_cog_count: int = 5
    custom_cog_rings: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])  # 0=K,1=R,2=Y,3=G,4=B


def draw_tile_walls_2d(
    dl: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    walls: Any,
    color_u32: int,
    thickness: float = 1.0,
    inset: float = 0.0,
) -> None:
    """Reusable helper to draw N/S/W/E walls for a single tile cell."""
    has_n = walls.get("north") if isinstance(walls, dict) else ("north" in walls)
    has_s = walls.get("south") if isinstance(walls, dict) else ("south" in walls)
    has_w = walls.get("west") if isinstance(walls, dict) else ("west" in walls)
    has_e = walls.get("east") if isinstance(walls, dict) else ("east" in walls)
    if has_n:
        dl.add_line((x0 + inset, y0 + inset), (x1 - inset, y0 + inset), color_u32, thickness)
    if has_s:
        dl.add_line((x0 + inset, y1 - inset), (x1 - inset, y1 - inset), color_u32, thickness)
    if has_w:
        dl.add_line((x0 + inset, y0 + inset), (x0 + inset, y1 - inset), color_u32, thickness)
    if has_e:
        dl.add_line((x1 - inset, y0 + inset), (x1 - inset, y1 - inset), color_u32, thickness)


def draw_eval_maze_map(
    maze: MazeData,
    visited_tiles: set[tuple[int, int, int]],
    discovered_walls: dict[tuple[int, int, int], Any],
    mapped_victims: list[dict[str, Any]],
    selected_tile: tuple[int, int, int] | None,
    live_robot_pos: tuple[float, float] | None = None,
) -> tuple[int, int, int] | None:
    """Draw a compact top-down SLAM evaluation map reusing 2D maze wall primitives.

    Returns the newly clicked tile `(col, row, 0)` if the user clicked on the map, else `selected_tile`.
    """
    canvas_sz = imgui.get_content_region_avail()
    side_px = max(120.0, min(canvas_sz.x - 12.0, canvas_sz.y - 38.0))
    cell_px = side_px / max(1, max(maze.cols, maze.rows))
    p0 = imgui.get_cursor_screen_pos()
    dl = imgui.get_window_draw_list()

    vis_bg = imgui.get_color_u32((0.18, 0.46, 0.30, 0.72))
    unvis_bg = imgui.get_color_u32((0.16, 0.16, 0.18, 0.55))
    sel_col = imgui.get_color_u32((1.0, 0.90, 0.25, 1.0))
    gt_col = imgui.get_color_u32((0.45, 0.45, 0.48, 0.45))
    dw_col = imgui.get_color_u32((0.15, 0.85, 0.95, 0.95))

    for (mc, mr, me), tile in maze.tiles.items():
        if me != 0:
            continue
        x0, y0 = p0.x + mc * cell_px, p0.y + mr * cell_px
        x1, y1 = x0 + cell_px, y0 + cell_px
        dl.add_rect_filled((x0 + 1, y0 + 1), (x1 - 1, y1 - 1), vis_bg if (mc, mr, me) in visited_tiles else unvis_bg)
        if selected_tile == (mc, mr, me):
            dl.add_rect((x0 + 1, y0 + 1), (x1 - 1, y1 - 1), sel_col, rounding=0.0, thickness=2.0)
        draw_tile_walls_2d(dl, x0, y0, x1, y1, tile.walls, gt_col, thickness=1.0, inset=0.0)
        dw = discovered_walls.get((mc, mr, me))
        if dw:
            draw_tile_walls_2d(dl, x0, y0, x1, y1, dw, dw_col, thickness=2.5, inset=1.0)

    gv_col = imgui.get_color_u32((1.0, 0.85, 0.1, 1.0))
    for gv in maze.victims:
        gx = p0.x + (gv.col + 0.5) * cell_px
        gy = p0.y + (gv.row + 0.5) * cell_px
        dl.add_rect((gx - 5, gy - 5), (gx + 5, gy + 5), gv_col, rounding=0.0, thickness=2.0)

    mv_col = imgui.get_color_u32((0.95, 0.25, 0.75, 1.0))
    for mv in mapped_victims:
        mx = p0.x + (mv["col"] + 0.5) * cell_px
        my = p0.y + (mv["row"] + 0.5) * cell_px
        dl.add_circle_filled((mx, my), 4.0, mv_col)

    if live_robot_pos is not None:
        s_t = max(maze.settings.tile_size_m, 1e-4)
        dl.add_circle_filled(
            (p0.x + (live_robot_pos[0] / s_t) * cell_px, p0.y + (live_robot_pos[1] / s_t) * cell_px),
            5.0,
            imgui.get_color_u32((1.0, 0.9, 0.15, 1.0)),
        )

    imgui.invisible_button("##EvalMapCanvas", (side_px, side_px))
    if imgui.is_item_hovered() and imgui.is_mouse_clicked(0):
        mpos = imgui.get_mouse_pos()
        tc = max(0, min(maze.cols - 1, int((mpos.x - p0.x) / max(cell_px, 1e-3))))
        tr = max(0, min(maze.rows - 1, int((mpos.y - p0.y) / max(cell_px, 1e-3))))
        return (tc, tr, 0)
    return selected_tile


def _draw_legend_bar(maze: MazeData, editor: Editor2DState) -> None:
    if maze.max_level > 0:
        layer_labels = [f"Floor {i}" for i in range(maze.max_level + 1)] + ["All Layers"]
        cur_idx = editor.layer_filter if 0 <= editor.layer_filter <= maze.max_level else len(layer_labels) - 1
        imgui.set_next_item_width(115.0)
        changed, new_idx = imgui.combo("##LayerSel", cur_idx, layer_labels)
        if changed:
            editor.layer_filter = new_idx if new_idx <= maze.max_level else -1
        imgui.same_line()

    if imgui.button("Reset View"):
        editor.zoom = 1.0
        editor.pan_x = 0.0
        editor.pan_y = 0.0
    imgui.same_line()
    imgui.text_disabled(f"{editor.zoom:.1f}x")

    swatches = [
        ("Std", (0.93, 0.94, 0.96, 1.0)),
        ("CP", (0.70, 0.75, 0.82, 1.0)),
        ("5s", (0.23, 0.49, 0.87, 1.0)),
        ("Gate", (0.83, 0.24, 0.24, 1.0)),
        ("Trap", (0.12, 0.13, 0.16, 1.0)),
        ("Ramp", (0.74, 0.82, 0.69, 1.0)),
        ("Smiley", (0.98, 0.84, 0.18, 1.0)),
        ("Cog", (0.18, 0.68, 0.40, 1.0)),
        ("Fake", (0.92, 0.43, 0.12, 1.0)),
    ]
    for idx, (lbl, col) in enumerate(swatches):
        imgui.same_line(spacing=12.0 if idx == 0 else 7.0)
        imgui.color_button(f"##lg_{idx}", col, imgui.ColorEditFlags_.no_tooltip, (11, 11))
        imgui.same_line(spacing=3.0)
        imgui.text_disabled(lbl)


def draw_2d_maze_canvas(
    maze: MazeData,
    robot_x: float,
    robot_z: float,
    robot_yaw: float,
    editor: Editor2DState,
    slam_robot: Any = None,
) -> bool:
    """Render the clean interactive 2D maze canvas (no cluttered text on tiles)."""
    edited = False
    if editor.layer_filter > maze.max_level:
        editor.layer_filter = 0

    _draw_legend_bar(maze, editor)
    imgui.separator()

    dl = imgui.get_window_draw_list()
    avail = imgui.get_content_region_avail()
    origin = imgui.get_cursor_screen_pos()

    pad = 36.0
    usable_w = max(120.0, avail.x - pad * 2.0)
    usable_h = max(120.0, avail.y - pad * 2.0)
    base_cell_px = min(usable_w / max(maze.cols, 1), usable_h / max(maze.rows, 1))
    cell_px = base_cell_px * editor.zoom
    grid_w = cell_px * maze.cols
    grid_h = cell_px * maze.rows
    ox = origin.x + (avail.x - grid_w) * 0.5 + editor.pan_x
    oy = origin.y + (avail.y - grid_h) * 0.5 + editor.pan_y

    dl.push_clip_rect(origin, (origin.x + avail.x, origin.y + avail.y), True)

    imgui.invisible_button("##maze2d_canvas", (max(avail.x, 10.0), max(avail.y, 10.0)))
    hovered = imgui.is_item_hovered()
    io = imgui.get_io()
    mx, my = io.mouse_pos.x, io.mouse_pos.y

    if hovered:
        if abs(io.mouse_wheel) > 1e-4:
            editor.zoom = max(0.55, min(2.8, editor.zoom * (1.1 ** io.mouse_wheel)))
        if imgui.is_mouse_dragging(2):
            editor.pan_x += io.mouse_delta.x
            editor.pan_y += io.mouse_delta.y

    # Grid coordinate axis labels
    axis_col = imgui.IM_COL32(150, 160, 175, 190)
    for c in range(maze.cols):
        dl.add_text((ox + (c + 0.44) * cell_px, oy - 18.0), axis_col, str(c))
    for r in range(maze.rows):
        dl.add_text((ox - 18.0, oy + (r + 0.38) * cell_px), axis_col, str(r))

    visible_tiles = [
        t for t in sorted(maze.tiles.values(), key=lambda t: (t.elevation_level, t.floor == "ramp"))
        if editor.layer_filter == -1 or t.elevation_level == editor.layer_filter
    ]

    # 1. Draw tiles (pure color + clean minimal icons, zero text clutter)
    grid_line_col = imgui.IM_COL32(180, 186, 196, 140)
    for tile in visible_tiles:
        x0 = ox + tile.col * cell_px
        y0 = oy + tile.row * cell_px
        x1 = x0 + cell_px
        y1 = y0 + cell_px
        col_u32 = _SURFACE_COLORS.get(tile.floor, _SURFACE_COLORS["white"])
        dl.add_rect_filled((x0 + 1.0, y0 + 1.0), (x1 - 1.0, y1 - 1.0), col_u32)
        dl.add_rect((x0, y0), (x1, y1), grid_line_col, rounding=0.0, thickness=1.0)

        if tile.hazard_zone:
            dl.add_rect(
                (x0 + 3.5, y0 + 3.5),
                (x1 - 3.5, y1 - 3.5),
                imgui.IM_COL32(220, 60, 60, 180),
                rounding=2.0,
                thickness=2.0,
            )

        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        if tile.floor == "ramp" and tile.ramp_direction is not None:
            r = cell_px * 0.24
            dx, dy = _DELTA[tile.ramp_direction]
            dl.add_line((cx - dx * r, cy - dy * r), (cx + dx * r, cy + dy * r), imgui.IM_COL32(35, 100, 45, 240), 3.0)
            dl.add_circle_filled((cx + dx * r, cy + dy * r), 4.5, imgui.IM_COL32(35, 150, 45, 255))

        if tile.debris:
            for dx_o, dy_o in ((-0.18, 0.18), (0.18, 0.20), (0.04, -0.20)):
                dl.add_circle_filled((cx + dx_o * cell_px, cy + dy_o * cell_px), 2.5, imgui.IM_COL32(125, 88, 52, 220))

        if tile.speed_bump is not None:
            if tile.speed_bump.orientation == "N-S":
                dl.add_rect_filled((cx - 3, y0 + 6), (cx + 3, y1 - 6), imgui.IM_COL32(210, 150, 35, 235), 2.0)
            else:
                dl.add_rect_filled((x0 + 6, cy - 3), (x1 - 6, cy + 3), imgui.IM_COL32(210, 150, 35, 235), 2.0)

        for ob in tile.obstacles:
            obx = x0 + ob.pos_xy[0] * cell_px
            oby = y0 + ob.pos_xy[1] * cell_px
            dl.add_circle_filled((obx, oby), max(5.0, cell_px * 0.12), imgui.IM_COL32(85, 92, 105, 255))
            dl.add_circle((obx, oby), max(5.0, cell_px * 0.12), imgui.IM_COL32(25, 28, 32, 255), 0, 1.5)

    # Start tile ring (Floor 0)
    if editor.layer_filter in (-1, 0):
        sx0 = ox + maze.spawn.col * cell_px + cell_px * 0.5
        sy0 = oy + maze.spawn.row * cell_px + cell_px * 0.5
        dl.add_circle((sx0, sy0), cell_px * 0.20, imgui.IM_COL32(35, 175, 80, 235), 0, 2.5)

    # 2. Draw high-contrast solid walls & 2020 corner posts
    wall_thick = max(5.5, cell_px * 0.105)
    wall_outer = imgui.IM_COL32(20, 24, 32, 255)
    wall_inner = imgui.IM_COL32(85, 96, 112, 255)
    post_col = imgui.IM_COL32(165, 175, 190, 255)
    post_r = max(3.5, wall_thick * 0.62)

    for tile in visible_tiles:
        x0 = ox + tile.col * cell_px
        y0 = oy + tile.row * cell_px
        x1 = x0 + cell_px
        y1 = y0 + cell_px
        draw_tile_walls_2d(dl, x0, y0, x1, y1, tile.walls, wall_outer, thickness=wall_thick)
        draw_tile_walls_2d(dl, x0, y0, x1, y1, tile.walls, wall_inner, thickness=max(1.5, wall_thick * 0.28))
        for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            dl.add_rect_filled((px - post_r, py - post_r), (px + post_r, py + post_r), post_col)
            dl.add_rect((px - post_r, py - post_r), (px + post_r, py + post_r), wall_outer, rounding=0.0, thickness=1.0)

    # 2b. Optional Live SLAM Overlay (visited tiles, ToF-discovered walls, mapped victims)
    if slam_robot is not None and getattr(editor, "show_slam_overlay", True):
        for vc, vr, ve in getattr(slam_robot, "visited_tiles", ()):
            if editor.layer_filter != -1 and ve != editor.layer_filter:
                continue
            vx0, vy0 = ox + vc * cell_px, oy + vr * cell_px
            dl.add_rect_filled((vx0 + 3, vy0 + 3), (vx0 + cell_px - 3, vy0 + cell_px - 3), imgui.IM_COL32(40, 200, 110, 55))
        cyan_col = imgui.IM_COL32(30, 230, 255, 230)
        for (wc, wr, we), wsides in getattr(slam_robot, "discovered_walls", {}).items():
            if editor.layer_filter != -1 and we != editor.layer_filter:
                continue
            wx0, wy0 = ox + wc * cell_px, oy + wr * cell_px
            draw_tile_walls_2d(dl, wx0, wy0, wx0 + cell_px, wy0 + cell_px, wsides, cyan_col, thickness=2.5, inset=4.0)
        for mv in getattr(slam_robot, "mapped_victims", ()):
            if editor.layer_filter != -1 and int(mv.get("floor", 0)) != editor.layer_filter:
                continue
            mx_v = ox + (mv["col"] + 0.5) * cell_px
            my_v = oy + (mv["row"] + 0.5) * cell_px
            side = mv.get("wall_side", "north")
            off_m = cell_px * 0.30
            if side == "north":
                my_v -= off_m
            elif side == "south":
                my_v += off_m
            elif side == "east":
                mx_v += off_m
            elif side == "west":
                mx_v -= off_m
            dl.add_circle_filled((mx_v, my_v), max(4.0, cell_px * 0.08), imgui.IM_COL32(245, 60, 195, 240))
            if hovered and math.hypot(mx - mx_v, my - my_v) < 9.0:
                imgui.set_tooltip(f"Mapped: {mv.get('label', '')} {mv.get('sub_label', '')} ({mv.get('conf', 0.0):.2f})")

    # 3. Draw victims (clean icons, details on hover)
    s_m = maze.settings.tile_size_m
    for v in maze.victims:
        if editor.layer_filter != -1 and v.elevation_level != editor.layer_filter:
            continue
        x0 = ox + v.col * cell_px
        y0 = oy + v.row * cell_px
        t_along = 0.5 + v.offset_xy[0] / max(s_m, 1e-4)
        inset = max(9.0, cell_px * 0.16)
        if v.wall_side == "north":
            vx, vy = x0 + t_along * cell_px, y0 + inset
        elif v.wall_side == "south":
            vx, vy = x0 + (1.0 - t_along) * cell_px, y0 + cell_px - inset
        elif v.wall_side == "west":
            vx, vy = x0 + inset, y0 + (1.0 - t_along) * cell_px
        else:
            vx, vy = x0 + cell_px - inset, y0 + t_along * cell_px

        vr = max(5.5, cell_px * 0.105)
        if v.type == "smiley":
            dl.add_circle_filled((vx, vy), vr, imgui.IM_COL32(252, 214, 46, 255))
            dl.add_circle((vx, vy), vr, imgui.IM_COL32(20, 20, 20, 255), 0, 1.5)
        else:
            is_fake = v.subtype == "fake"
            col_v = imgui.IM_COL32(235, 110, 30, 255) if is_fake else imgui.IM_COL32(40, 170, 98, 255)
            dl.add_circle_filled((vx, vy), vr, col_v)
            dl.add_circle((vx, vy), vr * 0.55, imgui.IM_COL32(255, 255, 255, 235), 0, 1.5)

        if hovered and math.hypot(mx - vx, my - vy) < vr + 5.0:
            imgui.set_tooltip(
                f"{v.id}\nType: {v.type} ({v.subtype})\n"
                f"Floor {v.elevation_level} | Cell ({v.col}, {v.row}) {v.wall_side}\n"
                f"Rot: {v.rotation_deg:.0f} deg"
            )

    # 4. Draw live robot position & heading
    rx = ox + (robot_x / s_m) * cell_px
    ry = oy + (robot_z / s_m) * cell_px
    rr = max(6.0, (0.085 / s_m) * cell_px)
    dl.add_circle_filled((rx, ry), rr, imgui.IM_COL32(45, 125, 225, 235))
    dl.add_circle((rx, ry), rr, imgui.IM_COL32(255, 255, 255, 255), 0, 1.6)
    hx = rx + math.sin(robot_yaw) * rr * 1.45
    hy = ry + math.cos(robot_yaw) * rr * 1.45
    dl.add_line((rx, ry), (hx, hy), imgui.IM_COL32(80, 255, 120, 255), 2.5)

    dl.pop_clip_rect()

    # 5. Interactive editing on click (uses active layer_filter, or 0 when All)
    edit_lvl = editor.layer_filter if editor.layer_filter >= 0 else 0
    if hovered and (imgui.is_mouse_clicked(0) or imgui.is_mouse_clicked(1)):
        gx = int((mx - ox) // cell_px)
        gy = int((my - oy) // cell_px)
        tile = maze.tiles.get((gx, gy, edit_lvl))
        if tile is not None and 0 <= gx < maze.cols and 0 <= gy < maze.rows:
            fx = (mx - (ox + gx * cell_px)) / cell_px
            fy = (my - (oy + gy * cell_px)) / cell_px
            dists: list[tuple[float, CardinalDir]] = [
                (fy, "north"),
                (1.0 - fy, "south"),
                (fx, "west"),
                (1.0 - fx, "east"),
            ]
            dists.sort(key=lambda t: t[0])
            edge_dist, nearest_dir = dists[0]

            if editor.tool_mode == 1 and imgui.is_mouse_clicked(0) and edge_dist < 0.30:
                new_val = not tile.walls.get(nearest_dir, False)
                tile.walls[nearest_dir] = new_val
                dx, dy = _DELTA[nearest_dir]
                nb = maze.tiles.get((gx + dx, gy + dy, edit_lvl))
                if nb is not None:
                    nb.walls[_OPPOSITE[nearest_dir]] = new_val
                edited = True

            elif editor.tool_mode == 2 and imgui.is_mouse_clicked(0):
                tile.floor = editor.paint_surface  # type: ignore[assignment]
                edited = True

            elif editor.tool_mode == 3:
                if imgui.is_mouse_clicked(1):
                    before = len(maze.victims)
                    maze.victims = [
                        v for v in maze.victims
                        if not (
                            v.col == gx and v.row == gy
                            and v.elevation_level == edit_lvl
                            and v.wall_side == nearest_dir
                        )
                    ]
                    edited = len(maze.victims) != before
                elif imgui.is_mouse_clicked(0) and tile.walls.get(nearest_dir, False):
                    idx = len(maze.victims) + 1
                    if editor.victim_preset in (0, 1):
                        sub = "happy" if editor.victim_preset == 0 else "sad"
                        maze.victims.append(
                            VictimSpec(
                                id=f"v-edit-{idx}",
                                col=gx,
                                row=gy,
                                wall_side=nearest_dir,
                                type="smiley",
                                subtype=sub,
                                elevation_level=edit_lvl,
                                diameter_m=0.040,
                                mount_y_m=0.090,
                                style=SmileyStyle(),
                            )
                        )
                    else:
                        hex_map = {
                            "black": "#1e1e1e", "red": "#d32f2f",
                            "yellow": "#fbc02d", "green": "#388e3c", "blue": "#1976d2",
                        }
                        if editor.victim_preset == 5:
                            col_keys = ("black", "red", "yellow", "green", "blue")
                            val_map = {"black": -2, "red": -1, "yellow": 0, "green": 1, "blue": 2}
                            n_r = max(1, min(5, int(editor.custom_cog_count)))
                            chosen = [col_keys[min(4, max(0, editor.custom_cog_rings[ri]))] for ri in range(n_r)]
                            r_sum = sum(val_map[c] for c in chosen)
                            st = {2: "harmed", 1: "stable", 0: "unharmed"}.get(r_sum, "fake")
                            rings = [hex_map[c] for c in chosen]
                        else:
                            state_map = {2: "harmed", 3: "stable", 4: "fake"}
                            st = state_map.get(editor.victim_preset, "harmed")
                            rings = [hex_map[c] for c in _COGNITIVE_RING_PRESETS[st][0]]
                        maze.victims.append(
                            VictimSpec(
                                id=f"v-edit-{idx}",
                                col=gx,
                                row=gy,
                                wall_side=nearest_dir,
                                type="cognitive",
                                subtype=st,
                                elevation_level=edit_lvl,
                                diameter_m=0.050,
                                mount_y_m=0.095,
                                rings=rings,
                            )
                        )
                    edited = True

            elif editor.tool_mode == 4 and imgui.is_mouse_clicked(0):
                maze.spawn.col = gx
                maze.spawn.row = gy
                maze.spawn.heading_deg = (maze.spawn.heading_deg + 90.0) % 360.0
                edited = True

    return edited
