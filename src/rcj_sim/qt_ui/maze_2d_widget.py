"""Interactive QPainter 2D Maze Editor & Live Robot/SLAM Canvas with instant 2D->3D sync."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from ..core.maze_schema import MazeData, TileSpec, VictimSpec
from ..core.robot_controller import RobotController

_TILE_COLORS = {
    "white": QColor("#E2E8F0"),
    "silver": QColor("#94A3B8"),
    "blue": QColor("#3B82F6"),
    "red": QColor("#EF4444"),
    "black": QColor("#1E293B"),
    "ramp": QColor("#F59E0B"),
}


class Maze2DWidget(QWidget):
    """Interactive 2D Maze & SLAM canvas supporting instant wall toggle & tile painting."""

    maze_edited = Signal()  # emitted immediately on wall/tile/victim edit for live 2D->3D sync

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._maze: MazeData | None = None
        self._robot: RobotController | None = None
        self.tool = "toggle_wall"  # "inspect" | "toggle_wall" | "paint_tile" | "start"
        self.paint_surface = "white"
        self.active_level = 0
        self.setMinimumSize(240, 240)
        self.setMouseTracking(True)

    def bind(self, maze: MazeData, robot: RobotController) -> None:
        self._maze = maze
        self._robot = robot
        self.update()

    def _board_transform(self) -> tuple[float, float, float]:
        if self._maze is None:
            return 20.0, 20.0, 40.0
        cols = max(1, self._maze.cols)
        rows = max(1, self._maze.rows)
        pad = 24.0
        cell = min((self.width() - pad * 2) / cols, (self.height() - pad * 2) / rows)
        cell = max(14.0, cell)
        ox = (self.width() - cell * cols) * 0.5
        oy = (self.height() - cell * rows) * 0.5
        return ox, oy, cell

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#13161E"))

        if self._maze is None:
            p.setPen(QColor("#8F9BB0"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Loading Maze...")
            return

        ox, oy, cell = self._board_transform()
        maze = self._maze

        # Draw tiles
        for (col, row, lvl), tile in maze.tiles.items():
            if lvl != self.active_level:
                continue
            r = QRectF(ox + col * cell, oy + row * cell, cell, cell)
            bg = _TILE_COLORS.get(tile.floor, _TILE_COLORS["white"])
            p.fillRect(r.adjusted(1.5, 1.5, -1.5, -1.5), bg)

            # Visited SLAM tint
            if self._robot is not None and (col, row, lvl) in self._robot.visited_tiles:
                p.fillRect(r.adjusted(3.0, 3.0, -3.0, -3.0), QColor(20, 184, 166, 75))

            # Subtle grid border
            p.setPen(QPen(QColor(30, 41, 59, 90), 1.0))
            p.drawRect(r)

            # Start marker
            if (col, row) == (maze.start_tile[0], maze.start_tile[1]) and lvl == maze.start_level:
                p.setPen(QPen(QColor("#16A34A"), 2.5))
                p.drawEllipse(r.center(), cell * 0.24, cell * 0.24)

            # Walls
            p.setPen(QPen(QColor("#0F172A"), max(2.5, cell * 0.08), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            if tile.walls.get("north"):
                p.drawLine(QPointF(r.left(), r.top()), QPointF(r.right(), r.top()))
            if tile.walls.get("south"):
                p.drawLine(QPointF(r.left(), r.bottom()), QPointF(r.right(), r.bottom()))
            if tile.walls.get("west"):
                p.drawLine(QPointF(r.left(), r.top()), QPointF(r.left(), r.bottom()))
            if tile.walls.get("east"):
                p.drawLine(QPointF(r.right(), r.top()), QPointF(r.right(), r.bottom()))

        # Draw victims
        for v in maze.victims:
            if v.elevation_level != self.active_level:
                continue
            vx = ox + (v.col + 0.5) * cell
            vy = oy + (v.row + 0.5) * cell
            off = cell * 0.36
            if v.wall_side == "north":
                vy -= off
            elif v.wall_side == "south":
                vy += off
            elif v.wall_side == "west":
                vx -= off
            elif v.wall_side == "east":
                vx += off
            vcol = QColor("#F59E0B") if v.type == "smiley" else QColor("#38BDF8")
            if v.subtype.startswith("fake"):
                vcol = QColor("#EF4444")
            p.setBrush(vcol)
            p.setPen(QPen(QColor("#0F172A"), 1.2))
            p.drawEllipse(QPointF(vx, vy), max(3.5, cell * 0.11), max(3.5, cell * 0.11))

        # Draw robot pose arrow
        if self._robot is not None:
            s = maze.settings.tile_size_m
            rx = ox + (self._robot.x / s) * cell
            ry = oy + (self._robot.z / s) * cell
            yaw = self._robot.yaw_rad
            # Forward vector in world XZ is (sin(yaw), cos(yaw))
            fx, fy = math.sin(yaw), math.cos(yaw)
            px_v, py_v = -fy, fx
            rad = max(6.0, cell * 0.22)
            tri = QPolygonF([
                QPointF(rx + fx * rad * 1.25, ry + fy * rad * 1.25),
                QPointF(rx - fx * rad * 0.75 + px_v * rad * 0.7, ry - fy * rad * 0.75 + py_v * rad * 0.7),
                QPointF(rx - fx * rad * 0.75 - px_v * rad * 0.7, ry - fy * rad * 0.75 - py_v * rad * 0.7),
            ])
            p.setBrush(QColor("#22C55E"))
            p.setPen(QPen(QColor("#FFFFFF"), 1.5))
            p.drawPolygon(tri)

        # Tool hint overlay
        p.setPen(QColor("#94A3B8"))
        p.drawText(12, 20, f"2D Live Editor  •  Tool: {self.tool.replace('_', ' ').title()}  •  Click to edit (instant 3D sync)")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._maze is None or event.button() != Qt.MouseButton.LeftButton:
            return
        ox, oy, cell = self._board_transform()
        mx, my = event.position().x(), event.position().y()
        fx = (mx - ox) / cell
        fy = (my - oy) / cell
        col, row = int(math.floor(fx)), int(math.floor(fy))
        if not (0 <= col < self._maze.cols and 0 <= row < self._maze.rows):
            return
        key = (col, row, self.active_level)
        tile = self._maze.tiles.get(key)
        if tile is None:
            tile = TileSpec(col=col, row=row, elevation_level=self.active_level)
            self._maze.tiles[key] = tile
            self._maze.invalidate_index()

        if self.tool == "toggle_wall":
            dx, dy = fx - col, fy - row
            dists = {"west": dx, "east": 1.0 - dx, "north": dy, "south": 1.0 - dy}
            side = min(dists, key=dists.get)  # type: ignore[arg-type]
            new_val = not bool(tile.walls.get(side, False))
            tile.walls[side] = new_val
            # Keep neighbor shared wall in sync
            nbr_map = {"north": (0, -1, "south"), "south": (0, 1, "north"), "west": (-1, 0, "east"), "east": (1, 0, "west")}
            dc, dr, opp = nbr_map[side]
            nt = self._maze.tiles.get((col + dc, row + dr, self.active_level))
            if nt is not None:
                nt.walls[opp] = new_val
            self.update()
            self.maze_edited.emit()
        elif self.tool == "paint_tile":
            tile.floor = self.paint_surface
            self.update()
            self.maze_edited.emit()
        elif self.tool == "start":
            self._maze.start_tile = (col, row)
            self._maze.start_level = self.active_level
            self.update()
            self.maze_edited.emit()
