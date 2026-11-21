"""Backward-compatible re-export shim for `rcj_sim.ui.panels.maze_2d_view`."""

from __future__ import annotations

from .ui.panels.maze_2d_view import (
    Editor2DState,
    _DELTA,
    _OPPOSITE,
    _SURFACE_COLORS,
    _draw_legend_bar,
    draw_2d_maze_canvas,
    draw_eval_maze_map,
    draw_tile_walls_2d,
)

__all__ = [
    "Editor2DState",
    "_DELTA",
    "_OPPOSITE",
    "_SURFACE_COLORS",
    "_draw_legend_bar",
    "draw_2d_maze_canvas",
    "draw_eval_maze_map",
    "draw_tile_walls_2d",
]
