"""Backward-compatible re-export shim for `rcj_sim.ui.panels.vision_ui`."""

from __future__ import annotations

from .ui.panels.vision_ui import (
    CAT_COLORS,
    SOURCE_MODES,
    VisionState,
    VisionTab,
    _draw_add_node_menu,
    _draw_fitted_image,
    _draw_node_params,
    _ensure_editor,
    _pin_color,
    draw_vision_tab,
)

__all__ = [
    "CAT_COLORS",
    "SOURCE_MODES",
    "VisionState",
    "VisionTab",
    "_draw_add_node_menu",
    "_draw_fitted_image",
    "_draw_node_params",
    "_ensure_editor",
    "_pin_color",
    "draw_vision_tab",
]
