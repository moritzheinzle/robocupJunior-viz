"""Backward-compatible re-export shim for `rcj_sim.ui.overlay` and `rcj_sim.ui.state`."""

from __future__ import annotations

from .ui.overlay import (
    _draw_fitted_cam,
    _draw_theme_icon_button,
    _draw_top_bar,
    _setup_workspace_dockspace,
    apply_ui_theme,
    draw_hud,
)
from .ui.state import (
    ALU_PRESETS,
    FLOOR_PRESETS,
    WALL_PRESETS,
    LightingVarianceConfig,
    NoiseVarianceConfig,
    RobotPoseRangeConfig,
    SmileyVarianceConfig,
    UIActions,
    UIState,
    _SURFACE_LIST,
    _TOOL_NAMES,
    _VICTIM_PRESETS,
    filter_victims_by_category,
    get_cached_victim_presets,
    get_dataset_roi_script_options,
    invalidate_roi_script_cache,
    invalidate_victim_presets_cache,
    resolve_dataset_roi_graph,
)

__all__ = [
    "ALU_PRESETS",
    "FLOOR_PRESETS",
    "LightingVarianceConfig",
    "NoiseVarianceConfig",
    "RobotPoseRangeConfig",
    "SmileyVarianceConfig",
    "UIActions",
    "UIState",
    "WALL_PRESETS",
    "_SURFACE_LIST",
    "_TOOL_NAMES",
    "_VICTIM_PRESETS",
    "_draw_fitted_cam",
    "_draw_theme_icon_button",
    "_draw_top_bar",
    "_setup_workspace_dockspace",
    "apply_ui_theme",
    "draw_hud",
    "filter_victims_by_category",
    "get_cached_victim_presets",
    "get_dataset_roi_script_options",
    "invalidate_roi_script_cache",
    "invalidate_victim_presets_cache",
    "resolve_dataset_roi_graph",
]
