"""Modular ImGui UI package (state, background task runner, HUD overlay, and workspace panels)."""

from __future__ import annotations

from .overlay import apply_ui_theme, draw_hud
from .state import (
    ALU_PRESETS,
    FLOOR_PRESETS,
    WALL_PRESETS,
    LightingVarianceConfig,
    NoiseVarianceConfig,
    RobotPoseRangeConfig,
    SmileyVarianceConfig,
    UIActions,
    UIState,
    filter_victims_by_category,
    get_cached_victim_presets,
    get_dataset_roi_script_options,
    invalidate_roi_script_cache,
    invalidate_victim_presets_cache,
    resolve_dataset_roi_graph,
)
from .tasks import BackgroundTaskManager

__all__ = [
    "ALU_PRESETS",
    "BackgroundTaskManager",
    "FLOOR_PRESETS",
    "LightingVarianceConfig",
    "NoiseVarianceConfig",
    "RobotPoseRangeConfig",
    "SmileyVarianceConfig",
    "UIActions",
    "UIState",
    "WALL_PRESETS",
    "apply_ui_theme",
    "draw_hud",
    "filter_victims_by_category",
    "get_cached_victim_presets",
    "get_dataset_roi_script_options",
    "invalidate_roi_script_cache",
    "invalidate_victim_presets_cache",
    "resolve_dataset_roi_graph",
]
