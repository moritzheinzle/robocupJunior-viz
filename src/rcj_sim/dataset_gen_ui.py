"""Backward-compatible re-export shim for `rcj_sim.ui.panels.dataset_gen_ui`."""

from __future__ import annotations

from .ui.panels.dataset_gen_ui import (
    DATASET_GEN_PRESETS,
    _STATE_KEYS,
    apply_dataset_preset,
    apply_dataset_settings_dict,
    dataset_settings_to_dict,
    draw_dataset_generator_panel,
    draw_dataset_generator_window,
    load_dataset_preset_json,
    save_dataset_preset_json,
)

__all__ = [
    "DATASET_GEN_PRESETS",
    "_STATE_KEYS",
    "apply_dataset_preset",
    "apply_dataset_settings_dict",
    "dataset_settings_to_dict",
    "draw_dataset_generator_panel",
    "draw_dataset_generator_window",
    "load_dataset_preset_json",
    "save_dataset_preset_json",
]
