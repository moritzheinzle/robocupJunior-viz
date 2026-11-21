"""Modular ImGui workspace panels."""

from __future__ import annotations

from .cnn_panel import (
    draw_cnn_tester_panel,
    draw_cnn_train_config_panel,
    draw_cnn_train_graphs_panel,
)
from .dataset_gen_ui import (
    DATASET_GEN_PRESETS,
    apply_dataset_preset,
    apply_dataset_settings_dict,
    dataset_settings_to_dict,
    draw_dataset_generator_panel,
    draw_dataset_generator_window,
    load_dataset_preset_json,
    save_dataset_preset_json,
)
from .dataset_panel import (
    CnnTesterState,
    DatasetExplorerState,
    DatasetSample,
    delete_selected_sample,
    draw_dataset_grid_panel,
    draw_dataset_studio_tabs,
    draw_sample_inspector_panel,
    filtered_samples,
    load_dataset,
    load_dataset_async,
    relabel_selected_sample,
    sync_dataset_textures,
)
from .eval_panel import draw_eval_workspace
from .file_browser import (
    FileBrowserState,
    FileEntry,
    draw_file_browser_modal,
    open_file_browser,
    refresh_file_browser,
)
from .maze_2d_view import Editor2DState, draw_2d_maze_canvas, draw_eval_maze_map, draw_tile_walls_2d
from .maze_panel import draw_maze_workspace
from .sim_panel import draw_fitted_cam, draw_sim_workspace
from .victim_panel import draw_victim_workspace
from .vision_ui import CAT_COLORS, SOURCE_MODES, VisionState, VisionTab, draw_vision_tab

__all__ = [
    "CAT_COLORS",
    "CnnTesterState",
    "DATASET_GEN_PRESETS",
    "DatasetExplorerState",
    "DatasetSample",
    "Editor2DState",
    "FileBrowserState",
    "FileEntry",
    "SOURCE_MODES",
    "VisionState",
    "VisionTab",
    "apply_dataset_preset",
    "apply_dataset_settings_dict",
    "dataset_settings_to_dict",
    "delete_selected_sample",
    "draw_2d_maze_canvas",
    "draw_cnn_tester_panel",
    "draw_cnn_train_config_panel",
    "draw_cnn_train_graphs_panel",
    "draw_dataset_generator_panel",
    "draw_dataset_generator_window",
    "draw_dataset_grid_panel",
    "draw_dataset_studio_tabs",
    "draw_eval_maze_map",
    "draw_eval_workspace",
    "draw_file_browser_modal",
    "draw_fitted_cam",
    "draw_maze_workspace",
    "draw_sample_inspector_panel",
    "draw_sim_workspace",
    "draw_tile_walls_2d",
    "draw_victim_workspace",
    "draw_vision_tab",
    "filtered_samples",
    "load_dataset",
    "load_dataset_async",
    "load_dataset_preset_json",
    "open_file_browser",
    "refresh_file_browser",
    "relabel_selected_sample",
    "save_dataset_preset_json",
    "sync_dataset_textures",
]
