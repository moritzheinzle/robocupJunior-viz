"""Backward-compatible re-export shim for `rcj_sim.ui.panels.dataset_panel` & `cnn_panel`."""

from __future__ import annotations

from .ui.panels.cnn_panel import (
    _draw_confusion_matrix,
    _draw_dual_curve_chart,
    _draw_per_class_f1_table,
    draw_cnn_tester_panel,
    draw_cnn_train_config_panel,
    draw_cnn_train_graphs_panel,
)
from .ui.panels.dataset_panel import (
    CnnTesterState,
    DatasetExplorerState,
    DatasetSample,
    _persist_dataset,
    _persist_dataset_async,
    _recompute_counts,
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

__all__ = [
    "CnnTesterState",
    "DatasetExplorerState",
    "DatasetSample",
    "_draw_confusion_matrix",
    "_draw_dual_curve_chart",
    "_draw_per_class_f1_table",
    "_persist_dataset",
    "_persist_dataset_async",
    "_recompute_counts",
    "delete_selected_sample",
    "draw_cnn_tester_panel",
    "draw_cnn_train_config_panel",
    "draw_cnn_train_graphs_panel",
    "draw_dataset_grid_panel",
    "draw_dataset_studio_tabs",
    "draw_sample_inspector_panel",
    "filtered_samples",
    "load_dataset",
    "load_dataset_async",
    "relabel_selected_sample",
    "sync_dataset_textures",
]
