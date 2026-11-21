"""Backward-compatible re-export shim for rcj_sim.core.victim_presets."""

from .core.victim_presets import (  # noqa: F401
    _DATASET_KEYS,
    _presets_dir,
    _sanitize_name,
    apply_victim_view_dict,
    delete_victim_preset,
    list_victim_presets,
    load_last_victim_preset,
    load_victim_preset,
    save_last_victim_preset,
    save_victim_preset,
    serialize_victim_view,
)
