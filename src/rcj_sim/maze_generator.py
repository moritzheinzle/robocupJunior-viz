"""Backward-compatible re-export shim for rcj_sim.core.maze_generator."""

from .core.maze_generator import (  # noqa: F401
    GeneratorConfig,
    _COGNITIVE_RING_PRESETS,
    _DELTAS,
    _DIR_TO_CARD,
    _OPPOSITE,
    _export_ramp_connections,
    _random_high_contrast_pair,
    _rel_luminance,
    generate_rcjmaze_2027,
    maze_data_to_rcjmaze_2027,
    save_rcjmaze_json,
)
