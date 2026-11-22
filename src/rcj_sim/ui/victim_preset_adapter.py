"""Thin ImGui adapter: victim presets operate on a plain ``VictimViewConfig``; ``UIState`` holds the same groups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core import victim_presets as _vp
from ..dataset.variance import VictimViewConfig


def view_config(ui_state: Any) -> VictimViewConfig:
    """A config sharing ``ui_state``'s variance objects (in-place edits reach the UI) with a snapshot of its dataset keys."""
    return VictimViewConfig(
        pose_range=ui_state.pose_range,
        light_var=ui_state.light_var,
        noise_var=ui_state.noise_var,
        smiley_var=ui_state.smiley_var,
        dataset={k: getattr(ui_state, k) for k in _vp._DATASET_KEYS if hasattr(ui_state, k)},
    )


def _push_dataset(ui_state: Any, cfg: VictimViewConfig) -> None:
    for k, v in cfg.dataset.items():
        if hasattr(ui_state, k):
            setattr(ui_state, k, v)


def save_victim_preset(root_dir: Path, name: str, ui_state: Any, *, also_last: bool = True) -> Path:
    return _vp.save_victim_preset(root_dir, name, view_config(ui_state), also_last=also_last)


def load_victim_preset(root_dir: Path, name: str, ui_state: Any, *, also_last: bool = True) -> bool:
    cfg = view_config(ui_state)
    if not _vp.load_victim_preset(root_dir, name, cfg, also_last=False):
        return False
    _push_dataset(ui_state, cfg)
    if also_last:
        _vp.save_last_victim_preset(root_dir, view_config(ui_state))
    return True


def save_last_victim_preset(root_dir: Path, ui_state: Any) -> Path:
    return _vp.save_last_victim_preset(root_dir, view_config(ui_state))


def load_last_victim_preset(root_dir: Path, ui_state: Any) -> bool:
    cfg = view_config(ui_state)
    if not _vp.load_last_victim_preset(root_dir, cfg):
        return False
    _push_dataset(ui_state, cfg)
    return True


delete_victim_preset = _vp.delete_victim_preset
list_victim_presets = _vp.list_victim_presets
