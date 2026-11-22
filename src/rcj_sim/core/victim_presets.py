"""Save, load, list, and delete Victim View presets as JSON.

Operates on a plain :class:`~rcj_sim.dataset.variance.VictimViewConfig` (no UI state); the ImGui adapter is
``ui/victim_preset_adapter.py``. ``configs/victim_presets/_last.json`` is ImGui-only.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..dataset.variance import VictimViewConfig


_DATASET_KEYS = (
    "victim_category_idx",
    "dataset_out_dir",
    "dataset_samples",
    "dataset_seed",
    "dataset_roi_mode",
    "dataset_roi_script_idx",
    "dataset_gt_bw",
    "dataset_save_fp",
    "dataset_group_unknown",
    "dataset_synth_all",
    "dataset_synth_preset_idx",
    "dataset_studio_1wall",
    "dataset_include_wall_fakes",
    "dataset_curriculum_idx",
    "dataset_curriculum_seed",
)


def _presets_dir(root_dir: Path) -> Path:
    return root_dir / "configs" / "victim_presets"


def _sanitize_name(name: str) -> str:
    clean = "".join(c for c in name.strip() if c.isalnum() or c in ("-", "_", " ")).strip()
    return clean.replace(" ", "_") or "default"


def list_victim_presets(root_dir: Path) -> list[str]:
    pdir = _presets_dir(root_dir)
    if not pdir.exists():
        return []
    return sorted(p.stem for p in pdir.glob("*.json") if p.stem != "_last")


def serialize_victim_view(cfg: VictimViewConfig) -> dict[str, Any]:
    """The JSON payload of a preset: the four variance groups plus ``cfg.dataset`` (free-form UI keys)."""
    return {
        "pose_range": asdict(cfg.pose_range),
        "light_var": asdict(cfg.light_var),
        "noise_var": asdict(cfg.noise_var),
        "smiley_var": asdict(cfg.smiley_var),
        "dataset": dict(cfg.dataset),
    }


def apply_victim_view_dict(data: dict[str, Any], cfg: VictimViewConfig) -> None:
    """Patch ``cfg`` in place from a preset payload (unknown keys ignored). ``cfg.dataset`` gets the stored keys."""
    for group_name in ("pose_range", "light_var", "noise_var", "smiley_var"):
        grp_data = data.get(group_name)
        grp_obj = getattr(cfg, group_name, None)
        if isinstance(grp_data, dict) and grp_obj is not None:
            for k, v in grp_data.items():
                if hasattr(grp_obj, k):
                    setattr(grp_obj, k, v)
    ds_data = data.get("dataset")
    if isinstance(ds_data, dict):
        cfg.dataset.update({k: ds_data[k] for k in _DATASET_KEYS if k in ds_data})


def save_victim_preset(root_dir: Path, name: str, cfg: VictimViewConfig, *, also_last: bool = False) -> Path:
    """Write ``configs/victim_presets/<name>.json``. ``also_last`` (ImGui only) mirrors it to ``_last.json``."""
    pdir = _presets_dir(root_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    stem = _sanitize_name(name)
    if stem == "_last":
        stem = "last"  # ``_last`` is reserved for the ImGui auto-restore file
    out_p = pdir / f"{stem}.json"
    txt = json.dumps(serialize_victim_view(cfg), indent=2)
    out_p.write_text(txt, encoding="utf-8")
    if also_last:
        (pdir / "_last.json").write_text(txt, encoding="utf-8")
    return out_p


def read_victim_preset(root_dir: Path, name: str) -> dict[str, Any] | None:
    """The raw payload of a named preset, or None when missing/corrupt."""
    in_p = _presets_dir(root_dir) / f"{_sanitize_name(name)}.json"
    if not in_p.is_file():
        return None
    try:
        data = json.loads(in_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_victim_preset(root_dir: Path, name: str, cfg: VictimViewConfig, *, also_last: bool = False) -> bool:
    data = read_victim_preset(root_dir, name)
    if data is None:
        return False
    apply_victim_view_dict(data, cfg)
    if also_last:
        (_presets_dir(root_dir) / "_last.json").write_text(json.dumps(serialize_victim_view(cfg), indent=2), encoding="utf-8")
    return True


def delete_victim_preset(root_dir: Path, name: str) -> bool:
    p = _presets_dir(root_dir) / f"{_sanitize_name(name)}.json"
    if p.is_file() and p.stem != "_last":
        p.unlink()
        return True
    return False


def save_last_victim_preset(root_dir: Path, cfg: VictimViewConfig) -> Path:
    """ImGui auto-persist of the current state. The web server never calls this."""
    pdir = _presets_dir(root_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    out_p = pdir / "_last.json"
    out_p.write_text(json.dumps(serialize_victim_view(cfg), indent=2), encoding="utf-8")
    return out_p


def load_last_victim_preset(root_dir: Path, cfg: VictimViewConfig) -> bool:
    p = _presets_dir(root_dir) / "_last.json"
    if not p.is_file():
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        apply_victim_view_dict(data, cfg)
        return True
    except Exception:
        return False
