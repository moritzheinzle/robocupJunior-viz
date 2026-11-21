"""Save, load, list, and delete Victim View & Dataset Export presets as JSON."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any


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


def serialize_victim_view(ui_state: Any) -> dict[str, Any]:
    return {
        "pose_range": asdict(ui_state.pose_range),
        "light_var": asdict(ui_state.light_var),
        "noise_var": asdict(ui_state.noise_var),
        "smiley_var": asdict(ui_state.smiley_var),
        "dataset": {k: getattr(ui_state, k) for k in _DATASET_KEYS},
    }


def apply_victim_view_dict(data: dict[str, Any], ui_state: Any) -> None:
    for group_name in ("pose_range", "light_var", "noise_var", "smiley_var"):
        grp_data = data.get(group_name)
        grp_obj = getattr(ui_state, group_name, None)
        if isinstance(grp_data, dict) and grp_obj is not None:
            for k, v in grp_data.items():
                if hasattr(grp_obj, k):
                    setattr(grp_obj, k, v)
    ds_data = data.get("dataset")
    if isinstance(ds_data, dict):
        for k in _DATASET_KEYS:
            if k in ds_data:
                setattr(ui_state, k, ds_data[k])


def save_victim_preset(root_dir: Path, name: str, ui_state: Any, *, also_last: bool = True) -> Path:
    pdir = _presets_dir(root_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    stem = _sanitize_name(name)
    out_p = pdir / f"{stem}.json"
    payload = serialize_victim_view(ui_state)
    txt = json.dumps(payload, indent=2)
    out_p.write_text(txt, encoding="utf-8")
    if also_last and stem != "_last":
        (pdir / "_last.json").write_text(txt, encoding="utf-8")
    return out_p


def load_victim_preset(root_dir: Path, name: str, ui_state: Any, *, also_last: bool = True) -> bool:
    pdir = _presets_dir(root_dir)
    in_p = pdir / f"{_sanitize_name(name)}.json"
    if not in_p.is_file():
        return False
    data = json.loads(in_p.read_text(encoding="utf-8"))
    apply_victim_view_dict(data, ui_state)
    if also_last:
        (pdir / "_last.json").write_text(json.dumps(serialize_victim_view(ui_state), indent=2), encoding="utf-8")
    return True


def delete_victim_preset(root_dir: Path, name: str) -> bool:
    pdir = _presets_dir(root_dir)
    p = pdir / f"{_sanitize_name(name)}.json"
    if p.is_file():
        p.unlink()
        return True
    return False


def save_last_victim_preset(root_dir: Path, ui_state: Any) -> Path:
    pdir = _presets_dir(root_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    out_p = pdir / "_last.json"
    out_p.write_text(json.dumps(serialize_victim_view(ui_state), indent=2), encoding="utf-8")
    return out_p


def load_last_victim_preset(root_dir: Path, ui_state: Any) -> bool:
    p = _presets_dir(root_dir) / "_last.json"
    if not p.is_file():
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        apply_victim_view_dict(data, ui_state)
        return True
    except Exception:
        return False
