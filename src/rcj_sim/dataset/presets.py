"""Dataset-generation presets and ROI-script options (moved out of ``ui/`` so the server can use them)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..vision.graph import VisionGraph, load_vision_graph
from ..vision.presets import VISION_PRESETS, build_preset_graph

_FS_CACHE_TTL_S = 2.0
_ROI_SCRIPT_CACHE: dict[Path, tuple[float, list[tuple[str, str, int | Path | None]]]] = {}


def invalidate_roi_script_cache(root_dir: Path | None = None) -> None:
    if root_dir is None:
        _ROI_SCRIPT_CACHE.clear()
    else:
        _ROI_SCRIPT_CACHE.pop(root_dir, None)


def get_dataset_roi_script_options(
    root_dir: Path,
    *,
    use_cache: bool = True,
) -> list[tuple[str, str, int | Path | None]]:
    """Return (label, kind, ref) tuples for selecting the ROI Vision script in dataset export."""
    now = time.monotonic()
    if use_cache:
        cached = _ROI_SCRIPT_CACHE.get(root_dir)
        if cached is not None and (now - cached[0]) < _FS_CACHE_TTL_S:
            return cached[1]

    opts: list[tuple[str, str, int | Path | None]] = [("Active Vision Tab", "active", None)]
    for i, pname in enumerate(VISION_PRESETS):
        opts.append((f"Preset: {pname}", "preset", i))
    pdir = root_dir / "assets" / "vision_pipelines"
    if pdir.exists():
        for jp in sorted(pdir.glob("*.json")):
            opts.append((f"File: {jp.name}", "file", jp))
    _ROI_SCRIPT_CACHE[root_dir] = (now, opts)
    return opts


def resolve_roi_graph(script_idx: int, active_graph: VisionGraph, root_dir: Path) -> VisionGraph:
    """Build or return the VisionGraph selected by ``script_idx`` (0 = the active vision tab's graph)."""
    opts = get_dataset_roi_script_options(root_dir, use_cache=False)
    idx = max(0, min(int(script_idx), len(opts) - 1))
    _, kind, ref = opts[idx]
    if kind == "preset" and isinstance(ref, int):
        return build_preset_graph(ref)
    if kind == "file" and isinstance(ref, Path):
        return load_vision_graph(ref)
    return active_graph


DATASET_GEN_PRESETS: list[tuple[str, dict[str, Any]]] = [
    (
        "CM5 64x64 ResNet (5-Class Balanced)",
        {
            "dataset_gen_mode": 0,
            "dataset_out_dir": "datasets/cm5_64x64_resnet",
            "dataset_fast2d_preset_idx": 1,  # All 5 Classes
            "dataset_fast2d_size_idx": 1,    # 64x64
            "dataset_fast2d_bw": False,
            "dataset_gt_bw": 0,
            "dataset_group_unknown": True,
            "dataset_samples": 3000,
            "dataset_fast2d_persp_deg": 24.0,
            "dataset_fast2d_noise_max": 9.0,
            "dataset_fast2d_white_outside": True,
            "dataset_fast2d_fake_white_ratio": 0.40,
            "dataset_fast2d_rim_pad_min": 1.04,
            "dataset_fast2d_rim_pad_max": 1.18,
            "dataset_fast2d_blur_prob": 0.35,
            "dataset_fast2d_jpeg_min": 55,
            "dataset_fast2d_gain_min": 0.72,
            "dataset_fast2d_gain_max": 1.28,
            "smiley_var": {
                "enabled": True, "stroke_min": 2.0, "stroke_max": 6.0,
                "color_mode": 0, "rot_max_deg": 20.0, "vary_eye_shape": True,
            },
        },
    ),
    (
        "CM5 64x64 Otsu BW (High-Contrast)",
        {
            "dataset_gen_mode": 0,
            "dataset_out_dir": "datasets/cm5_64x64_otsu",
            "dataset_fast2d_preset_idx": 1,
            "dataset_fast2d_size_idx": 1,
            "dataset_fast2d_bw": True,
            "dataset_gt_bw": 1,
            "dataset_group_unknown": True,
            "dataset_samples": 3000,
            "dataset_fast2d_persp_deg": 20.0,
            "dataset_fast2d_noise_max": 6.0,
            "dataset_fast2d_white_outside": True,
            "dataset_fast2d_fake_white_ratio": 0.45,
            "dataset_fast2d_rim_pad_min": 1.03,
            "dataset_fast2d_rim_pad_max": 1.15,
            "dataset_fast2d_blur_prob": 0.25,
            "dataset_fast2d_jpeg_min": 65,
            "dataset_fast2d_gain_min": 0.78,
            "dataset_fast2d_gain_max": 1.22,
            "smiley_var": {
                "enabled": True, "stroke_min": 2.2, "stroke_max": 6.5,
                "color_mode": 1, "rot_max_deg": 18.0, "vary_eye_shape": True,
            },
        },
    ),
    (
        "CM5 32x32 Tiny-CNN (Ultra-Fast)",
        {
            "dataset_gen_mode": 0,
            "dataset_out_dir": "datasets/smiley_32x32",
            "dataset_fast2d_preset_idx": 1,
            "dataset_fast2d_size_idx": 0,    # 32x32
            "dataset_fast2d_bw": False,
            "dataset_gt_bw": 0,
            "dataset_group_unknown": True,
            "dataset_samples": 2000,
            "dataset_fast2d_persp_deg": 20.0,
            "dataset_fast2d_noise_max": 8.0,
            "dataset_fast2d_white_outside": True,
            "dataset_fast2d_fake_white_ratio": 0.40,
            "dataset_fast2d_rim_pad_min": 1.04,
            "dataset_fast2d_rim_pad_max": 1.16,
            "dataset_fast2d_blur_prob": 0.30,
            "dataset_fast2d_jpeg_min": 60,
            "dataset_fast2d_gain_min": 0.75,
            "dataset_fast2d_gain_max": 1.25,
            "smiley_var": {
                "enabled": True, "stroke_min": 2.0, "stroke_max": 5.5,
                "color_mode": 0, "rot_max_deg": 15.0, "vary_eye_shape": True,
            },
        },
    ),
    (
        "3D PBR Studio + Vision ROI (Hard)",
        {
            "dataset_gen_mode": 1,
            "dataset_out_dir": "datasets/pbr_3d_hard",
            "dataset_studio_1wall": True,
            "dataset_synth_all": True,
            "dataset_synth_preset_idx": 1,
            "dataset_roi_mode": 0,
            "dataset_save_fp": True,
            "dataset_group_unknown": True,
            "dataset_include_wall_fakes": True,
            "dataset_curriculum_idx": 3,     # Hard
            "dataset_samples": 1200,
        },
    ),
    (
        "Quick Smoke Test (200 Samples)",
        {
            "dataset_gen_mode": 0,
            "dataset_out_dir": "datasets/smoke_test",
            "dataset_fast2d_preset_idx": 1,
            "dataset_fast2d_size_idx": 1,
            "dataset_fast2d_bw": False,
            "dataset_group_unknown": True,
            "dataset_samples": 200,
        },
    ),
]

_STATE_KEYS = (
    "dataset_gen_mode", "dataset_out_dir", "dataset_append",
    "dataset_fast2d_preset_idx", "dataset_fast2d_size_idx", "dataset_fast2d_bw",
    "dataset_group_unknown", "dataset_samples", "dataset_seed",
    "dataset_fast2d_persp_deg", "dataset_fast2d_noise_max",
    "dataset_fast2d_white_outside", "dataset_fast2d_fake_white_ratio",
    "dataset_fast2d_rim_pad_min", "dataset_fast2d_rim_pad_max",
    "dataset_fast2d_blur_prob", "dataset_fast2d_jpeg_min",
    "dataset_fast2d_gain_min", "dataset_fast2d_gain_max",
    "dataset_studio_1wall", "dataset_synth_all", "dataset_synth_preset_idx",
    "dataset_roi_mode", "dataset_gt_bw", "dataset_save_fp",
    "dataset_roi_script_idx", "dataset_include_wall_fakes", "dataset_curriculum_idx",
)
