"""Batch 3D PBR fisheye + Vision ROI dataset exporter."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np

from ..render.fisheye_rig import DualFisheyeRig, FisheyeParams, project_victim_bbox_fisheye
from ..core.maze_schema import MazeData, VictimSpec
from ..render.pbr_renderer import GPUDrawItem, LightingSettings, PBRRenderer
from ..vision.graph import VisionGraph
from ..vision.gl_interop import apply_sensor_noise, read_gl_texture_bgr
from .curriculum import DIFFICULTY_CURRICULA, apply_curriculum_artifacts, bbox_iou
from .pose_sampler import (
    SYNTH_CLASS_PRESETS,
    SYNTH_FAKE_SUBTYPES,
    SYNTH_SMILEY_SUBTYPES,
    _build_synthetic_victim,
    _is_segment_clear_of_walls,
    collect_solid_walls,
    randomize_victim_in_place,
    refresh_victim_gpu_material,
    sample_victim_render_pose,
    victim_label,
)
from .studio_scene import STUDIO_CONFIGS, render_studio_victim_pose
from .synth_2d import _save_dataset_npz_consistent, generate_grayscale_fake_patch


def iter_export_32x32_dataset(
    maze: MazeData,
    victims: list[VictimSpec],
    renderer: PBRRenderer,
    rig: DualFisheyeRig,
    fisheye: FisheyeParams,
    robot_model: np.ndarray,
    wall_aabbs: list[Any],
    base_lighting: LightingSettings,
    graph: VisionGraph,
    out_dir: Path,
    num_samples: int,
    pose_range: Any,
    light_var: Any,
    noise_var: Any,
    seed: int = 123,
    roi_mode: int = 0,  # 0=Vision ROI + IoU Check, 1=Ground-Truth 3D ROI (Jitter), 2=Vision ROI (No IoU)
    gt_bw_mode: int = 1,  # 0=Grayscale, 1=Otsu BW (for GT 3D ROI mode)
    save_fp_negatives: bool = True,
    synthesize_variations: bool = True,
    include_fakes: bool = True,
    synth_class_preset_idx: int = 0,
    use_studio_1wall: bool = False,
    victim_items: dict[str, GPUDrawItem] | None = None,
    difficulty: str = "medium",
    curriculum_seed: int | None = None,
    smiley_var: Any = None,
    group_unknown: bool = False,
    append: bool = False,
    size: int = 32,
    iou_min: float = 0.30,
    roi_pad_px: int = 0,
):
    """Incrementally render and export N labeled 32x32 or 64x64 samples, yielding progress tuples."""
    size = max(16, int(size))
    solid_walls = collect_solid_walls(maze)
    if not victims and not ((synthesize_variations or use_studio_1wall) and (solid_walls or use_studio_1wall)):
        raise ValueError("No victims or solid walls available to export.")

    diff_key = difficulty.lower().strip()
    preset = DIFFICULTY_CURRICULA.get(diff_key, DIFFICULTY_CURRICULA["medium"])
    eff_cur_seed = seed if curriculum_seed is None else int(curriculum_seed)
    cur_rng = random.Random(eff_cur_seed)
    eff_pose_range = copy.copy(pose_range)
    if preset.name != "off":
        eff_pose_range.yaw_max_deg = preset.yaw_max_deg

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    images: list[np.ndarray] = []
    labels: list[str] = []
    meta_lines: list[str] = []
    if append and (out_dir / "metadata.jsonl").exists():
        meta_lines = [ln for ln in (out_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    start_offset = len(meta_lines)
    gt_valid = 0
    fp_saved = 0
    missed = 0

    if 0 <= synth_class_preset_idx < len(SYNTH_CLASS_PRESETS):
        synth_pool = list(SYNTH_CLASS_PRESETS[synth_class_preset_idx][1])
    else:
        synth_pool = list(SYNTH_SMILEY_SUBTYPES) + (list(SYNTH_FAKE_SUBTYPES) if include_fakes else [])

    for idx in range(num_samples):
        for _once in (0,):
            sp = None
            v = None
            gt_box = None

            if use_studio_1wall:
                pool_has_fakes = any(s.startswith("fake") or s == "__random_unknown__" for s in synth_pool)
                if include_fakes and pool_has_fakes and preset.decoy_prob > 0.0 and cur_rng.random() < preset.decoy_prob:
                    subtype = cur_rng.choice(SYNTH_FAKE_SUBTYPES)
                else:
                    subtype = synth_pool[idx % len(synth_pool)]
                if subtype == "__random_unknown__":
                    subtype = rng.choice(SYNTH_FAKE_SUBTYPES)
                if not include_fakes and subtype.startswith("fake"):
                    gray, kind = generate_grayscale_fake_patch(size, rng)
                    lbl = "unknown" if group_unknown else f"fake_{kind}"
                    cls_dir = out_dir / lbl
                    cls_dir.mkdir(parents=True, exist_ok=True)
                    rel_file = f"{lbl}/{start_offset + idx:05d}.png"
                    cv2.imwrite(str(out_dir / rel_file), gray)
                    images.append(gray)
                    labels.append(lbl)
                    meta_lines.append(
                        json.dumps({
                            "file": rel_file,
                            "label": lbl,
                            "victim_id": f"gray_fake_{idx:05d}",
                            "type": "synthetic_gray_fake",
                            "subtype": kind,
                            "roi_mode": roi_mode,
                        })
                    )
                    gt_valid += 1
                    break
                cand_v = (
                    _build_synthetic_victim(
                        0, 0, 0, "north", subtype,
                        maze.settings.tile_size_m, maze.settings.wall_height_m, rng, smiley_var=smiley_var,
                    )
                    if synthesize_variations
                    else (
                        victims[idx % len(victims)]
                        if victims
                        else _build_synthetic_victim(
                            0, 0, 0, "north", subtype,
                            maze.settings.tile_size_m, maze.settings.wall_height_m, rng, smiley_var=smiley_var,
                        )
                    )
                )
                cfg_idx = idx % len(STUDIO_CONFIGS)
                sp, src_bgr, _cfg_name = render_studio_victim_pose(
                    renderer.ctx, cfg_idx, cand_v, maze.settings, rig, fisheye,
                    robot_model, eff_pose_range, light_var, noise_var, base_lighting, rng=rng,
                )
                v = cand_v
                lbl = victim_label(v, group_unknown=group_unknown)
                rendered_subtype = v.subtype
                gt_box = project_victim_bbox_fisheye(
                    sp.v_pos, sp.r_wall, max(0.015, v.diameter_m * 0.5 * float(getattr(v, "scale", 1.0))),
                    sp.c_pos, sp.c_rot, fisheye, rig.out_width, rig.out_height,
                )
            else:
                for _attempt in range(12):
                    cand_v = victims[idx % len(victims)] if victims else None
                    if cand_v is None:
                        break
                    cand_sp = sample_victim_render_pose(
                        maze, cand_v, wall_aabbs, eff_pose_range, light_var, noise_var, base_lighting, rng=rng
                    )
                    cand_gt = project_victim_bbox_fisheye(
                        cand_sp.v_pos, cand_sp.r_wall, max(0.015, cand_v.diameter_m * 0.5 * float(getattr(cand_v, "scale", 1.0))),
                        cand_sp.c_pos, cand_sp.c_rot, fisheye, rig.out_width, rig.out_height,
                    )
                    if cand_gt is None or (cand_gt[2] - cand_gt[0]) < 10 or (cand_gt[3] - cand_gt[1]) < 10:
                        continue
                    tile = maze.tiles.get((cand_v.col, cand_v.row, cand_v.elevation_level))
                    base_y = tile.elevation_m if tile else 0.0
                    if not _is_segment_clear_of_walls(cand_sp.c_pos, cand_sp.v_pos, wall_aabbs, base_y, maze.settings.wall_height_m):
                        continue
                    v, sp, gt_box = cand_v, cand_sp, cand_gt
                    break

                if v is None or sp is None:
                    missed += 1
                    break

                renderer.render_shadow_map(robot_model, led_pos=sp.led_pos, led_dir=sp.led_dir, lighting=sp.lighting)
                rig.render_victim_pose(renderer, sp.c_pos, sp.c_rot, robot_model, sp.led_pos, sp.led_dir, sp.lighting, fisheye)
                src_bgr = read_gl_texture_bgr(rig.victim_cam.out_tex)
                src_bgr = apply_sensor_noise(
                    src_bgr,
                    grain_sigma=sp.grain_sigma,
                    jpeg_quality=sp.jpeg_quality,
                    motion_blur_k=sp.motion_blur_k,
                    vignette_strength=sp.vignette_strength,
                    chromatic_shift_px=sp.chromatic_shift_px,
                )

                lbl = victim_label(v, group_unknown=group_unknown)
                rendered_subtype = v.subtype
                if synthesize_variations:
                    randomize_victim_in_place(v, rng=rng, vary_subtype=True, smiley_var=smiley_var)
                    if victim_items is not None and v.id in victim_items:
                        refresh_victim_gpu_material(renderer, victim_items[v.id], v)

            src_bgr, cur_flags = apply_curriculum_artifacts(src_bgr, gt_box, preset, cur_rng)
            iou = 0.0

            if roi_mode == 1:
                if gt_box is None:
                    missed += 1
                    break
                x0, y0, x1, y1 = gt_box
                bw, bh = x1 - x0, y1 - y0
                side = int(max(bw, bh) * rng.uniform(1.06, 1.24))
                cx_b = (x0 + x1) * 0.5 + rng.uniform(-0.06, 0.06) * bw
                cy_b = (y0 + y1) * 0.5 + rng.uniform(-0.06, 0.06) * bh
                rx0 = max(0, int(cx_b - side * 0.5))
                ry0 = max(0, int(cy_b - side * 0.5))
                rx1 = min(src_bgr.shape[1], int(cx_b + side * 0.5))
                ry1 = min(src_bgr.shape[0], int(cy_b + side * 0.5))
                crop = cv2.cvtColor(src_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
                if crop.size == 0:
                    missed += 1
                    break
                clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
                crop = clahe.apply(crop)
                scaled = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if min(crop.shape) >= size else cv2.INTER_LINEAR)
                if gt_bw_mode == 1:
                    _, gray = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                else:
                    gray = scaled
                if int(gray.max()) - int(gray.min()) < 8:
                    missed += 1
                    break
                iou = 1.0
                gt_valid += 1
            else:
                out_bgr = graph.evaluate(src_bgr, collect_previews=False, collect_roi_crops=True)
                roi_entry = graph.last_rois[0] if graph.last_rois else None
                if roi_mode == 0 and gt_box is not None and graph.last_rois:
                    best_entry = max(
                        graph.last_rois,
                        key=lambda r: bbox_iou(r.get("src_bbox", r["bbox"]), gt_box) if r.get("bbox") is not None else 0.0,
                    )
                    roi_entry = best_entry

                # Prefer the cropped ROI patch (instead of full 640x480 out_bgr when pipeline ends in a full-frame node)
                roi_crop = roi_entry.get("crop") if isinstance(roi_entry, dict) else None
                if roi_crop is not None and getattr(roi_crop, "size", 0) > 0:
                    crop_src = roi_crop
                elif max(out_bgr.shape[:2]) <= 160:
                    crop_src = out_bgr
                elif isinstance(roi_entry, dict) and roi_entry.get("bbox") is not None:
                    bx0, by0, bx1, by1 = roi_entry["bbox"]
                    pad_p = max(0, int(roi_pad_px))
                    crop_src = out_bgr[
                        max(0, by0 - pad_p) : min(out_bgr.shape[0], by1 + pad_p),
                        max(0, bx0 - pad_p) : min(out_bgr.shape[1], bx1 + pad_p),
                    ]
                    if crop_src.size == 0:
                        crop_src = out_bgr
                else:
                    crop_src = out_bgr

                gray = cv2.cvtColor(crop_src, cv2.COLOR_BGR2GRAY) if crop_src.ndim == 3 else crop_src
                if gray.shape != (size, size):
                    interp = cv2.INTER_AREA if min(gray.shape[:2]) >= size else cv2.INTER_LINEAR
                    gray = cv2.resize(gray, (size, size), interpolation=interp)
                if gt_bw_mode == 1:
                    _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

                if int(gray.max()) - int(gray.min()) < 8:
                    missed += 1
                    break

                if roi_mode == 0:
                    if graph.last_roi_count == 0 or not graph.last_rois:
                        if rendered_subtype.startswith("fake"):
                            if gt_box is not None:
                                x0, y0, x1, y1 = gt_box
                                cx_b, cy_b = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                                side = int(max(x1 - x0, y1 - y0) * rng.uniform(1.06, 1.24))
                                rx0 = max(0, int(cx_b - side * 0.5))
                                ry0 = max(0, int(cy_b - side * 0.5))
                                rx1 = min(src_bgr.shape[1], int(cx_b + side * 0.5))
                                ry1 = min(src_bgr.shape[0], int(cy_b + side * 0.5))
                                crop = cv2.cvtColor(src_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY) if (rx1 > rx0 and ry1 > ry0) else None
                                if crop is not None and crop.size > 0 and (int(crop.max()) - int(crop.min()) >= 8):
                                    gray = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if min(crop.shape) >= size else cv2.INTER_LINEAR)
                                else:
                                    gray, _ = generate_grayscale_fake_patch(size, rng)
                            else:
                                gray, _ = generate_grayscale_fake_patch(size, rng)
                            if gt_bw_mode == 1:
                                _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                            gt_valid += 1
                        else:
                            missed += 1
                            break
                    else:
                        roi_box = roi_entry.get("src_bbox", roi_entry.get("bbox")) if isinstance(roi_entry, dict) else None  # GT is raw-frame
                        if gt_box is not None and roi_box is not None:
                            iou = bbox_iou(roi_box, gt_box)
                        if iou >= float(iou_min):
                            gt_valid += 1
                        elif rendered_subtype.startswith("fake"):
                            gt_valid += 1
                        elif save_fp_negatives:
                            lbl = "unknown" if group_unknown else "background_fp"
                            fp_saved += 1
                        else:
                            missed += 1
                            break
                else:
                    gt_valid += 1

            if gray.ndim == 3:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
            if gray.shape != (size, size):
                gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA if min(gray.shape[:2]) >= size else cv2.INTER_LINEAR)

            cls_dir = out_dir / lbl
            cls_dir.mkdir(parents=True, exist_ok=True)
            rel_file = f"{lbl}/{start_offset + idx:05d}.png"
            cv2.imwrite(str(out_dir / rel_file), gray)

            images.append(gray)
            labels.append(lbl)
            meta_lines.append(
                json.dumps({
                    "file": rel_file,
                    "label": lbl,
                    "victim_id": v.id,
                    "type": v.type,
                    "subtype": rendered_subtype,
                    "dist_cm": round(sp.dist_m * 100.0, 2),
                    "yaw_deg": round(sp.yaw_deg, 2),
                    "surface_noise": round(sp.lighting.surface_noise, 3),
                    "grain_sigma": round(sp.grain_sigma, 2),
                    "jpeg_quality": sp.jpeg_quality,
                    "roi_count": graph.last_roi_count if roi_mode != 1 else 1,
                    "gt_iou": round(iou, 3),
                    "difficulty": preset.name,
                    "curriculum_seed": eff_cur_seed,
                    "occluded": cur_flags["occluded"],
                    "glare": cur_flags["glare"],
                    "low_contrast": cur_flags["low_contrast"],
                })
            )
        yield (idx + 1, num_samples, gt_valid, fp_saved, missed, None)

    (out_dir / "metadata.jsonl").write_text("\n".join(meta_lines) + ("\n" if meta_lines else ""), encoding="utf-8")
    _save_dataset_npz_consistent(
        out_dir, meta_lines, images, labels, append=append, target_size=size
    )
    final_res = {
        "count": len(images),
        "out_dir": str(out_dir),
        "classes": sorted(set(labels)),
        "gt_valid": gt_valid,
        "fp_saved": fp_saved,
        "missed": missed,
    }
    yield (num_samples, num_samples, gt_valid, fp_saved, missed, final_res)


def export_32x32_dataset(
    maze: MazeData,
    victims: list[VictimSpec],
    renderer: PBRRenderer,
    rig: DualFisheyeRig,
    fisheye: FisheyeParams,
    robot_model: np.ndarray,
    wall_aabbs: list[Any],
    base_lighting: LightingSettings,
    graph: VisionGraph,
    out_dir: Path,
    num_samples: int,
    pose_range: Any,
    light_var: Any,
    noise_var: Any,
    seed: int = 123,
    roi_mode: int = 0,
    gt_bw_mode: int = 1,
    save_fp_negatives: bool = True,
    synthesize_variations: bool = True,
    include_fakes: bool = True,
    synth_class_preset_idx: int = 0,
    use_studio_1wall: bool = False,
    victim_items: dict[str, GPUDrawItem] | None = None,
    difficulty: str = "medium",
    curriculum_seed: int | None = None,
    smiley_var: Any = None,
    group_unknown: bool = False,
    append: bool = False,
    size: int = 32,
) -> dict[str, Any]:
    """Render and export N labeled 32x32/64x64 samples synchronously."""
    final_res: dict[str, Any] = {}
    for _done, _tot, _gt, _fp, _miss, res in iter_export_32x32_dataset(
        maze=maze,
        victims=victims,
        renderer=renderer,
        rig=rig,
        fisheye=fisheye,
        robot_model=robot_model,
        wall_aabbs=wall_aabbs,
        base_lighting=base_lighting,
        graph=graph,
        out_dir=out_dir,
        num_samples=num_samples,
        pose_range=pose_range,
        light_var=light_var,
        noise_var=noise_var,
        seed=seed,
        roi_mode=roi_mode,
        gt_bw_mode=gt_bw_mode,
        save_fp_negatives=save_fp_negatives,
        synthesize_variations=synthesize_variations,
        include_fakes=include_fakes,
        synth_class_preset_idx=synth_class_preset_idx,
        use_studio_1wall=use_studio_1wall,
        victim_items=victim_items,
        difficulty=difficulty,
        curriculum_seed=curriculum_seed,
        smiley_var=smiley_var,
        group_unknown=group_unknown,
        append=append,
        size=size,
    ):
        if res is not None:
            final_res = res
    return final_res
