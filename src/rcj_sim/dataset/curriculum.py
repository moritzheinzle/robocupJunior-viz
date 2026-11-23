"""Curriculum difficulty presets, visual artifact injectors, and IoU helpers."""

from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np


@dataclass(frozen=True)
class CurriculumPreset:
    """Difficulty curriculum parameters for victim & decoy generation."""

    name: str
    yaw_max_deg: float
    occlusion_prob: float
    occlusion_max_frac: float
    glare_prob: float
    glare_strength: float
    low_contrast_prob: float
    decoy_prob: float


DIFFICULTY_CURRICULA: dict[str, CurriculumPreset] = {
    "off": CurriculumPreset("off", 24.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "easy": CurriculumPreset("easy", 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10),
    "medium": CurriculumPreset("medium", 22.0, 0.25, 0.22, 0.25, 0.45, 0.25, 0.25),
    "hard": CurriculumPreset("hard", 36.0, 0.55, 0.38, 0.55, 0.85, 0.50, 0.40),
}


def apply_curriculum_artifacts(
    src_bgr: np.ndarray,
    gt_box: tuple[int, int, int, int] | None,
    preset: CurriculumPreset,
    rng: random.Random,
) -> tuple[np.ndarray, dict[str, bool]]:
    """Apply curriculum partial occlusion, LED glare, and low-contrast attenuation."""
    flags = {"occluded": False, "glare": False, "low_contrast": False}
    if gt_box is None or preset.name == "off":
        return src_bgr, flags

    h, w = src_bgr.shape[:2]
    x0 = max(0, min(w - 1, int(gt_box[0])))
    y0 = max(0, min(h - 1, int(gt_box[1])))
    x1 = max(x0 + 1, min(w, int(gt_box[2])))
    y1 = max(y0 + 1, min(h, int(gt_box[3])))
    bw, bh = x1 - x0, y1 - y0
    if bw < 4 or bh < 4:
        return src_bgr, flags

    out = src_bgr.copy()

    if preset.low_contrast_prob > 0.0 and rng.random() < preset.low_contrast_prob:
        roi = out[y0:y1, x0:x1].astype(np.float32)
        mean_val = float(roi.mean())
        alpha = rng.uniform(0.35, 0.60)
        out[y0:y1, x0:x1] = np.clip(mean_val + (roi - mean_val) * alpha, 0, 255).astype(np.uint8)
        flags["low_contrast"] = True

    if preset.occlusion_prob > 0.0 and rng.random() < preset.occlusion_prob:
        frac = rng.uniform(0.10, max(0.12, preset.occlusion_max_frac))
        side = rng.choice(["left", "right", "top", "bottom"])
        shade = rng.randint(18, 65)
        if side == "left":
            ox1 = min(x1, x0 + max(1, int(bw * frac)))
            out[y0:y1, x0:ox1] = shade
        elif side == "right":
            ox0 = max(x0, x1 - max(1, int(bw * frac)))
            out[y0:y1, ox0:x1] = shade
        elif side == "top":
            oy1 = min(y1, y0 + max(1, int(bh * frac)))
            out[y0:oy1, x0:x1] = shade
        else:
            oy0 = max(y0, y1 - max(1, int(bh * frac)))
            out[oy0:y1, x0:x1] = shade
        flags["occluded"] = True

    if preset.glare_prob > 0.0 and rng.random() < preset.glare_prob:
        gx = rng.uniform(x0 + 0.2 * bw, x1 - 0.2 * bw)
        gy = rng.uniform(y0 + 0.2 * bh, y1 - 0.2 * bh)
        sigma = max(2.0, 0.24 * max(bw, bh))
        yy, xx = np.ogrid[y0:y1, x0:x1]
        spot = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sigma * sigma))
        boost = (spot[..., None] * (255.0 * preset.glare_strength)).astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1].astype(np.float32) + boost, 0, 255).astype(np.uint8)
        flags["glare"] = True

    return out, flags


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / max(area_a + area_b - inter, 1e-6)
