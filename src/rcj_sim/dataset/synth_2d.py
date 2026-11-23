"""Fast 2D synthetic dataset generator for smileys, cognitive rings, and grayscale fakes."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import shutil
from typing import Any

import cv2
import numpy as np

from ..render.textures import generate_victim_pbr
from .pose_sampler import SYNTH_CLASS_PRESETS, _build_synthetic_victim

_GRAY_FAKE_KINDS = (
    "letter_H",
    "letter_S",
    "letter_U",
    "letter_A",
    "letter_X",
    "letter_T",
    "letter_E",
    "letter_8",
    "triangle",
    "square",
    "diamond",
    "pentagon",
    "star",
    "cross",
    "rect_grid",
    "stripes",
    "double_ring",
    "empty_circle",
    "x_eyes",
    "one_eye",
    "tape_strip",
    "scribble",
    "multi_dots",
    "partial_arc",
    "edge_corner",
    "gaussian_blobs",
    "salt_pepper",
)


def _save_dataset_npz_consistent(
    out_dir: Path,
    meta_lines: list[str],
    new_images: list[np.ndarray],
    new_labels: list[str],
    *,
    append: bool,
    target_size: int | None = None,
) -> None:
    """Write dataset.npz so it always stays 1:1 consistent with metadata.jsonl (including append=True)."""
    npz_path = out_dir / "dataset.npz"
    if not meta_lines:
        if npz_path.exists():
            npz_path.unlink(missing_ok=True)
        return

    if not append:
        if new_images:
            np.savez_compressed(
                npz_path,
                images=np.stack(new_images, axis=0),
                labels=np.array(new_labels),
            )
        return

    # Fast path when existing dataset.npz matches existing metadata count and shape
    n_existing = len(meta_lines) - len(new_images)
    if new_images and n_existing > 0 and npz_path.exists():
        try:
            with np.load(npz_path) as prev:
                prev_imgs = prev["images"]
                prev_lbls = prev["labels"]
            if len(prev_imgs) == n_existing and prev_imgs.shape[1:] == new_images[0].shape:
                all_imgs = np.concatenate([prev_imgs, np.stack(new_images, axis=0)], axis=0)
                all_lbls = np.concatenate([prev_lbls, np.array(new_labels)], axis=0)
                np.savez_compressed(npz_path, images=all_imgs, labels=all_lbls)
                return
        except Exception:
            pass

    # Fallback: rebuild dataset.npz directly from metadata.jsonl so both files never desync
    rebuilt_imgs: list[np.ndarray] = []
    rebuilt_lbls: list[str] = []
    ref_shape: tuple[int, int] | None = (target_size, target_size) if target_size is not None else None
    for ln in meta_lines:
        rec = json.loads(ln)
        im = cv2.imread(str(out_dir / rec["file"]), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        if ref_shape is None:
            ref_shape = (int(im.shape[0]), int(im.shape[1]))
        elif im.shape[:2] != ref_shape:
            interp = cv2.INTER_AREA if min(im.shape[:2]) >= ref_shape[0] else cv2.INTER_LINEAR
            im = cv2.resize(im, (ref_shape[1], ref_shape[0]), interpolation=interp)
        rebuilt_imgs.append(im)
        rebuilt_lbls.append(str(rec["label"]))

    if rebuilt_imgs:
        np.savez_compressed(
            npz_path,
            images=np.stack(rebuilt_imgs, axis=0),
            labels=np.array(rebuilt_lbls),
        )


def _warp_crop_and_degrade_patch(
    gray_fg: np.ndarray,
    alpha: np.ndarray,
    hi: int,
    sz: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    *,
    pad0_frac: float,
    perspective_max_deg: float,
    noise_max: float,
    blur_prob: float,
    jpeg_min: int,
    bw_mode: bool,
    white_outside: bool,
    rim_pad_min: float,
    rim_pad_max: float,
    gain_min: float,
    gain_max: float,
) -> np.ndarray:
    """Shared 2D perspective warp, tight rim crop, blur, JPEG, resize, noise & threshold pipeline."""
    src_pts = np.float32([[0, 0], [hi - 1, 0], [hi - 1, hi - 1], [0, hi - 1]])
    tilt = max(0.0, min(0.22, perspective_max_deg / 130.0))
    j = hi * tilt
    pad0 = hi * pad0_frac
    dst_pts = np.float32([
        [pad0 + rng.uniform(-j, j), pad0 + rng.uniform(-j, j)],
        [hi - 1 - pad0 + rng.uniform(-j, j), pad0 + rng.uniform(-j, j)],
        [hi - 1 - pad0 + rng.uniform(-j, j), hi - 1 - pad0 + rng.uniform(-j, j)],
        [pad0 + rng.uniform(-j, j), hi - 1 - pad0 + rng.uniform(-j, j)],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_fg = cv2.warpPerspective(gray_fg, M, (hi, hi), borderMode=cv2.BORDER_CONSTANT, borderValue=245.0)
    warped_alpha = cv2.warpPerspective(alpha, M, (hi, hi), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    gain = rng.uniform(min(gain_min, gain_max), max(gain_min, gain_max))
    bias = rng.uniform(-14.0, 14.0)
    warped_fg_j = np.clip(warped_fg * gain + bias, 0.0, 255.0)
    outer_val = 255.0 if white_outside else rng.uniform(205.0, 245.0)
    comp = warped_fg_j * warped_alpha + outer_val * (1.0 - warped_alpha)

    # Scale biggest axis to the rim (matching ROI crop behavior)
    ys_nz, xs_nz = np.where(warped_alpha > 0.25)
    crop_alpha = warped_alpha
    if len(xs_nz) > 0 and len(ys_nz) > 0:
        x0, x1 = int(xs_nz.min()), int(xs_nz.max()) + 1
        y0, y1 = int(ys_nz.min()), int(ys_nz.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        pad_f = rng.uniform(min(rim_pad_min, rim_pad_max), max(rim_pad_min, rim_pad_max))
        side = max(16, int(round(max(bw, bh) * pad_f)))
        cx_b, cy_b = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        rx0 = int(round(cx_b - side * 0.5))
        ry0 = int(round(cy_b - side * 0.5))
        rx1 = rx0 + side
        ry1 = ry0 + side
        pad_l = max(0, -rx0)
        pad_t = max(0, -ry0)
        pad_r = max(0, rx1 - hi)
        pad_b = max(0, ry1 - hi)
        if pad_l or pad_t or pad_r or pad_b:
            comp_p = cv2.copyMakeBorder(
                comp.astype(np.uint8), pad_t, pad_b, pad_l, pad_r,
                cv2.BORDER_CONSTANT, value=255,
            )
            alpha_p = cv2.copyMakeBorder(
                warped_alpha, pad_t, pad_b, pad_l, pad_r,
                cv2.BORDER_CONSTANT, value=0.0,
            )
            comp = comp_p[ry0 + pad_t : ry1 + pad_t, rx0 + pad_l : rx1 + pad_l].astype(np.float32)
            crop_alpha = alpha_p[ry0 + pad_t : ry1 + pad_t, rx0 + pad_l : rx1 + pad_l]
        else:
            comp = comp[ry0:ry1, rx0:rx1]
            crop_alpha = warped_alpha[ry0:ry1, rx0:rx1]

    warped = np.clip(comp, 0.0, 255.0).astype(np.uint8)

    if rng.random() < blur_prob:
        k = rng.choice((3, 5))
        warped = cv2.GaussianBlur(warped, (k, k), rng.uniform(0.4, 1.3))

    if jpeg_min < 98 and rng.random() < 0.45:
        q = rng.randint(max(30, int(jpeg_min)), 96)
        ok, enc = cv2.imencode(".jpg", warped, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            if dec is not None:
                warped = dec

    patch = cv2.resize(warped, (sz, sz), interpolation=cv2.INTER_AREA)
    alpha_sz = cv2.resize(crop_alpha, (sz, sz), interpolation=cv2.INTER_AREA)
    sigma = rng.uniform(0.5, max(1.0, float(noise_max)))
    patch = np.clip(patch.astype(np.float32) + np_rng.normal(0.0, sigma, patch.shape), 0.0, 255.0).astype(np.uint8)
    if white_outside:
        patch[alpha_sz < 0.15] = 255
    if bw_mode:
        _, patch = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return patch


def generate_grayscale_fake_patch(
    size: int,
    rng: random.Random,
    white_bg_prob: float = 0.50,
    noise_max: float = 11.0,
    blur_prob: float = 0.65,
) -> tuple[np.ndarray, str]:
    """Synthesize a realistic 32x32 or 64x64 grayscale invalid-geometry/confuser patch."""
    sz = max(16, int(size))
    hi_sz = 128
    np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))

    for _attempt in range(8):
        kind = rng.choice(_GRAY_FAKE_KINDS)
        use_white_rim = rng.random() < white_bg_prob
        if use_white_rim:
            bg_val = 255
            fg_val = rng.randint(15, 115)
            canvas = np.full((hi_sz, hi_sz), 255, dtype=np.uint8)
        else:
            bg_val = rng.randint(120, 240) if rng.random() < 0.72 else rng.randint(25, 105)
            fg_val = rng.randint(15, 90) if bg_val > 115 else rng.randint(155, 245)
            if abs(bg_val - fg_val) < 45:
                fg_val = 25 if bg_val > 128 else 230

            yy, xx = np.mgrid[0:hi_sz, 0:hi_sz].astype(np.float32) / float(hi_sz)
            gx = rng.uniform(-28.0, 28.0)
            gy = rng.uniform(-28.0, 28.0)
            canvas = np.clip(bg_val + gx * (xx - 0.5) + gy * (yy - 0.5), 0.0, 255.0).astype(np.uint8)

        cx = int(hi_sz * rng.uniform(0.38, 0.62))
        cy = int(hi_sz * rng.uniform(0.38, 0.62))
        rad = int(hi_sz * rng.uniform(0.22, 0.42))
        thk = max(2, int(hi_sz * rng.uniform(0.035, 0.09)))

        if kind.startswith("letter_"):
            ch = kind.split("_", 1)[1]
            scale = rng.uniform(1.8, 3.3)
            l_thk = max(3, int(rng.uniform(4, 10)))
            (tw, th_t), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, scale, l_thk)
            tx = cx - tw // 2
            ty = cy + th_t // 2
            cv2.putText(canvas, ch, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, int(fg_val), l_thk, cv2.LINE_AA)
        elif kind == "triangle":
            ang0 = rng.uniform(0.0, math.tau)
            pts = np.array(
                [[int(cx + rad * math.cos(ang0 + i * math.tau / 3.0)), int(cy + rad * math.sin(ang0 + i * math.tau / 3.0))] for i in range(3)],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts], True, int(fg_val), thk, cv2.LINE_AA)
        elif kind in ("square", "diamond", "pentagon"):
            sides = 4 if kind in ("square", "diamond") else 5
            ang0 = (math.pi / 4.0 if kind == "square" else 0.0) + rng.uniform(-0.35, 0.35)
            pts = np.array(
                [[int(cx + rad * math.cos(ang0 + i * math.tau / sides)), int(cy + rad * math.sin(ang0 + i * math.tau / sides))] for i in range(sides)],
                dtype=np.int32,
            )
            if rng.random() < 0.35:
                cv2.fillPoly(canvas, [pts], int(fg_val), cv2.LINE_AA)
            else:
                cv2.polylines(canvas, [pts], True, int(fg_val), thk, cv2.LINE_AA)
        elif kind == "star":
            ang0 = rng.uniform(0.0, math.tau)
            pts_l = []
            for i in range(10):
                r_i = rad if i % 2 == 0 else int(rad * 0.45)
                a_i = ang0 + i * math.pi / 5.0
                pts_l.append([int(cx + r_i * math.cos(a_i)), int(cy + r_i * math.sin(a_i))])
            cv2.polylines(canvas, [np.array(pts_l, dtype=np.int32)], True, int(fg_val), thk, cv2.LINE_AA)
        elif kind == "cross":
            cv2.line(canvas, (cx - rad, cy), (cx + rad, cy), int(fg_val), thk * 2, cv2.LINE_AA)
            cv2.line(canvas, (cx, cy - rad), (cx, cy + rad), int(fg_val), thk * 2, cv2.LINE_AA)
        elif kind == "rect_grid":
            step = rng.randint(18, 28)
            for g in range(12, hi_sz - 12, step):
                cv2.line(canvas, (g, 12), (g, hi_sz - 12), int(fg_val), max(2, thk // 2))
                cv2.line(canvas, (12, g), (hi_sz - 12, g), int(fg_val), max(2, thk // 2))
        elif kind == "stripes":
            step = rng.randint(16, 28)
            for s_y in range(-hi_sz, hi_sz * 2, step):
                cv2.line(canvas, (0, s_y), (hi_sz, s_y + rng.randint(-40, 40)), int(fg_val), max(3, thk))
        elif kind == "double_ring":
            cv2.circle(canvas, (cx, cy), rad, int(fg_val), thk, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), max(8, int(rad * 0.55)), int(fg_val), thk, cv2.LINE_AA)
        elif kind == "empty_circle":
            cv2.circle(canvas, (cx, cy), rad, int(fg_val), thk, cv2.LINE_AA)
        elif kind == "x_eyes":
            cv2.circle(canvas, (cx, cy), rad, int(fg_val), thk, cv2.LINE_AA)
            ex_off = int(rad * 0.36)
            ey = cy - int(rad * 0.2)
            es = max(5, int(rad * 0.16))
            for ex in (cx - ex_off, cx + ex_off):
                cv2.line(canvas, (ex - es, ey - es), (ex + es, ey + es), int(fg_val), max(2, thk - 1), cv2.LINE_AA)
                cv2.line(canvas, (ex - es, ey + es), (ex + es, ey - es), int(fg_val), max(2, thk - 1), cv2.LINE_AA)
        elif kind == "one_eye":
            cv2.circle(canvas, (cx, cy), rad, int(fg_val), thk, cv2.LINE_AA)
            cv2.circle(canvas, (cx + rng.randint(-10, 10), cy - int(rad * 0.2)), max(4, int(rad * 0.16)), int(fg_val), -1, cv2.LINE_AA)
        elif kind == "tape_strip":
            ang = rng.uniform(0.0, math.pi)
            dx = int(math.cos(ang) * rad * 1.4)
            dy = int(math.sin(ang) * rad * 1.4)
            cv2.line(canvas, (cx - dx, cy - dy), (cx + dx, cy + dy), int(fg_val), max(8, thk * 3), cv2.LINE_AA)
        elif kind == "scribble":
            pts_s = np.array([[rng.randint(14, hi_sz - 14), rng.randint(14, hi_sz - 14)] for _ in range(rng.randint(5, 9))], dtype=np.int32)
            cv2.polylines(canvas, [pts_s], False, int(fg_val), max(2, thk), cv2.LINE_AA)
        elif kind == "multi_dots":
            for _ in range(rng.randint(4, 11)):
                cv2.circle(canvas, (rng.randint(16, hi_sz - 16), rng.randint(16, hi_sz - 16)), rng.randint(4, 11), int(fg_val), -1, cv2.LINE_AA)
        elif kind == "partial_arc":
            cv2.ellipse(canvas, (cx, cy), (rad, rad), rng.uniform(0, 360), 0, rng.randint(95, 240), int(fg_val), thk, cv2.LINE_AA)
        elif kind == "edge_corner":
            split_x = rng.randint(32, hi_sz - 32)
            split_y = rng.randint(32, hi_sz - 32)
            canvas[:split_y, :split_x] = int(fg_val)
        elif kind == "gaussian_blobs":
            for _ in range(rng.randint(3, 6)):
                bx, by = rng.randint(20, hi_sz - 20), rng.randint(20, hi_sz - 20)
                cv2.circle(canvas, (bx, by), rng.randint(10, 26), int(fg_val), -1)
            canvas = cv2.GaussianBlur(canvas, (15, 15), 4.0)
        elif kind in ("cognitive_rings", "cognitive_rings_4"):
            n_rings = 4 if kind == "cognitive_rings_4" else 5
            ring_grays = [32, 76, 128, 175, 222]
            for ri in range(n_rings):
                r_i = max(4, int(rad * (1.0 - ri * (0.22 if n_rings == 4 else 0.18))))
                col_i = rng.choice(ring_grays)
                cv2.circle(canvas, (cx, cy), r_i, int(col_i), -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), r_i, 25, 2, cv2.LINE_AA)
        else:  # salt_pepper
            mask_sp = np_rng.random((hi_sz, hi_sz))
            canvas[mask_sp < 0.08] = int(fg_val)
            canvas[mask_sp > 0.92] = int(bg_val)

        rot_deg = rng.uniform(-180.0, 180.0)
        M = cv2.getRotationMatrix2D((hi_sz * 0.5, hi_sz * 0.5), rot_deg, rng.uniform(0.85, 1.15))
        canvas = cv2.warpAffine(
            canvas, M, (hi_sz, hi_sz),
            borderMode=cv2.BORDER_CONSTANT if use_white_rim else cv2.BORDER_REPLICATE,
            borderValue=255,
        )

        if rng.random() < blur_prob:
            k = rng.choice((3, 5))
            canvas = cv2.GaussianBlur(canvas, (k, k), rng.uniform(0.5, 1.4))
        patch = cv2.resize(canvas, (sz, sz), interpolation=cv2.INTER_AREA)
        sigma = rng.uniform(0.5, max(1.0, float(noise_max)))
        noise = np_rng.normal(0.0, sigma, patch.shape).astype(np.float32)
        patch = np.clip(patch.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
        if use_white_rim:
            yy_s, xx_s = np.mgrid[0:sz, 0:sz].astype(np.float32)
            r_s = np.sqrt((xx_s - (sz - 1) * 0.5) ** 2 + (yy_s - (sz - 1) * 0.5) ** 2)
            patch[r_s > sz * 0.47] = 255

        if int(patch.max()) - int(patch.min()) >= 10:
            return patch, kind
    return patch, kind


def generate_grayscale_fakes_into_dataset(
    out_dir: Path,
    count: int,
    size: int = 32,
    seed: int = 12345,
    label: str = "unknown",
) -> dict[str, Any]:
    """Directly generate N grayscale (32x32 or 64x64) invalid-geometry fake PNGs into a dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cls_dir = out_dir / label
    cls_dir.mkdir(parents=True, exist_ok=True)

    meta_file = out_dir / "metadata.jsonl"
    existing_lines: list[str] = []
    if meta_file.exists():
        existing_lines = [ln for ln in meta_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    start_idx = len(existing_lines)
    rng = random.Random(int(seed))
    new_lines: list[str] = []
    new_images: list[np.ndarray] = []
    new_labels: list[str] = []
    for i in range(int(count)):
        patch, kind = generate_grayscale_fake_patch(size, rng)
        fname = f"gray_fake_{start_idx + i:05d}.png"
        rel_file = f"{label}/{fname}"
        cv2.imwrite(str(out_dir / rel_file), patch)
        new_images.append(patch)
        new_labels.append(label)
        new_lines.append(
            json.dumps({
                "file": rel_file,
                "label": label,
                "victim_id": f"gray_fake_{start_idx + i:05d}",
                "type": "synthetic_gray_fake",
                "subtype": kind,
                "size": int(size),
            })
        )

    all_lines = existing_lines + new_lines
    meta_file.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
    _save_dataset_npz_consistent(
        out_dir, all_lines, new_images, new_labels,
        append=bool(existing_lines), target_size=int(size),
    )

    return {
        "added": int(count),
        "total": len(all_lines),
        "size": int(size),
        "label": label,
        "out_dir": str(out_dir),
    }


def generate_synthetic_2d_smiley_patch(
    subtype: str,
    size: int,
    rng: random.Random,
    smiley_var: Any = None,
    perspective_max_deg: float = 28.0,
    noise_max: float = 10.0,
    blur_prob: float = 0.60,
    jpeg_min: int = 55,
    bw_mode: bool = False,
    white_outside: bool = True,
    rim_pad_min: float = 1.01,
    rim_pad_max: float = 1.05,
    gain_min: float = 0.78,
    gain_max: float = 1.18,
) -> np.ndarray:
    """Render a realistic 32x32/64x64 grayscale (or Otsu BW) smiley patch without 3D/ROI."""
    sz = max(16, int(size))
    hi = 128
    np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))
    yy_m, xx_m = np.mgrid[0:hi, 0:hi].astype(np.float32)
    dist_c = np.sqrt((xx_m - (hi * 0.5)) ** 2 + (yy_m - (hi * 0.5)) ** 2)

    for _attempt in range(8):
        v = _build_synthetic_victim(
            0, 0, 0, "north", subtype, 0.30, 0.15, rng, smiley_var=smiley_var
        )
        rgba = generate_victim_pbr(v, size=hi).albedo
        bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        gray_fg = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

        sw_px = max(2.0, float(v.style.stroke_width) * (hi / 128.0))
        r_disc = hi * 0.38 + sw_px * 0.40
        alpha_circ = np.clip((r_disc + 0.8 - dist_c) / 1.6, 0.0, 1.0)
        alpha = (rgba[:, :, 3].astype(np.float32) / 255.0) * alpha_circ

        patch = _warp_crop_and_degrade_patch(
            gray_fg, alpha, hi, sz, rng, np_rng,
            pad0_frac=0.08,
            perspective_max_deg=perspective_max_deg,
            noise_max=noise_max,
            blur_prob=blur_prob,
            jpeg_min=jpeg_min,
            bw_mode=bw_mode,
            white_outside=white_outside,
            rim_pad_min=rim_pad_min,
            rim_pad_max=rim_pad_max,
            gain_min=gain_min,
            gain_max=gain_max,
        )
        if int(patch.max()) - int(patch.min()) >= 10:
            return patch
    return patch


def generate_synthetic_2d_cognitive_patch(
    size: int,
    rng: random.Random,
    perspective_max_deg: float = 28.0,
    noise_max: float = 10.0,
    blur_prob: float = 0.60,
    jpeg_min: int = 55,
    bw_mode: bool = False,
    white_outside: bool = True,
    rim_pad_min: float = 1.01,
    rim_pad_max: float = 1.05,
    gain_min: float = 0.78,
    gain_max: float = 1.18,
    combo_idx: int | None = None,
) -> tuple[np.ndarray, int]:
    """Render a 5cm cognitive target (1-5 random B/G/Bu/Y/R rings) with white exterior & rim scaling."""
    sz = max(16, int(size))
    hi = 128
    np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))
    cog_colors_bgr = [
        (33, 33, 33),      # black #212121
        (60, 142, 56),     # green #388e3c
        (210, 118, 25),    # blue  #1976d2
        (45, 192, 251),    # yellow #fbc02d
        (47, 47, 211),     # red   #d32f2f
    ]
    yy_m, xx_m = np.mgrid[0:hi, 0:hi].astype(np.float32)
    dist_c = np.sqrt((xx_m - (hi * 0.5)) ** 2 + (yy_m - (hi * 0.5)) ** 2)
    cx, cy = hi // 2, hi // 2
    max_r = int(hi * 0.43)
    alpha = np.clip((max_r + 1.0 - dist_c) / 1.6, 0.0, 1.0)

    for _attempt in range(8):
        if combo_idx is not None:
            n_rings = (combo_idx % 5) + 1
            if n_rings == 1:
                chosen_cols = [cog_colors_bgr[(combo_idx // 5) % len(cog_colors_bgr)]]
            else:
                chosen_cols = [rng.choice(cog_colors_bgr) for _ in range(n_rings)]
        else:
            n_rings = rng.randint(1, 5)
            chosen_cols = [rng.choice(cog_colors_bgr) for _ in range(n_rings)]

        bgr = np.full((hi, hi, 3), 245, dtype=np.uint8)
        step = max_r / max(n_rings, 1)
        for ri, col_bgr in enumerate(chosen_cols):
            r_i = max(4, int(round(max_r - ri * step)))
            cv2.circle(bgr, (cx, cy), r_i, col_bgr, -1, cv2.LINE_AA)

        gray_fg = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        patch = _warp_crop_and_degrade_patch(
            gray_fg, alpha, hi, sz, rng, np_rng,
            pad0_frac=0.06,
            perspective_max_deg=perspective_max_deg,
            noise_max=noise_max,
            blur_prob=blur_prob,
            jpeg_min=jpeg_min,
            bw_mode=bw_mode,
            white_outside=white_outside,
            rim_pad_min=rim_pad_min,
            rim_pad_max=rim_pad_max,
            gain_min=gain_min,
            gain_max=gain_max,
        )
        if int(patch.max()) - int(patch.min()) >= 10:
            return patch, n_rings
    return patch, n_rings


def iter_generate_fast_2d_dataset(
    out_dir: Path,
    num_samples: int,
    size: int = 32,
    seed: int = 123,
    class_preset_idx: int = 0,
    smiley_var: Any = None,
    group_unknown: bool = True,
    bw_mode: bool = False,
    perspective_max_deg: float = 28.0,
    noise_max: float = 10.0,
    append: bool = False,
    white_outside: bool = True,
    fake_white_ratio: float = 0.50,
    rim_pad_min: float = 1.01,
    rim_pad_max: float = 1.05,
    blur_prob: float = 0.60,
    jpeg_min: int = 55,
    gain_min: float = 0.78,
    gain_max: float = 1.18,
):
    """Incrementally generate a Fast 2D 32x32/64x64 dataset, yielding progress tuples."""
    if not append and out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_file = out_dir / "metadata.jsonl"
    existing_lines: list[str] = []
    if append and meta_file.exists():
        existing_lines = [ln for ln in meta_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if 0 <= class_preset_idx < len(SYNTH_CLASS_PRESETS):
        pool = list(SYNTH_CLASS_PRESETS[class_preset_idx][1])
    else:
        pool = ["happy", "sad", "neutral", "__random_unknown__"]

    rng = random.Random(int(seed))
    start_idx = len(existing_lines)
    new_lines: list[str] = []
    images: list[np.ndarray] = []
    labels: list[str] = []
    cog_idx = 0

    for i in range(int(num_samples)):
        sub = pool[i % len(pool)]
        if sub == "__cognitive__":
            patch, n_rings = generate_synthetic_2d_cognitive_patch(
                size=size,
                rng=rng,
                perspective_max_deg=perspective_max_deg,
                noise_max=noise_max,
                blur_prob=blur_prob,
                jpeg_min=jpeg_min,
                bw_mode=bw_mode,
                white_outside=white_outside,
                rim_pad_min=rim_pad_min,
                rim_pad_max=rim_pad_max,
                gain_min=gain_min,
                gain_max=gain_max,
                combo_idx=cog_idx,
            )
            cog_idx += 1
            lbl = "cognitive"
            kind = f"cognitive_{n_rings}rings"
            src_type = "synthetic_2d_cognitive"
        elif sub == "__random_unknown__" or sub.startswith("fake"):
            patch, kind = generate_grayscale_fake_patch(
                size, rng, white_bg_prob=fake_white_ratio, noise_max=noise_max, blur_prob=blur_prob
            )
            if bw_mode:
                _, patch = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            lbl = "unknown" if group_unknown else (kind if kind.startswith("fake_") else f"fake_{kind}")
            src_type = "synthetic_gray_fake"
        else:
            patch = generate_synthetic_2d_smiley_patch(
                sub,
                size=size,
                rng=rng,
                smiley_var=smiley_var,
                perspective_max_deg=perspective_max_deg,
                noise_max=noise_max,
                blur_prob=blur_prob,
                jpeg_min=jpeg_min,
                bw_mode=bw_mode,
                white_outside=white_outside,
                rim_pad_min=rim_pad_min,
                rim_pad_max=rim_pad_max,
                gain_min=gain_min,
                gain_max=gain_max,
            )
            lbl = sub
            kind = sub
            src_type = "synthetic_2d_smiley"

        cls_dir = out_dir / lbl
        cls_dir.mkdir(parents=True, exist_ok=True)
        rel_file = f"{lbl}/fast2d_{start_idx + i:05d}.png"
        cv2.imwrite(str(out_dir / rel_file), patch)
        images.append(patch)
        labels.append(lbl)
        new_lines.append(
            json.dumps({
                "file": rel_file,
                "label": lbl,
                "victim_id": f"fast2d_{start_idx + i:05d}",
                "type": src_type,
                "subtype": kind,
                "size": int(size),
            })
        )
        yield (i + 1, int(num_samples), i + 1, 0, 0, None)

    all_lines = existing_lines + new_lines
    meta_file.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
    _save_dataset_npz_consistent(
        out_dir, all_lines, images, labels, append=append, target_size=int(size)
    )
    final_res = {
        "added": int(num_samples),
        "total": len(all_lines),
        "size": int(size),
        "classes": sorted(set(labels)),
        "out_dir": str(out_dir),
    }
    yield (int(num_samples), int(num_samples), int(num_samples), 0, 0, final_res)


def generate_fast_2d_dataset(
    out_dir: Path,
    num_samples: int,
    size: int = 32,
    seed: int = 123,
    class_preset_idx: int = 0,
    smiley_var: Any = None,
    group_unknown: bool = True,
    bw_mode: bool = False,
    perspective_max_deg: float = 28.0,
    noise_max: float = 10.0,
    append: bool = False,
    white_outside: bool = True,
    fake_white_ratio: float = 0.50,
    rim_pad_min: float = 1.01,
    rim_pad_max: float = 1.05,
    blur_prob: float = 0.60,
    jpeg_min: int = 55,
    gain_min: float = 0.78,
    gain_max: float = 1.18,
) -> dict[str, Any]:
    """Generate a full labeled 32x32/64x64 dataset directly in 2D without 3D rendering or ROI."""
    final_res: dict[str, Any] = {}
    for _done, _tot, _gt, _fp, _miss, res in iter_generate_fast_2d_dataset(
        out_dir=out_dir,
        num_samples=num_samples,
        size=size,
        seed=seed,
        class_preset_idx=class_preset_idx,
        smiley_var=smiley_var,
        group_unknown=group_unknown,
        bw_mode=bw_mode,
        perspective_max_deg=perspective_max_deg,
        noise_max=noise_max,
        append=append,
        white_outside=white_outside,
        fake_white_ratio=fake_white_ratio,
        rim_pad_min=rim_pad_min,
        rim_pad_max=rim_pad_max,
        blur_prob=blur_prob,
        jpeg_min=jpeg_min,
        gain_min=gain_min,
        gain_max=gain_max,
    ):
        if res is not None:
            final_res = res
    return final_res
