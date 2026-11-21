"""Sensor noise augmentation and ModernGL <-> OpenCV BGR texture interop."""

from __future__ import annotations

import cv2
import moderngl
import numpy as np

from .registry import ensure_bgr


def apply_sensor_noise(
    bgr: np.ndarray,
    grain_sigma: float = 0.0,
    jpeg_quality: int = 100,
    motion_blur_k: int = 0,
    vignette_strength: float = 0.0,
    chromatic_shift_px: float = 0.0,
) -> np.ndarray:
    """Apply optional motion blur, chromatic aberration, vignette, Gaussian grain, and JPEG artifacts."""
    out = bgr
    if motion_blur_k >= 3:
        k = int(motion_blur_k) | 1
        ang = float(np.random.uniform(0.0, 180.0))
        ker = np.zeros((k, k), dtype=np.float32)
        ker[k // 2, :] = 1.0
        rot_m = cv2.getRotationMatrix2D((k * 0.5 - 0.5, k * 0.5 - 0.5), ang, 1.0)
        ker = cv2.warpAffine(ker, rot_m, (k, k))
        s = float(ker.sum())
        if s > 1e-6:
            ker /= s
            out = cv2.filter2D(out, -1, ker)

    if chromatic_shift_px > 0.1 and out.ndim == 3 and out.shape[2] == 3:
        dx = int(round(chromatic_shift_px))
        if dx >= 1:
            b, g, r = cv2.split(out)
            r_shift = np.roll(r, dx, axis=1)
            b_shift = np.roll(b, -dx, axis=1)
            out = cv2.merge([b_shift, g, r_shift])

    if vignette_strength > 0.01:
        h, w = out.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        nx = (xx - w * 0.5) / max(w * 0.5, 1.0)
        ny = (yy - h * 0.5) / max(h * 0.5, 1.0)
        r2 = nx * nx + ny * ny
        vig = np.clip(1.0 - vignette_strength * r2 * 0.65, 0.25, 1.0).astype(np.float32)
        if out.ndim == 3:
            vig = vig[:, :, None]
        out = np.clip(out.astype(np.float32) * vig, 0, 255).astype(np.uint8)

    if grain_sigma > 0.05:
        noise = np.random.normal(0.0, grain_sigma, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if 1 <= jpeg_quality < 99:
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out


def read_gl_texture_bgr(tex: moderngl.Texture) -> np.ndarray:
    """Read a ModernGL RGBA texture into a top-down BGR uint8 numpy array."""
    w, h = tex.size
    raw = np.frombuffer(tex.read(), dtype=np.uint8).reshape((h, w, 4))
    return cv2.cvtColor(raw[::-1], cv2.COLOR_RGBA2BGR)


def upload_bgr_to_gl_texture(
    ctx: moderngl.Context,
    tex: moderngl.Texture | None,
    bgr: np.ndarray,
) -> moderngl.Texture:
    """Upload a top-down BGR/Gray uint8 array into a reusable RGBA ModernGL texture."""
    img_bgr = ensure_bgr(bgr)
    h, w = img_bgr.shape[:2]
    rgba = np.ascontiguousarray(cv2.cvtColor(img_bgr[::-1], cv2.COLOR_BGR2RGBA))
    filt = (moderngl.NEAREST, moderngl.NEAREST) if (w <= 64 and h <= 64) else (moderngl.LINEAR, moderngl.LINEAR)
    if tex is None or tex.size != (w, h):
        if tex is not None:
            tex.release()
        tex = ctx.texture((w, h), 4, rgba)
        tex.filter = filt
    else:
        tex.filter = filt
        tex.write(rgba)
    return tex
