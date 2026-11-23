"""Synthetic checkerboard photos from KNOWN intrinsics (fisheye Kannala-Brandt or pinhole), for calibration tests.

Each output pixel is back-projected through the true camera model onto the board plane (pose R, t) and the board
texture is sampled there, so the images contain exactly the distortion the model describes.
"""

from __future__ import annotations

import cv2
import numpy as np

PPS = 48  # texture pixels per square


def board_texture(cols: int, rows: int) -> tuple[np.ndarray, int]:
    """(cols+1)x(rows+1) squares with a one-square white margin; returns (image, margin_px)."""
    sq = PPS
    h, w = (rows + 3) * sq, (cols + 3) * sq
    img = np.full((h, w), 235, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                x, y = sq + c * sq, sq + r * sq
                img[y : y + sq, x : x + sq] = 20
    return img, sq


def render_view(
    size: tuple[int, int], k: np.ndarray, d: np.ndarray, rvec, tvec, cols: int, rows: int, square_m: float, model: str
) -> np.ndarray:
    w, h = size
    tex, margin = board_texture(cols, rows)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pts = np.stack([u, v], -1).reshape(-1, 1, 2)
    if model == "fisheye":
        n = cv2.fisheye.undistortPoints(pts, k, d.reshape(4, 1)).reshape(-1, 2)
    else:
        n = cv2.undistortPoints(pts, k, d.reshape(-1, 1), None, np.eye(3), np.eye(3), (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 60, 1e-12)).reshape(-1, 2)
    rays = np.concatenate([n, np.ones((n.shape[0], 1))], 1)  # camera frame, z = 1
    rot, _ = cv2.Rodrigues(np.asarray(rvec, np.float64))
    t = np.asarray(tvec, np.float64).reshape(3)
    # board frame: X_b = R^T (lam * ray - t); z_b = 0
    rt = rot.T
    lam = (rt @ t)[2] / (rays @ rt.T)[:, 2]
    xb = (rt @ (rays * lam[:, None]).T).T - (rt @ t)[None, :]
    # board origin = first inner corner; texture pixel of inner corner (0,0) is (2 margin, 2 margin)
    tx = (xb[:, 0] / square_m) * PPS + 2 * margin
    ty = (xb[:, 1] / square_m) * PPS + 2 * margin
    valid = (lam > 0) & np.isfinite(tx)
    mapx = np.where(valid, tx, -1).astype(np.float32).reshape(h, w)
    mapy = np.where(valid, ty, -1).astype(np.float32).reshape(h, w)
    out = cv2.remap(tex, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=200)
    return out


def poses(n: int, dist: float = 0.34, seed: int = 3, spread: float = 0.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Varied board poses (tilts up to ~35 deg). ``spread`` (metres) moves the board around the field of view; without it
    the board stays near the optical axis, which leaves the higher fisheye coefficients poorly determined."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        rv = np.array([rng.uniform(-0.55, 0.55), rng.uniform(-0.55, 0.55), rng.uniform(-0.3, 0.3)])
        # board centre ahead of the camera, offset sideways
        tv = np.array([rng.uniform(-0.06, 0.02) - 0.1, rng.uniform(-0.05, 0.03) - 0.07, dist * rng.uniform(0.85, 1.2)])
        tv[:2] += rng.uniform(-spread, spread, size=2)
        out.append((rv, tv))
    return out


def make_set(
    directory, n: int, size=(640, 480), model: str = "fisheye", cols: int = 9, rows: int = 6, square_mm: float = 25.0,
    k=None, d=None, seed: int = 3, dist: float = 0.22, spread: float = 0.2,
):
    from pathlib import Path

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if k is None:
        k = np.array([[200.0, 0, size[0] / 2 + 6], [0, 200.0, size[1] / 2 - 4], [0, 0, 1]])
    if d is None:
        d = np.array([-0.03, 0.01, -0.004, 0.001]) if model == "fisheye" else np.array([-0.08, 0.03, 0.0005, -0.0004])
    saved = 0
    for rv, tv in poses(4 * n, dist=dist, seed=seed, spread=spread):  # keep the first n views where the whole board is visible
        img = render_view(size, k, d, rv, tv, cols, rows, square_mm * 0.001, model)
        ok, _ = cv2.findChessboardCorners(img, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            continue
        cv2.imwrite(str(directory / f"board_{saved:03d}.png"), img)
        saved += 1
        if saved == n:
            break
    assert saved == n, f"only {saved} of {n} detectable views"
    return k, d
