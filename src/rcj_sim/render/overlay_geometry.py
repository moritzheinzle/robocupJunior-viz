"""Pure numpy geometry for the 3D debug overlays (no GL): soft ribbons, discs, quads, dashes.

Every helper returns triangles as float32 ``(n, 9)`` rows ``pos(3) rgba(4) uv(2)``. The fragment shader fades the
alpha with ``length(uv)`` so ribbons (``uv = (+-1, 0)``) get soft edges, discs (``uv = corner``) get round edges and
flat quads (``uv = 0``) stay solid.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

VERT_FLOATS = 9
_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)
_EMPTY = np.empty((0, VERT_FLOATS), dtype=np.float32)


def empty() -> np.ndarray:
    return _EMPTY


def concat(parts: Sequence[np.ndarray]) -> np.ndarray:
    """Concatenate non-empty vertex arrays, returning ``empty()`` when none have vertices."""
    non_empty = [p for p in parts if len(p)]
    return np.concatenate(non_empty) if non_empty else _EMPTY


def _col(c: tuple[float, ...] | np.ndarray, n: int) -> np.ndarray:
    a = np.asarray(c, dtype=np.float32)
    return np.broadcast_to(a, (n, 4)) if a.ndim == 1 else a


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _pack(pos: np.ndarray, rgba: np.ndarray, uv: np.ndarray) -> np.ndarray:
    out = np.empty((pos.shape[0], VERT_FLOATS), dtype=np.float32)
    out[:, 0:3] = pos
    out[:, 3:7] = rgba
    out[:, 7:9] = uv
    return out


def screen_width(cam_pos: np.ndarray, point: np.ndarray, px: float, vp_h: int, fov_deg: float = 48.0) -> float:
    """World width that covers ``px`` pixels at ``point`` for a camera at ``cam_pos``."""
    dist = float(np.linalg.norm(np.asarray(point, dtype=np.float32) - cam_pos))
    return px * dist * 2.0 * math.tan(math.radians(fov_deg) * 0.5) / max(vp_h, 1)


def ribbons(
    p0: np.ndarray,
    p1: np.ndarray,
    width: float | np.ndarray,
    c0: tuple[float, ...] | np.ndarray,
    c1: tuple[float, ...] | np.ndarray,
    cam_pos: np.ndarray | None = None,
) -> np.ndarray:
    """Quads along ``p0 -> p1`` with a colour gradient. Camera-facing when ``cam_pos`` is given, else flat on the floor."""
    p0 = np.atleast_2d(np.asarray(p0, dtype=np.float32))
    p1 = np.atleast_2d(np.asarray(p1, dtype=np.float32))
    n = p0.shape[0]
    if n == 0:
        return _EMPTY
    d = p1 - p0
    ref = _UP if cam_pos is None else (cam_pos - 0.5 * (p0 + p1))
    side = _norm(np.cross(d, ref))
    w = np.broadcast_to(np.asarray(width, dtype=np.float32), (n,))[:, None] * 0.5
    off = side * w
    a, b, c, e = p0 + off, p0 - off, p1 + off, p1 - off
    col0, col1 = _col(c0, n), _col(c1, n)
    pos = np.stack([a, b, c, b, e, c], axis=1).reshape(-1, 3)
    rgba = np.stack([col0, col0, col1, col0, col1, col1], axis=1).reshape(-1, 4)
    u = np.array([1, -1, 1, -1, -1, 1], dtype=np.float32)
    uv = np.zeros((n * 6, 2), dtype=np.float32)
    uv[:, 0] = np.tile(u, n)
    return _pack(pos, rgba, uv)


def polyline(points: np.ndarray, width: float, c_tail: tuple[float, ...], c_head: tuple[float, ...]) -> np.ndarray:
    """A flat trail through ``points`` whose colour fades from ``c_tail`` (oldest) to ``c_head`` (newest)."""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) < 2:
        return _EMPTY
    t = np.linspace(0.0, 1.0, len(pts), dtype=np.float32)[:, None]
    ct = np.asarray(c_tail, dtype=np.float32)
    ch = np.asarray(c_head, dtype=np.float32)
    ease = t * t * (3.0 - 2.0 * t)
    cols = ct + (ch - ct) * ease
    return ribbons(pts[:-1], pts[1:], width, cols[:-1], cols[1:])


def discs(
    centers: np.ndarray,
    radius: float | np.ndarray,
    rgba: tuple[float, ...] | np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
) -> np.ndarray:
    """Camera-facing (or any plane spanned by ``right``/``up``) round quads with soft rim."""
    c = np.atleast_2d(np.asarray(centers, dtype=np.float32))
    n = c.shape[0]
    if n == 0:
        return _EMPTY
    r = np.broadcast_to(np.asarray(radius, dtype=np.float32), (n,))[:, None]
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], dtype=np.float32)
    pos = c[:, None, :] + r[:, None, :] * (
        corners[None, :, 0:1] * right[None, None, :] + corners[None, :, 1:2] * up[None, None, :]
    )
    col = _col(rgba, n)
    rgba6 = np.broadcast_to(col[:, None, :], (n, 6, 4))
    uv = np.broadcast_to(corners[None], (n, 6, 2))
    return _pack(pos.reshape(-1, 3), rgba6.reshape(-1, 4), uv.reshape(-1, 2))


def quad(p00: np.ndarray, p10: np.ndarray, p11: np.ndarray, p01: np.ndarray, c00, c10, c11, c01) -> np.ndarray:
    """One solid quad with per-corner colours (corners in winding order)."""
    pos = np.array([p00, p10, p11, p00, p11, p01], dtype=np.float32)
    cols = np.array([c00, c10, c11, c00, c11, c01], dtype=np.float32)
    return _pack(pos, cols, np.zeros((6, 2), dtype=np.float32))


def floor_quads(x0: np.ndarray, z0: np.ndarray, x1: np.ndarray, z1: np.ndarray, y: np.ndarray, rgba) -> np.ndarray:
    """Axis-aligned flat quads (mapped tiles). Arrays of equal length."""
    x0, z0, x1, z1, y = (np.atleast_1d(np.asarray(a, dtype=np.float32)) for a in (x0, z0, x1, z1, y))
    n = x0.shape[0]
    if n == 0:
        return _EMPTY
    cx = np.stack([x0, x1, x1, x0, x1, x0], axis=1)
    cz = np.stack([z0, z0, z1, z0, z1, z1], axis=1)
    pos = np.stack([cx, np.broadcast_to(y[:, None], (n, 6)), cz], axis=2).reshape(-1, 3)
    rgba6 = np.broadcast_to(_col(rgba, n)[:, None, :], (n, 6, 4)).reshape(-1, 4)
    return _pack(pos, rgba6, np.zeros((n * 6, 2), dtype=np.float32))


def curtains(p0: np.ndarray, p1: np.ndarray, height: float, c_bottom, c_top) -> np.ndarray:
    """Vertical strips standing on ``p0 -> p1`` whose alpha fades towards the top."""
    p0 = np.atleast_2d(np.asarray(p0, dtype=np.float32))
    p1 = np.atleast_2d(np.asarray(p1, dtype=np.float32))
    n = p0.shape[0]
    if n == 0:
        return _EMPTY
    h = np.array([0.0, height, 0.0], dtype=np.float32)
    pos = np.stack([p0, p1, p1 + h, p0, p1 + h, p0 + h], axis=1).reshape(-1, 3)
    cb, ct = _col(c_bottom, n), _col(c_top, n)
    rgba = np.stack([cb, cb, ct, cb, ct, ct], axis=1).reshape(-1, 4)
    return _pack(pos, rgba, np.zeros((n * 6, 2), dtype=np.float32))


def dashes(p0: np.ndarray, p1: np.ndarray, on: float, off: float) -> tuple[np.ndarray, np.ndarray]:
    """Split each segment into dash pieces (``on`` metres drawn, ``off`` skipped); returns (starts, ends)."""
    p0 = np.atleast_2d(np.asarray(p0, dtype=np.float32))
    p1 = np.atleast_2d(np.asarray(p1, dtype=np.float32))
    starts: list[np.ndarray] = []
    ends: list[np.ndarray] = []
    period = on + off
    for a, b in zip(p0, p1):
        length = float(np.linalg.norm(b - a))
        if length < 1e-6:
            continue
        u = (b - a) / length
        k = max(1, int(round((length + off) / period)))
        pitch = (length + off) / k  # stretch so the pattern ends on a dash
        for i in range(k):
            s = i * pitch
            starts.append(a + u * s)
            ends.append(a + u * min(s + pitch - off, length))
    if not starts:
        z = np.empty((0, 3), dtype=np.float32)
        return z, z
    return np.array(starts, dtype=np.float32), np.array(ends, dtype=np.float32)


def fan(center: np.ndarray, yaw: float, half_angle: float, radius: float, rgba_c, rgba_rim, steps: int = 10) -> np.ndarray:
    """Flat sector on the floor centred on heading ``yaw`` (0 = +z, as the robot), fading from centre to rim."""
    center = np.asarray(center, dtype=np.float32)
    angs = yaw + np.linspace(-half_angle, half_angle, steps + 1, dtype=np.float32)
    rim = center[None, :] + radius * np.stack([np.sin(angs), np.zeros_like(angs), np.cos(angs)], axis=1)
    pos = np.empty((steps * 3, 3), dtype=np.float32)
    pos[0::3] = center
    pos[1::3] = rim[:-1]
    pos[2::3] = rim[1:]
    rgba = np.empty((steps * 3, 4), dtype=np.float32)
    rgba[0::3] = rgba_c
    rgba[1::3] = rgba_rim
    rgba[2::3] = rgba_rim
    return _pack(pos, rgba, np.zeros((steps * 3, 2), dtype=np.float32))


def chevron(apex: np.ndarray, yaw: float, arm: float, back: float, width: float, rgba) -> np.ndarray:
    """A flat ``>`` shape pointing along ``yaw`` with its tip at ``apex``."""
    apex = np.asarray(apex, dtype=np.float32)
    fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
    side = np.array([fwd[2], 0.0, -fwd[0]], dtype=np.float32)
    tail_l = apex - fwd * back + side * arm
    tail_r = apex - fwd * back - side * arm
    return ribbons(np.stack([tail_l, tail_r]), np.stack([apex, apex]), width, rgba, rgba)


def edge_key(col: int, row: int, side: str) -> tuple[str, int, int]:
    """Canonical key of a tile edge so two neighbours share it: ('h'|'v', i, j)."""
    if side == "north":
        return ("h", col, row)
    if side == "south":
        return ("h", col, row + 1)
    if side == "west":
        return ("v", col, row)
    return ("v", col + 1, row)


def edge_endpoints(key: tuple[str, int, int], tile_m: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    kind, i, j = key
    if kind == "h":
        return (
            np.array([i * tile_m, y, j * tile_m], dtype=np.float32),
            np.array([(i + 1) * tile_m, y, j * tile_m], dtype=np.float32),
        )
    return (
        np.array([i * tile_m, y, j * tile_m], dtype=np.float32),
        np.array([i * tile_m, y, (j + 1) * tile_m], dtype=np.float32),
    )


def classify_walls(
    discovered: dict[tuple[int, int, int], set[str]],
    truth: dict[tuple[int, int, int], dict[str, bool]],
    visited: set[tuple[int, int, int]] | frozenset = frozenset(),
) -> dict[tuple[str, int, int, int], str]:
    """Eval-map wall classes per edge: ``mapped`` (found and real), ``false`` (found, not real), ``missed`` (real, not found).

    Only visited or scanned tiles can report ``missed``. Keys are ``(kind, i, j, elev)``.
    """
    found: dict[tuple[str, int, int, int], bool] = {}
    for (col, row, elev), sides in discovered.items():
        for s in sides:
            found[(*edge_key(col, row, s), elev)] = True
    out: dict[tuple[str, int, int, int], str] = {}
    for (col, row, elev) in {*discovered, *visited}:
        gt = truth.get((col, row, elev), {})
        for s in ("north", "east", "south", "west"):
            k = (*edge_key(col, row, s), elev)
            real = bool(gt.get(s, False))
            if k in found:
                out[k] = "mapped" if real or out.get(k) == "mapped" else "false"
            elif real and k not in out:
                out[k] = "missed"
    # an edge found from one side wins over a miss reported by the other side
    for k in found:
        if out.get(k) == "missed":
            out[k] = "mapped"
    return out
