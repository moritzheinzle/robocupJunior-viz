"""Lightweight 3D math utilities using NumPy (Y-up right-handed coordinates)."""

from __future__ import annotations

import math
import numpy as np


def mat4_identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def mat4_translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def mat4_scale(sx: float, sy: float, sz: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = sx
    m[1, 1] = sy
    m[2, 2] = sz
    return m


def mat4_rotate_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    m = np.eye(4, dtype=np.float32)
    m[1, 1], m[1, 2] = c, -s
    m[2, 1], m[2, 2] = s, c
    return m


def mat4_rotate_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


def mat4_rotate_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def mat4_perspective(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-6)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_ortho(
    left: float, right: float, bottom: float, top: float, near: float, far: float
) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    inv_rl = 1.0 / (right - left)
    inv_tb = 1.0 / (top - bottom)
    inv_fn = 1.0 / (far - near)
    m[0, 0] = 2.0 * inv_rl
    m[1, 1] = 2.0 * inv_tb
    m[2, 2] = -2.0 * inv_fn
    m[0, 3] = -(right + left) * inv_rl
    m[1, 3] = -(top + bottom) * inv_tb
    m[2, 3] = -(far + near) * inv_fn
    return m


def mat4_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Fast scalar-computed right-handed look-at view matrix."""
    ex, ey, ez = float(eye[0]), float(eye[1]), float(eye[2])
    fx = float(target[0]) - ex
    fy = float(target[1]) - ey
    fz = float(target[2]) - ez
    f_norm = math.sqrt(fx * fx + fy * fy + fz * fz)
    if f_norm < 1e-8:
        return mat4_identity()
    inv_f = 1.0 / f_norm
    fx *= inv_f
    fy *= inv_f
    fz *= inv_f

    ux, uy, uz = float(up[0]), float(up[1]), float(up[2])
    sx = fy * uz - fz * uy
    sy = fz * ux - fx * uz
    sz = fx * uy - fy * ux
    s_norm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if s_norm < 1e-8:
        # Fallback if forward is parallel to up: cross(f, (0, 0, 1)) = (fy, -fx, 0)
        sx = fy
        sy = -fx
        sz = 0.0
        s_norm = max(math.sqrt(sx * sx + sy * sy), 1e-8)
    inv_s = 1.0 / s_norm
    sx *= inv_s
    sy *= inv_s
    sz *= inv_s

    # u = cross(s, f)
    u_x = sy * fz - sz * fy
    u_y = sz * fx - sx * fz
    u_z = sx * fy - sy * fx

    return np.array(
        (
            (sx, sy, sz, -(sx * ex + sy * ey + sz * ez)),
            (u_x, u_y, u_z, -(u_x * ex + u_y * ey + u_z * ez)),
            (-fx, -fy, -fz, fx * ex + fy * ey + fz * ez),
            (0.0, 0.0, 0.0, 1.0),
        ),
        dtype=np.float32,
    )


def to_gl(m: np.ndarray) -> bytes:
    """Convert row-major 4x4 matrix to column-major float32 bytes for GLSL."""
    if m.dtype == np.float32:
        return m.tobytes(order="F")
    return np.asarray(m, dtype=np.float32).tobytes(order="F")


def kelvin_to_rgb(kelvin: float) -> tuple[float, float, float]:
    """Approximate color temperature (1500K-12000K) to linear-ish RGB [0..1]."""
    temp = max(1000.0, min(15000.0, kelvin)) / 100.0
    if temp <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(temp) - 161.1195681661
        b = 0.0 if temp <= 19.0 else 138.5177312231 * math.log(temp - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((temp - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((temp - 60.0) ** -0.0755148492)
        b = 255.0

    r = max(0.0, min(255.0, r)) / 255.0
    g = max(0.0, min(255.0, g)) / 255.0
    b = max(0.0, min(255.0, b)) / 255.0
    return (r, g, b)
