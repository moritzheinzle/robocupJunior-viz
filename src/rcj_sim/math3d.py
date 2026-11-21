"""Backward-compatible re-export shim for rcj_sim.core.math3d."""

from .core.math3d import (  # noqa: F401
    kelvin_to_rgb,
    mat4_identity,
    mat4_look_at,
    mat4_ortho,
    mat4_perspective,
    mat4_rotate_x,
    mat4_rotate_y,
    mat4_rotate_z,
    mat4_scale,
    mat4_translate,
    to_gl,
)
