"""Coordinate mapping between a pipeline's undistorted image and the raw camera frame."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_SAMPLES_PER_SIDE = 9


@dataclass(frozen=True)
class UndistortTransform:
    """Intrinsics of one undistort step: ``k``/``d`` describe the raw lens, ``new_k`` the undistorted image."""

    k: np.ndarray
    d: np.ndarray
    new_k: np.ndarray
    fisheye: bool

    def to_source(self, pts: np.ndarray) -> np.ndarray:
        """Map Nx2 undistorted pixels to raw-frame pixels."""
        fx, fy, cx, cy = self.new_k[0, 0], self.new_k[1, 1], self.new_k[0, 2], self.new_k[1, 2]
        norm = np.column_stack(((pts[:, 0] - cx) / fx, (pts[:, 1] - cy) / fy)).astype(np.float64)
        if self.fisheye:
            out = cv2.fisheye.distortPoints(norm.reshape(-1, 1, 2), self.k, self.d)
        else:
            rays = np.column_stack((norm, np.ones(len(norm))))
            out, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), self.k, self.d)
        return out.reshape(-1, 2)


def box_to_source(
    bbox: tuple[int, int, int, int], transforms: list[UndistortTransform], width: int, height: int
) -> tuple[int, int, int, int]:
    """Axis-aligned raw-frame box around ``bbox``. ``transforms`` run from the last undistort step to the first.

    A straight edge in the undistorted image is curved in the fisheye frame, so the whole perimeter is mapped.
    """
    x0, y0, x1, y1 = bbox
    xs = np.linspace(x0, x1, _SAMPLES_PER_SIDE)
    ys = np.linspace(y0, y1, _SAMPLES_PER_SIDE)
    pts = np.vstack((
        np.column_stack((xs, np.full_like(xs, y0))),
        np.column_stack((xs, np.full_like(xs, y1))),
        np.column_stack((np.full_like(ys, x0), ys)),
        np.column_stack((np.full_like(ys, x1), ys)),
    )).astype(np.float64)
    for tf in transforms:
        pts = tf.to_source(pts)
    mapped = (
        int(np.floor(pts[:, 0].min())), int(np.floor(pts[:, 1].min())),
        int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max())),
    )
    return (
        max(0, min(width, mapped[0])), max(0, min(height, mapped[1])),
        max(0, min(width, mapped[2])), max(0, min(height, mapped[3])),
    )
