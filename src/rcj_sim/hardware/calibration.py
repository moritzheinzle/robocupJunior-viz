"""Checkerboard camera calibration, pure: images in, :class:`CalibResult` out (no UI, no network, no engine, no GL).

This is the single implementation behind three former copies (``render.fisheye_rig.calibrate_fisheye_from_checkerboards``,
the pinhole branch of ``pi_calib_hub.calibrate_and_apply_pi`` and ``scripts/pi_libcamera_calib.calibrate_from_directory``,
which has to stay stdlib/Pi-only and is not imported here). The numerical settings are those the legacy desktop UI paths used:

* corners: ``findChessboardCorners(ADAPTIVE_THRESH | NORMALIZE_IMAGE)`` on the grayscale image, then ``cornerSubPix``
  with the window/criteria of the old code per model (fisheye ``(3, 3)``, 30 iterations, eps 1e-4; pinhole ``(11, 11)``,
  30 iterations, eps 1e-3).
* fisheye: ``cv2.fisheye.calibrate`` with ``RECOMPUTE_EXTRINSIC | FIX_SKEW`` (4 distortion coefficients k1..k4);
  ``fov_deg = clamp(60, 200, 2 atan(w / 2 / fx))`` (what the arena lens takes over).
* pinhole: ``cv2.calibrateCamera``, ``D`` = the first four distortion coefficients (zero padded),
  ``fov_deg = 2 atan(h / 2 / fy)`` (not clamped).

What is new compared with the old code is validation: all usable images must have the same size (a mixed set is
rejected, the old code silently used the last image's size), a calibration needs at least ``min_views`` boards, a solver
failure or a nonsensical solution (non-finite or non-positive focal length, principal point outside the image, RMS above
``max_rms_px``) raises :class:`CalibError` instead of returning numbers that look like a calibration.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

CalibModel = Literal["fisheye", "pinhole"]
MODELS: tuple[str, ...] = ("fisheye", "pinhole")
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp"})
MIN_VIEWS = 3
MAX_RMS_PX = 10.0
DUPLICATE_PX = 1.0  # mean corner distance below which two views count as the same pose
FORMAT_VERSION = 1

_FIND_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
_TERM = cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER


class CalibError(ValueError):
    """The images cannot produce a trustworthy calibration (too few views, mixed sizes, degenerate solve)."""


class CalibCancelled(Exception):
    """``should_cancel`` returned true."""


@dataclass(frozen=True)
class Board:
    """Inner-corner checkerboard: ``cols x rows`` inner corners, squares of ``square_mm``."""

    cols: int
    rows: int
    square_mm: float

    def __post_init__(self) -> None:
        if self.cols < 2 or self.rows < 2 or not (self.square_mm > 0 and math.isfinite(self.square_mm)):
            raise CalibError(f"invalid board {self.cols}x{self.rows} @ {self.square_mm} mm")

    @property
    def square_m(self) -> float:
        return self.square_mm * 0.001

    def as_dict(self) -> dict[str, float | int]:
        return {"cols": self.cols, "rows": self.rows, "square_mm": self.square_mm}


@dataclass
class CalibResult:
    model: str
    image_size: tuple[int, int]  # (w, h)
    K: list[list[float]]
    D: list[float]  # 4 coefficients: fisheye k1..k4, pinhole k1 k2 p1 p2
    rms_px: float
    fov_deg: float
    board: Board
    used: int
    total: int
    used_files: list[str] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)  # file name -> why it was not used

    def to_json(self) -> dict[str, Any]:
        """The calibration file format (superset of the Pi script's and of ``FisheyeParams.load_calibration_json``)."""
        return {
            "format": FORMAT_VERSION,
            "model": self.model,
            "fov_deg": round(self.fov_deg, 3),
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "K": self.K,
            "D": self.D,
            "rms_px": round(self.rms_px, 4),
            "used_frames": self.used,
            "total_frames": self.total,
            "used_files": self.used_files,
            "rejected": self.rejected,
            "checkerboard": {"cols": self.board.cols, "rows": self.board.rows, "square_size_m": self.board.square_m},
        }

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "rms_px": round(self.rms_px, 4),
            "fov_deg": round(self.fov_deg, 3),
            "image_size": list(self.image_size),
            "used": self.used,
            "total": self.total,
            "fx": self.K[0][0],
            "fy": self.K[1][1],
            "cx": self.K[0][2],
            "cy": self.K[1][2],
        }


def board_found(gray: np.ndarray, board: Board) -> bool:
    """Is the full ``cols x rows`` board in this grayscale image? (the same detector flags ``calibrate`` uses)"""
    found, corners = cv2.findChessboardCorners(gray, (board.cols, board.rows), _FIND_FLAGS)
    return bool(found and corners is not None)


def list_images(image_dir: Path) -> list[Path]:
    return sorted(p for p in Path(image_dir).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def calibrate(
    image_dir: Path | None,
    board: Board,
    model: str = "fisheye",
    *,
    files: Sequence[Path] | None = None,
    min_views: int = MIN_VIEWS,
    max_rms_px: float | None = MAX_RMS_PX,
    sanity: bool = True,
    on_progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> CalibResult:
    """Calibrate from the images in ``image_dir`` (or exactly ``files``) and return the result; raises :class:`CalibError`.

    ``on_progress(done, total)`` is called after each image; ``should_cancel()`` is polled between images and before
    the solve (raises :class:`CalibCancelled`). ``max_rms_px=None`` disables the RMS limit and ``sanity=False`` all checks of the
    solution (focal length, principal point, monotonic distortion, RMS): only for the legacy desktop UI callers, which never had them.
    """
    if model not in MODELS:
        raise CalibError(f"unknown model {model!r}; expected one of {MODELS}")
    paths = [Path(p) for p in files] if files is not None else (list_images(image_dir) if image_dir is not None else [])
    if not paths:
        raise CalibError(f"no images found in {image_dir}" if files is None else "no images given")

    cols, rows = board.cols, board.rows
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * board.square_m
    obj3 = np.zeros((cols * rows, 3), np.float32)
    obj3[:, :2] = grid
    win, crit = ((3, 3), (_TERM, 30, 1e-4)) if model == "fisheye" else ((11, 11), (_TERM, 30, 1e-3))

    obj_pts: list[np.ndarray] = []
    img_pts: list[np.ndarray] = []
    used: list[str] = []
    rejected: dict[str, str] = {}
    size: tuple[int, int] | None = None
    first_name = ""
    for i, p in enumerate(paths):
        if should_cancel is not None and should_cancel():
            raise CalibCancelled()
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            rejected[p.name] = "unreadable"
        else:
            this = (int(gray.shape[1]), int(gray.shape[0]))
            if size is None:
                size, first_name = this, p.name
            elif this != size:
                raise CalibError(
                    f"mixed image sizes: {first_name} is {size[0]}x{size[1]} but {p.name} is {this[0]}x{this[1]}; "
                    "calibrate one resolution at a time (clear the set and recapture)"
                )
            found, corners = cv2.findChessboardCorners(gray, (cols, rows), _FIND_FLAGS)
            if found and corners is not None:
                refined = cv2.cornerSubPix(gray, corners, win, (-1, -1), crit)
                pts = refined.reshape(-1, 1, 2).astype(np.float32)
                twin = next((n for n, q in zip(used, img_pts) if float(np.mean(np.linalg.norm(q - pts, axis=-1))) < DUPLICATE_PX), None)
                if twin is not None and sanity:
                    rejected[p.name] = f"same board position as {twin}"  # adds nothing to the solve
                else:
                    obj_pts.append(obj3)
                    img_pts.append(pts)
                    used.append(p.name)
            else:
                rejected[p.name] = f"{cols}x{rows} board not found"
        if on_progress is not None:
            on_progress(i + 1, len(paths))

    if size is None:
        raise CalibError("none of the images could be read")
    if len(used) < max(2, min_views):
        raise CalibError(
            f"only {len(used)} of {len(paths)} images show the {cols}x{rows} board; need at least {max(2, min_views)} usable views"
        )
    if should_cancel is not None and should_cancel():
        raise CalibCancelled()

    w, h = size

    def attempt(guess: bool) -> tuple[float, list[list[float]], list[float]]:
        try:
            if model == "fisheye":
                flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
                k_mat = np.eye(3, dtype=np.float64)
                if guess:
                    f0 = 0.4 * max(w, h)
                    k_mat = np.array([[f0, 0.0, w / 2.0], [0.0, f0, h / 2.0], [0.0, 0.0, 1.0]])
                    flags |= cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
                d_vec = np.zeros((4, 1), dtype=np.float64)
                rms, _, _, _, _ = cv2.fisheye.calibrate(
                    [o.reshape(1, -1, 3) for o in obj_pts],
                    [q.reshape(1, -1, 2) for q in img_pts],
                    size,
                    k_mat,
                    d_vec,
                    flags=flags,
                    criteria=(_TERM, 50, 1e-6),
                )
                d_list = [float(x) for x in d_vec.reshape(-1)[:4]]
            else:
                rms, k_mat, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
                flat = dist.reshape(-1)
                d_list = [float(flat[i]) if i < len(flat) else 0.0 for i in range(4)]
        except cv2.error as exc:
            raise CalibError(f"{model} solve failed (degenerate or ill-conditioned views): {_cv_msg(exc)}") from None
        k_list = [[float(v) for v in row] for row in np.asarray(k_mat, dtype=np.float64).tolist()]
        if sanity:
            _check_solution(model, float(rms), k_list[0][0], k_list[1][1], k_list[0][2], k_list[1][2], d_list, w, h, max_rms_px)
        return float(rms), k_list, d_list

    try:
        rms, k_list, d_list = attempt(False)
    except CalibError:
        if model != "fisheye":
            raise
        # The default start (identity K, what the old code used) fails or diverges on some view sets; retry once from a
        # plausible intrinsic guess (f = 0.4 * max(w, h), centre principal point) before giving up.
        rms, k_list, d_list = attempt(True)
    fx, fy = k_list[0][0], k_list[1][1]
    if model == "fisheye":
        fov = float(max(60.0, min(200.0, math.degrees(2.0 * math.atan((w * 0.5) / max(fx, 1.0))))))
    else:
        fov = float(math.degrees(2.0 * math.atan((h * 0.5) / max(fy, 1.0))))
    return CalibResult(model, size, k_list, d_list, float(rms), fov, board, len(used), len(paths), used, rejected)


def _cv_msg(exc: cv2.error) -> str:
    return str(getattr(exc, "err", None) or exc).strip().splitlines()[0][:200]


def _check_solution(
    model: str, rms: float, fx: float, fy: float, cx: float, cy: float, d: list[float], w: int, h: int, max_rms: float | None
) -> None:
    vals = [rms, fx, fy, cx, cy, *d]
    if not all(math.isfinite(v) for v in vals):
        raise CalibError(f"{model} solve produced non-finite values (degenerate views)")
    if fx < 1.0 or fy < 1.0:
        raise CalibError(f"{model} solve produced a non-positive focal length (fx={fx:.1f}, fy={fy:.1f}); vary the board pose more")
    if not (0.0 < cx < w and 0.0 < cy < h):
        raise CalibError(f"{model} solve put the principal point outside the image ({cx:.1f}, {cy:.1f}); vary the board pose more")
    if model == "fisheye":
        # theta_d(theta) = theta (1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8) must keep increasing over the field of view,
        # else the lens model folds back on itself (what an under-constrained solve typically returns)
        t = np.linspace(0.0, math.atan((w * 0.5) / max(fx, 1.0)), 64)
        slope = 1.0 + sum((2 * i + 3) * c * t ** (2 * i + 2) for i, c in enumerate(d[:4]))
        if not np.all(slope > 0.0):
            raise CalibError("fisheye solve produced a distortion that is not monotonic over the field of view; vary the board pose more")
    if max_rms is not None and rms > max_rms:
        raise CalibError(f"reprojection error {rms:.2f} px is above the {max_rms:.1f} px limit; the views do not fit the {model} model")


def validate_result_json(data: Any) -> dict[str, Any]:
    """Check a stored calibration (``CalibResult.to_json``) before anything uses it; returns it or raises :class:`CalibError`."""
    if not isinstance(data, dict):
        raise CalibError("calibration is not a JSON object")
    model = data.get("model")
    if model not in MODELS:
        raise CalibError(f"calibration has no valid model (got {model!r})")
    try:
        w, h = (int(v) for v in data["image_size"])
        k = data["K"]
        fx, fy, cx, cy = float(k[0][0]), float(k[1][1]), float(k[0][2]), float(k[1][2])
        d = [float(v) for v in data["D"]]
        rms = float(data["rms_px"])
        fov = float(data["fov_deg"])
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise CalibError(f"calibration is malformed: {type(exc).__name__}: {exc}") from None
    if w <= 0 or h <= 0 or len(d) < 4 or not math.isfinite(fov):
        raise CalibError("calibration has an invalid image size, distortion or FOV")
    _check_solution(str(model), rms, fx, fy, cx, cy, d, w, h, None)
    return data
