"""The hub-side set of captured calibration images for one camera: ``<root>/cam<N>/board_NNN.png`` + ``set.json``.

``set.json`` records the board and the image size the set was started with. Adding an image of another size or while
another board is configured is refused (:class:`SetMismatch`), so a calibration run can never silently mix boards or
resolutions: clear the set to start a new one. Images are written lossless (PNG) atomically; indexes only grow, so a
capture never overwrites an earlier file. No locking here: the caller serialises capture, clear and runs.

(The Pi calibration server has its own ``/capture`` + ``/clear`` that keep JPEG-derived PNGs on the robot; this set is
what the hub itself captured from the stream, which is what the legacy desktop UI path always calibrated from.)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calibration import Board

MANIFEST = "set.json"
_NAME_RE = re.compile(r"^board_(\d{3,})\.png$")


class SetMismatch(ValueError):
    """The image or the configured board does not belong to the set that is already there."""


@dataclass(frozen=True)
class SetInfo:
    camera: int
    count: int
    board: Board | None
    image_size: tuple[int, int] | None


class CalibSet:
    def __init__(self, root: Path, camera: int) -> None:
        self.camera = int(camera)
        self.dir = Path(root) / f"cam{self.camera}"

    def files(self) -> list[Path]:
        if not self.dir.is_dir():
            return []
        return sorted(p for p in self.dir.iterdir() if p.is_file() and _NAME_RE.match(p.name))

    def _manifest(self) -> tuple[Board | None, tuple[int, int] | None]:
        try:
            raw = json.loads((self.dir / MANIFEST).read_text(encoding="utf-8"))
            b = raw["board"]
            w, h = raw["image_size"]
            return Board(int(b["cols"]), int(b["rows"]), float(b["square_mm"])), (int(w), int(h))
        except (OSError, ValueError, KeyError, TypeError):
            return None, None

    def info(self) -> SetInfo:
        files = self.files()
        board, size = self._manifest() if files else (None, None)
        return SetInfo(self.camera, len(files), board, size)

    def check(self, board: Board) -> SetInfo:
        """The set's info; raises :class:`SetMismatch` when it holds images of another board."""
        info = self.info()
        if info.count and info.board != board:
            have = "an unknown board" if info.board is None else f"a {info.board.cols}x{info.board.rows} board at {info.board.square_mm:g} mm"
            raise SetMismatch(
                f"the captured set is for {have}, but {board.cols}x{board.rows} at {board.square_mm:g} mm is configured; "
                "clear the set or restore the board settings"
            )
        return info

    def add(self, bgr: np.ndarray, board: Board) -> tuple[Path, int]:
        """Store ``bgr`` as the next image. Returns ``(path, count)``."""
        info = self.check(board)
        size = (int(bgr.shape[1]), int(bgr.shape[0]))
        if info.count and info.image_size != size:
            have = "an unknown size" if info.image_size is None else f"{info.image_size[0]}x{info.image_size[1]}"
            raise SetMismatch(f"the captured set is {have} but this frame is {size[0]}x{size[1]}; clear the set before changing the resolution")
        self.dir.mkdir(parents=True, exist_ok=True)
        files = self.files()
        last = max((int(m.group(1)) for p in files if (m := _NAME_RE.match(p.name))), default=-1)
        path = self.dir / f"board_{last + 1:03d}.png"
        tmp = path.with_name(path.name + ".tmp.png")
        if not cv2.imwrite(str(tmp), bgr):
            raise OSError(f"could not write {path.name}")
        os.replace(tmp, path)
        if not info.count:
            mtmp = self.dir / (MANIFEST + ".tmp")
            mtmp.write_text(json.dumps({"board": board.as_dict(), "image_size": list(size)}), encoding="utf-8")
            os.replace(mtmp, self.dir / MANIFEST)
        return path, len(files) + 1

    def clear(self) -> int:
        removed = 0
        for p in self.files():
            p.unlink(missing_ok=True)
            removed += 1
        (self.dir / MANIFEST).unlink(missing_ok=True)
        return removed
