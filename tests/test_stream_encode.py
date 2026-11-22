"""JPEG encode paths (turbo / cv2 fallback, bgr / raw GL RGBA layout) must agree."""

from __future__ import annotations

import cv2
import numpy as np

from rcj_sim.server import streams
from rcj_sim.server.streams import FMT_RGBA_FLIP, encode_jpeg


def _dec(b: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def test_encode_paths_agree() -> None:
    rng = np.random.default_rng(1)
    bgr = cv2.GaussianBlur(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8), (0, 0), 2)
    rgba_flip = cv2.flip(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA), 0)
    ref = _dec(encode_jpeg(bgr, 92, use_turbo=False))
    outs = [_dec(encode_jpeg(rgba_flip, 92, FMT_RGBA_FLIP, use_turbo=False))]
    if streams.HAVE_TURBOJPEG:
        outs += [_dec(encode_jpeg(bgr, 92, use_turbo=True)), _dec(encode_jpeg(rgba_flip, 92, FMT_RGBA_FLIP, use_turbo=True))]
    for o in outs:
        assert o.shape == ref.shape
        assert np.abs(o.astype(int) - ref.astype(int)).mean() < 1.5
