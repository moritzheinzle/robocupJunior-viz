"""In-process H.264 Annex B encoder via PyAV (hardware NVENC/AMF/QSV with libx264 fallback)."""

from __future__ import annotations

import logging
import threading
from fractions import Fraction
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)

try:
    import av
    from av.video.frame import PictureType

    HAVE_AV = True
except Exception:  # noqa: BLE001
    av = None  # type: ignore[assignment]
    PictureType = None  # type: ignore[assignment]
    HAVE_AV = False


def _codec_options(name: str) -> dict[str, str]:
    if name == "h264_nvenc":
        return {"preset": "p1", "tune": "ull", "rc": "vbr", "cq": "20", "zerolatency": "1", "bf": "0", "g": "60", "profile": "baseline"}
    if name == "h264_amf":
        return {"usage": "ultralowlatency", "bf": "0", "g": "60", "profile": "baseline"}
    if name == "h264_qsv":
        return {"preset": "veryfast", "bf": "0", "g": "60", "profile": "baseline"}
    return {"preset": "ultrafast", "tune": "zerolatency", "crf": "20", "bf": "0", "g": "60", "profile": "baseline"}


def probe_h264_encoder() -> str | None:
    """Return the fastest working H.264 encoder name, or None when PyAV/encoders are unavailable."""
    if not HAVE_AV:
        return None
    dummy = np.zeros((64, 64, 4), dtype=np.uint8)
    for name in ("h264_nvenc", "h264_amf", "h264_qsv", "libx264"):
        try:
            ctx = av.CodecContext.create(name, "w")
            ctx.width = 64
            ctx.height = 64
            ctx.pix_fmt = "yuv420p"
            ctx.time_base = Fraction(1, 60)
            ctx.options = _codec_options(name)
            ctx.open()
            vf = av.VideoFrame.from_ndarray(dummy, format="rgba").reformat(format="yuv420p")
            pkts = ctx.encode(vf)
            if pkts:
                return name
        except Exception:  # noqa: BLE001
            continue
    return None


H264_ENCODER: str | None = probe_h264_encoder()
HAVE_H264: bool = H264_ENCODER is not None


class H264Encoder:
    """Stateful single-stream H.264 Annex B encoder (thread-safe via an internal lock)."""

    def __init__(self, width: int, height: int, encoder: str | None = None) -> None:
        if not HAVE_AV:
            raise RuntimeError("PyAV is not installed")
        self.encoder_name = encoder or H264_ENCODER or "libx264"
        self.width = max(2, int(width) & ~1)
        self.height = max(2, int(height) & ~1)
        self._lock = threading.Lock()
        self._ctx: Any = av.CodecContext.create(self.encoder_name, "w")
        self._ctx.width = self.width
        self._ctx.height = self.height
        self._ctx.pix_fmt = "yuv420p"
        self._ctx.time_base = Fraction(1, 120)
        self._ctx.options = _codec_options(self.encoder_name)
        self._ctx.open()
        self._pts = 0

    def encode(self, img: np.ndarray, fmt: str = "bgr", *, force_keyframe: bool = False) -> tuple[bytes, bool]:
        if fmt == "rgba_flip":
            img = cv2.flip(img, 0)
            pix = "rgba"
        else:
            pix = "bgr24"
        h, w = img.shape[:2]
        if w != self.width or h != self.height:
            img = img[: self.height, : self.width]
        img = np.ascontiguousarray(img)
        with self._lock:
            vf = av.VideoFrame.from_ndarray(img, format=pix).reformat(format="yuv420p")
            vf.pts = self._pts
            self._pts += 1
            if force_keyframe or self._pts == 1:
                vf.pict_type = PictureType.I
            pkts = self._ctx.encode(vf)
            if not pkts:
                return b"", False
            is_key = any(p.is_keyframe for p in pkts)
            return b"".join(bytes(p) for p in pkts), is_key

    def close(self) -> None:
        with self._lock:
            if self._ctx is not None:
                try:
                    self._ctx.close()
                except Exception:  # noqa: BLE001
                    pass
                self._ctx = None
