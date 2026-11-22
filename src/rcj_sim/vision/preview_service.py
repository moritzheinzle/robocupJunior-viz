"""Vision preview pipeline shared by the ImGui Vision Lab (``main._update_vision_workspace``) and the web server.

Two halves:

* Pure evaluation helpers (:func:`pick_inspect_view`, :func:`upscale_small`, :func:`evaluate_preview`) turn a source
  frame into the pair the UI shows (raw source, pipeline output or inspected node) plus the ROI/detection/timing
  data. They touch no GL, so the web server runs them on a worker thread.
* A small pluggable source registry (:class:`PreviewSource`, :class:`SourceRegistry`). A source grabs one BGR frame
  on the engine/main thread (GL readback) and reports why it is unavailable when its backend is missing (CM5 before
  chunk G1). The server registers the concrete sim/studio/dataset sources; the ImGui loop keeps its own source modes.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np

from .graph import VisionGraph

SMALL_IMAGE_PX = 64
SMALL_IMAGE_UPSCALE_PX = 256


def pick_inspect_view(graph: VisionGraph, inspect_id: int | None, out_bgr: np.ndarray) -> np.ndarray:
    """The inspected node's preview when it was collected, else the pipeline output."""
    if inspect_id is not None and inspect_id in graph.node_previews:
        return graph.node_previews[inspect_id]
    return out_bgr


def upscale_small(img: np.ndarray) -> np.ndarray:
    """Nearest-neighbour upscale of tiny (<= 64 px) ROI/CNN-input images so they stay readable."""
    if max(img.shape[:2]) <= SMALL_IMAGE_PX:
        return cv2.resize(img, (SMALL_IMAGE_UPSCALE_PX, SMALL_IMAGE_UPSCALE_PX), interpolation=cv2.INTER_NEAREST)
    return img


@dataclass
class NodeTiming:
    id: int
    ms: float
    info: str = ""


@dataclass
class PreviewResult:
    src: np.ndarray
    right: np.ndarray  # what the output stream shows: inspected node preview or pipeline output, small ones upscaled
    out: np.ndarray  # the pipeline output
    inspected: bool = False
    rois: list[dict[str, Any]] = field(default_factory=list)  # {"x0","y0","x1","y1","area","circ"} in source pixels
    detection: tuple[str, float] | None = None
    total_ms: float = 0.0
    nodes: list[NodeTiming] = field(default_factory=list)
    graph_version: int = 0


def evaluate_preview(
    graph: VisionGraph, src_bgr: np.ndarray, *, inspect_node_id: int | None = None, calib: Any = None
) -> PreviewResult:
    """Evaluate ``graph`` on ``src_bgr`` and collect the preview/ROI/timing data. Not thread safe per graph."""
    graph.active_calib = calib
    out = graph.evaluate(src_bgr, collect_previews=False, inspect_node_id=inspect_node_id, collect_roi_crops=True)
    inspected = inspect_node_id is not None and inspect_node_id in graph.node_previews
    rois = []
    for r in graph.last_rois[:8]:
        bb = r.get("bbox")
        if bb is not None:
            rois.append({
                "x0": int(bb[0]), "y0": int(bb[1]), "x1": int(bb[2]), "y1": int(bb[3]),
                "area": float(r.get("area", 0.0)), "circ": float(r.get("circ", 0.0)),
            })
    return PreviewResult(
        src=src_bgr,
        right=upscale_small(pick_inspect_view(graph, inspect_node_id, out)),
        out=out,
        inspected=inspected,
        rois=rois,
        detection=graph.last_detection,
        total_ms=float(graph.last_total_ms),
        nodes=[NodeTiming(n.id, float(n.last_ms), n.last_info) for n in graph.nodes.values()],
        graph_version=graph.graph_version,
    )


# -- sources -------------------------------------------------------------------------------------------------------


@dataclass
class SourceFrame:
    bgr: np.ndarray
    sig: Hashable  # changes whenever the frame content changes (gates re-evaluation)
    label: str = ""


class PreviewSource(Protocol):
    key: str
    label: str

    def unavailable(self) -> str | None:
        """Why this source cannot deliver frames right now (None when it can)."""

    def signature(self, params: dict[str, Any], app: Any) -> Hashable | None:
        """Cheap change token of the current frame (None: no frame yet). Called every tick on the engine thread."""

    def grab(self, params: dict[str, Any], app: Any) -> SourceFrame | None:
        """The current frame (engine/main thread: may read GL), or None when nothing is available yet."""


@dataclass
class UnavailableSource:
    """Placeholder for a backend that has not landed (e.g. the CM5 camera): listed, never delivers."""

    key: str
    label: str
    reason: str

    def unavailable(self) -> str | None:
        return self.reason

    def signature(self, params: dict[str, Any], app: Any) -> Hashable | None:  # noqa: ARG002
        return None

    def grab(self, params: dict[str, Any], app: Any) -> SourceFrame | None:  # noqa: ARG002
        return None


class SourceRegistry:
    def __init__(self) -> None:
        self._sources: dict[str, PreviewSource] = {}

    def register(self, source: PreviewSource) -> None:
        self._sources[source.key] = source

    def get(self, key: str) -> PreviewSource | None:
        return self._sources.get(key)

    def __contains__(self, key: str) -> bool:
        return key in self._sources

    def listing(self) -> list[dict[str, Any]]:
        return [
            {"key": s.key, "label": s.label, "available": (r := s.unavailable()) is None, "reason": r or ""}
            for s in self._sources.values()
        ]
