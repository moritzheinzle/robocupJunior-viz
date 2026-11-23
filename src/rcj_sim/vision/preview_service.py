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


def _bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def _fit_height(img: np.ndarray, h: int) -> np.ndarray:
    img = _bgr(img)
    if img.shape[0] == h:
        return img
    return cv2.resize(img, (max(1, round(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def dual_src(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Left and right camera side by side (right scaled to the left height): the dual source picture."""
    h = left.shape[0]
    return np.hstack([_bgr(left), _fit_height(right, h)])


def evaluate_preview_dual(
    graph: VisionGraph, left: np.ndarray, right: np.ndarray, *, inspect_node_id: int | None = None, calib: Any = None
) -> PreviewResult:
    """ImGui's dual layout: the graph runs on each camera on its own and the outputs sit side by side, left | right.

    Source and output share one coordinate system (the side-by-side source), so ROI boxes of the right camera are
    shifted by the left width. The detection and its box come from the left camera, else from the right one."""
    h = left.shape[0]
    right = _fit_height(right, h)
    wl, wr = left.shape[1], right.shape[1]
    res_l = evaluate_preview(graph, left, inspect_node_id=inspect_node_id, calib=calib)
    res_r = evaluate_preview(graph, right, inspect_node_id=inspect_node_id, calib=calib)

    def tile(res: PreviewResult, w: int) -> np.ndarray:
        img = _bgr(res.right)
        return img if img.shape[:2] == (h, w) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    rois_r = [{**r, "x0": r["x0"] + wl, "x1": r["x1"] + wl} for r in res_r.rois]
    detect_right = res_l.detection is None and res_r.detection is not None
    nodes = {n.id: NodeTiming(n.id, n.ms, n.info) for n in res_l.nodes}
    for n in res_r.nodes:
        if n.id in nodes:
            nodes[n.id].ms += n.ms
        else:
            nodes[n.id] = NodeTiming(n.id, n.ms, n.info)
    return PreviewResult(
        src=np.hstack([_bgr(left), right]),
        right=np.hstack([tile(res_l, wl), tile(res_r, wr)]),
        out=np.hstack([_bgr(res_l.out), _fit_height(res_r.out, res_l.out.shape[0])]),
        inspected=res_l.inspected or res_r.inspected,
        rois=(rois_r + res_l.rois) if detect_right else (res_l.rois + rois_r),
        detection=res_r.detection if detect_right else res_l.detection,
        total_ms=res_l.total_ms + res_r.total_ms,
        nodes=list(nodes.values()),
        graph_version=res_l.graph_version,
    )


# -- sources -------------------------------------------------------------------------------------------------------


@dataclass
class SourceFrame:
    bgr: np.ndarray
    sig: Hashable  # changes whenever the frame content changes (gates re-evaluation)
    label: str = ""
    right: np.ndarray | None = None  # dual sources: the right camera; ``bgr`` is then the left one


STALE_S = 3.0  # a live source whose newest frame is older than this is "stale" (same as ``RobotLink.stale_s``)


@dataclass(frozen=True)
class SourceStatus:
    """Whether a source delivers frames: ``live`` (fresh frame), ``stale`` (newest frame older than ``STALE_S``, never
    evaluated again as if live) or ``unavailable`` (no backend / no frame yet). ``next_step`` says what the user can do."""

    state: str = "live"
    reason: str = ""
    next_step: str = ""
    age_s: float | None = None

    @property
    def text(self) -> str:
        return " ".join(x for x in (self.reason, self.next_step) if x)


def source_status(source: Any) -> SourceStatus:
    """``source.status()`` when it has one, else derived from the plain ``unavailable()`` reason."""
    fn = getattr(source, "status", None)
    if fn is not None:
        return fn()
    reason = source.unavailable()
    return SourceStatus() if reason is None else SourceStatus("unavailable", reason)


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
            {"key": s.key, "label": s.label, "available": (st := source_status(s)).state == "live",
             "state": st.state, "reason": st.reason, "next_step": st.next_step, "age_s": st.age_s}
            for s in self._sources.values()
        ]
