"""GL-pull streams ``vision.src:<tab>`` / ``vision.out:<tab>`` (chunk E1).

:meth:`VisionStreams.tick` runs on the engine thread once per loop iteration. For every tab with a subscriber that has
a free credit it checks, cheaply, whether the frame is due (forced, or tab revision / source signature changed), grabs
the source frame (GL readback, engine thread only) and hands it to a one-thread worker. The worker applies queued
parameter patches, evaluates the graph (OpenCV/ONNX, no GL) under the tab lock and submits the frames with their
:class:`~rcj_sim.server.schemas.vision.VisionFrameMeta`. The engine never waits for an evaluation; a tab with a job in
flight is skipped until it finishes.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import threading
import time
from collections.abc import Callable, Hashable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from ..core.app_context import AppContext
from ..vision.graph import VisionGraph
from ..vision.preview_service import (
    PreviewResult,
    SourceFrame,
    SourceRegistry,
    UnavailableSource,
    evaluate_preview,
)
from .arena_streams import ArenaStreams
from .data_streams import DataStreams
from .schemas.arena import DetectionBox
from .schemas.vision import NodeTimingMeta, TabSource, VisionDetectionMeta, VisionFrameMeta
from .streams import RenderRequest, StreamHub, StreamSpec
from .vision_tabs import Tab, VisionTabs

log = logging.getLogger(__name__)

VISION_QUALITIES = (90, 85, 75, 65)


# -- concrete sources ----------------------------------------------------------------------------------------------


class SimCamSource:
    """A side fisheye camera of the 3D sim (``sim.left`` / ``sim.right``), re-read when the scene signature changes."""

    def __init__(self, arena: ArenaStreams, side: str) -> None:
        self.arena, self.side = arena, side
        self.key = f"sim.{side}"
        self.label = f"Sim {side} camera"

    def unavailable(self) -> str | None:
        return None

    def signature(self, params: dict[str, Any], app: AppContext) -> Hashable | None:  # noqa: ARG002
        return ("sim", self.side, self.arena.scene_sig(app))

    def grab(self, params: dict[str, Any], app: AppContext) -> SourceFrame | None:
        sig = self.signature(params, app)
        return SourceFrame(self.arena.read_cam(app, self.side), sig, self.label)


class StudioSource:
    """The last Victim Studio capture (the ``data.victim`` frame)."""

    key = "studio"
    label = "Victim Studio capture"

    def __init__(self, data: DataStreams) -> None:
        self.data = data

    def unavailable(self) -> str | None:
        return None

    def signature(self, params: dict[str, Any], app: Any) -> Hashable | None:  # noqa: ARG002
        return ("studio", self.data.seq) if self.data.latest_image is not None else None

    def grab(self, params: dict[str, Any], app: Any) -> SourceFrame | None:
        img = self.data.latest_image
        return SourceFrame(img, ("studio", self.data.seq), self.label) if img is not None else None


class DatasetSource:
    """One sample of a dataset (``TabSource.dataset`` + ``sample``), shown at its native size as BGR.

    ``signature`` and ``grab`` run on the engine thread, so they only read a cache. Dataset indexes and images are
    loaded on a private thread, which wakes the engine when a frame appears or changes."""

    key = "dataset"
    label = "Dataset sample"
    REFRESH_S = 0.5
    MAX_FRAMES = 16

    def __init__(self, store: Any, wake: Callable[[], None] = lambda: None) -> None:
        self.store = store
        self._wake = wake
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="vision-dataset")
        self._lock = threading.Lock()
        self._frames: dict[tuple[str, int], SourceFrame] = {}
        self._checked: dict[tuple[str, int], float] = {}
        self._loading: set[tuple[str, int]] = set()

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def unavailable(self) -> str | None:
        return None

    def _cached(self, params: dict[str, Any]) -> SourceFrame | None:
        name = params.get("dataset")
        if not name:
            return None
        key = (str(name), int(params.get("sample", 0)))
        now = time.monotonic()
        with self._lock:
            frame = self._frames.get(key)
            if key in self._loading or now - self._checked.get(key, -self.REFRESH_S) < self.REFRESH_S:
                return frame
            self._loading.add(key)
            self._checked[key] = now
        try:
            self._pool.submit(self._load, key)
        except RuntimeError:  # shut down
            with self._lock:
                self._loading.discard(key)
        return frame

    def _load(self, key: tuple[str, int]) -> None:
        name, sample = key
        with self._lock:
            old = self._frames.get(key)
        frame: SourceFrame | None = None
        try:
            ds = self.store.get(name)
            sig = ("dataset", ds.name, ds.rev, sample)
            if old is not None and old.sig == sig:
                frame = old
            else:
                img = ds.image(sample)
                bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
                frame = SourceFrame(bgr, sig, f"{ds.name} #{sample}")
        except Exception:  # noqa: BLE001 - missing/corrupt dataset or sample: no frame, the tab shows nothing
            pass
        with self._lock:
            self._loading.discard(key)
            self._frames.pop(key, None)  # re-insert: the newest entries survive the size limit
            if frame is not None:
                self._frames[key] = frame
            while len(self._frames) > self.MAX_FRAMES:
                oldest = next(iter(self._frames))
                del self._frames[oldest]
                self._checked.pop(oldest, None)
        if frame is not old:
            self._wake()

    def signature(self, params: dict[str, Any], app: Any) -> Hashable | None:  # noqa: ARG002
        frame = self._cached(params)
        return frame.sig if frame is not None else None

    def grab(self, params: dict[str, Any], app: Any) -> SourceFrame | None:  # noqa: ARG002
        return self._cached(params)


# -- streams -------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class _TabState:
    seq: int = 0
    sent: dict[str, Hashable] = dataclasses.field(default_factory=dict)  # stream key -> last (rev, source sig)
    inflight: bool = False


class VisionStreams:
    def __init__(self, hub: StreamHub, arena: ArenaStreams, data: DataStreams, detection: Any, wake: Any) -> None:
        self.hub = hub
        self.arena = arena
        self.detection = detection
        self._wake = wake
        self.tabs: VisionTabs | None = None
        self.sources = SourceRegistry()
        self.sources.register(SimCamSource(arena, "left"))
        self.sources.register(SimCamSource(arena, "right"))
        self.sources.register(StudioSource(data))
        self.sources.register(UnavailableSource("cm5", "CM5 camera", "needs the robot connection (chunk G1)"))
        self._state: dict[str, _TabState] = {}
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="vision")
        self.evals = 0
        self.frames = 0

    def attach(self, tabs: VisionTabs, dataset_store: Any = None) -> None:
        """Connect the tab store (and the dataset source). Streams follow the tabs; the detection graph the active one."""
        if dataset_store is not None:
            self._close_dataset_source()
            self.sources.register(DatasetSource(dataset_store, self._wake))
        if self.tabs is not None:  # re-attached (a new app on the same engine): drop the old tabs' streams
            for tid in self.tabs.ids():
                self._on_tab_event("removed", tid)
        self.tabs = tabs
        tabs.add_listener(self._on_tab_event)

    def _close_dataset_source(self) -> None:
        source = self.sources.get(DatasetSource.key)
        if isinstance(source, DatasetSource):
            source.close()

    def close(self) -> None:
        self._close_dataset_source()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # -- tab events (any thread) ---------------------------------------------------------------------------

    def _on_tab_event(self, event: str, tab_id: str | None) -> None:
        tabs = self.tabs
        if tabs is None or tab_id is None:
            return
        if event == "added":
            for key in tabs.get(tab_id).stream_keys():
                self.hub.add_stream(StreamSpec(key, qualities=VISION_QUALITIES))
            self._state.setdefault(tab_id, _TabState())
        elif event == "removed":
            for key in (f"vision.src:{tab_id}", f"vision.out:{tab_id}"):
                self.hub.remove_stream(key)
            self._state.pop(tab_id, None)
        if event in ("active", "removed") or tab_id == tabs.active:
            self._sync_detection()

    def _sync_detection(self) -> None:
        """The arena detector evaluates a private copy of the active tab's graph, never the live editable one.
        Always called under ``tabs.lock`` (tab events are emitted by the store's mutators while they hold it)."""
        tabs = self.tabs
        assert tabs is not None
        try:
            g = VisionGraph.from_dict(copy.deepcopy(tabs.get(tabs.active).graph.to_dict()))
        except KeyError:
            return
        g.graph_version = max(self.detection.graph.graph_version, g.graph_version) + 1  # forces a detection re-run
        self.detection.graph = g

    # -- engine thread -------------------------------------------------------------------------------------

    def tick(self, app: AppContext) -> None:
        tabs = self.tabs
        if tabs is None:
            return
        if tabs.has_pending():  # apply queued WS patches on the worker, then wake for the new frame
            self._pool.submit(self._drain)
        for tid in tabs.ids():
            st = self._state.get(tid)
            if st is None or st.inflight:
                continue
            try:
                tab = tabs.get(tid)
            except KeyError:
                continue
            self._tick_tab(app, tab, st)

    def _drain(self) -> None:
        try:
            if self.tabs is not None and self.tabs.drain_pending():
                self._wake()
        except Exception:
            log.exception("vision patch drain failed")

    def _tick_tab(self, app: AppContext, tab: Tab, st: _TabState) -> None:
        hub = self.hub
        src_key, out_key = tab.stream_keys()
        peek = {k: hub.render_request(k, consume=False) for k in (src_key, out_key)}
        peek = {k: r for k, r in peek.items() if r is not None}
        if not peek:
            return
        source = self.sources.get(tab.source.kind)
        params = tab.source.model_dump()
        if source is None or source.unavailable() is not None:
            return
        sig = source.signature(params, app)
        if sig is None:
            return
        token = (tab.rev, sig)
        due = [k for k, r in peek.items() if r.forced or st.sent.get(k) != token]
        if not due:
            return
        frame = source.grab(params, app)
        if frame is None:
            return
        reqs = {k: hub.render_request(k) for k in due}
        reqs = {k: r for k, r in reqs.items() if r is not None}
        if not reqs:
            return
        st.inflight = True
        calib = dataclasses.replace(app.fisheye)
        self._pool.submit(self._run, tab.id, source.key, frame, reqs, calib, src_key, out_key)

    # -- worker thread -------------------------------------------------------------------------------------

    def _run(self, tab_id: str, source_key: str, frame: SourceFrame, reqs: dict[str, RenderRequest], calib: Any,
             src_key: str, out_key: str) -> None:
        tabs = self.tabs
        st = self._state.get(tab_id)
        rev = -1
        try:
            assert tabs is not None
            result: PreviewResult | None = None
            with tabs.lock:
                if tabs.has_pending():
                    tabs.drain_pending()
                tab = tabs.get(tab_id)
                rev, inspect = tab.rev, tab.inspect_node
                if out_key in reqs:
                    result = evaluate_preview(tab.graph, frame.bgr, inspect_node_id=inspect, calib=calib)
            self.evals += 1
            if st is not None:
                st.seq += 1
            seq = st.seq if st is not None else 0
            sh, sw = frame.bgr.shape[:2]
            for key, req in reqs.items():
                role = "src" if key == src_key else "out"
                img = frame.bgr if role == "src" else result.right  # type: ignore[union-attr]
                meta = self._meta(tab_id, role, seq, rev, source_key, frame, img, sw, sh, inspect, result)
                self.hub.submit_frame(req, np.ascontiguousarray(img), meta=meta.model_dump_json().encode())
                self.frames += 1
                if st is not None:
                    st.sent[key] = (rev, frame.sig)
        except KeyError:  # the tab was closed meanwhile
            pass
        except Exception:
            log.exception("vision evaluation failed")
            if st is not None:  # do not retry the same revision every tick
                for key in reqs:
                    st.sent[key] = (rev, frame.sig)
        finally:
            if st is not None:
                st.inflight = False
            self._wake()

    @staticmethod
    def _meta(tab_id: str, role: str, seq: int, rev: int, source_key: str, frame: SourceFrame, img: np.ndarray,
              sw: int, sh: int, inspect: int | None, res: PreviewResult | None) -> VisionFrameMeta:
        h, w = img.shape[:2]
        meta = VisionFrameMeta(tab=tab_id, role=role, seq=seq, rev=rev, source=source_key,  # type: ignore[arg-type]
                               source_label=frame.label, w=w, h=h, src_w=sw, src_h=sh, inspect_node=inspect)
        if role == "out" and res is not None:
            boxes = [DetectionBox(x0=r["x0"], y0=r["y0"], x1=r["x1"], y1=r["y1"]) for r in res.rois]
            if boxes and res.detection is not None:  # the classifier labels the largest ROI
                boxes[0].label, boxes[0].conf = res.detection[0], float(res.detection[1])
            meta.inspected = res.inspected
            meta.boxes = boxes
            meta.detection = VisionDetectionMeta(label=res.detection[0], conf=float(res.detection[1])) if res.detection else None
            meta.total_ms = round(res.total_ms, 2)
            meta.nodes = [NodeTimingMeta(id=n.id, ms=round(n.ms, 2), info=n.info) for n in res.nodes]
        return meta
