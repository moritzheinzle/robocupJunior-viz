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
    STALE_S,
    PreviewResult,
    SourceFrame,
    SourceRegistry,
    SourceStatus,
    UnavailableSource,
    evaluate_preview,
    dual_src,
    evaluate_preview_dual,
    source_status,
)
from .arena_streams import ArenaStreams
from .data_streams import DataStreams
from .schemas.arena import DetectionBox
from .schemas.vision import NodeTimingMeta, TabSource, VisionDetectionMeta, VisionFrameMeta
from .streams import RenderRequest, StreamHub, StreamSpec
from .vision_tabs import Tab, VisionTabs

log = logging.getLogger(__name__)

VISION_QUALITIES = (90, 85, 75, 65)
# (source key, label, RobotLink endpoint, how Robot names that endpoint)
CM5_ENDPOINTS = (
    ("cm5", "CM5 camera (left, raw)", "calib", "Calibration server"),
    ("cm5.stream", "CM5 vision streamer frame", "vision", "Vision streamer"),
)
CM5_SOURCES = tuple((k, l) for k, l, _e, _n in CM5_ENDPOINTS)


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


class SimDualSource:
    """legacy desktop UI "Live Dual Cams (Left & Right)": both sim fisheye cameras. The graph runs on each camera separately and
    the preview shows them side by side (``Previews`` "Both" shows the two raw cameras)."""

    key = "sim.dual"
    label = "Sim dual cameras"

    def __init__(self, arena: ArenaStreams) -> None:
        self.arena = arena

    def unavailable(self) -> str | None:
        return None

    def signature(self, params: dict[str, Any], app: AppContext) -> Hashable | None:  # noqa: ARG002
        return ("sim", "dual", self.arena.scene_sig(app))

    def grab(self, params: dict[str, Any], app: AppContext) -> SourceFrame | None:
        sig = self.signature(params, app)
        return SourceFrame(self.arena.read_cam(app, "left"), sig, "Sim left | right", right=self.arena.read_cam(app, "right"))


class ExternalSource:
    """Camera frames POSTed to the Live API (``--live-api``): ``left``, ``right`` or ``dual`` (both, side by side).

    Reads :class:`~rcj_sim.core.live_api.LiveRunState` under its lock and shares the stored arrays (the handlers replace
    them, never write into them), so there is no copy. It never starts the Live API; without one it is unavailable.
    A side whose newest frame is older than ``STALE_S`` makes the source stale, and a stale source is never evaluated."""

    def __init__(self, live_state: Callable[[], Any], side: str, clock: Callable[[], float] = time.monotonic,
                 stale_s: float = STALE_S) -> None:
        self.live_state, self.side, self._clock, self.stale_s = live_state, side, clock, stale_s
        self.key = f"external.{side}"
        self.label = {"left": "External left camera (API)", "right": "External right camera (API)",
                      "dual": "External dual cameras (API)"}[side]

    def _sides(self) -> tuple[str, ...]:
        return ("left", "right") if self.side == "dual" else (self.side,)

    def _cams(self) -> list[tuple[str, np.ndarray | None, int, float]] | None:
        state = self.live_state()
        if state is None:
            return None
        left, right = state.snapshot_cams()
        by = {"left": left, "right": right}
        return [(n, *by[n]) for n in self._sides()]

    def status(self) -> SourceStatus:
        cams = self._cams()
        if cams is None:
            return SourceStatus("unavailable", "The Live API is off.", "Start the server with --live-api.")
        missing = [n for n, img, _seq, _t in cams if img is None]
        if missing:
            return SourceStatus("unavailable", f"No {' / '.join(missing)} camera frame received yet.",
                                f"POST JPEGs to /api/run/cam/{missing[0]} on the Live API.")
        now = self._clock()
        age = now - min(t for _n, _i, _s, t in cams)
        if age > self.stale_s:
            old = [n for n, _i, _s, t in cams if now - t > self.stale_s]
            return SourceStatus("stale", f"The {' / '.join(old)} camera sent no frame for {age:.1f} s.",
                                "Check the sender of the external camera frames.", age)
        return SourceStatus("live", age_s=age)

    def unavailable(self) -> str | None:
        st = self.status()
        return None if st.state == "live" else st.text

    def _sig(self, cams: list[tuple[str, np.ndarray | None, int, float]] | None) -> Hashable | None:
        if not cams or any(img is None for _n, img, _s, _t in cams):
            return None
        return ("external", self.side, *(seq for _n, _i, seq, _t in cams))

    def signature(self, params: dict[str, Any], app: Any) -> Hashable | None:  # noqa: ARG002
        return self._sig(self._cams())

    def grab(self, params: dict[str, Any], app: Any) -> SourceFrame | None:  # noqa: ARG002
        cams = self._cams()
        sig = self._sig(cams)
        if sig is None or cams is None:
            return None
        imgs = [img for _n, img, _s, _t in cams]
        if self.side == "dual":
            return SourceFrame(imgs[0], sig, "External left | right", right=imgs[1])  # type: ignore[arg-type]
        return SourceFrame(imgs[0], sig, self.label)  # type: ignore[arg-type]


class Cm5Source:
    """A frame of the robot, fed by :class:`~rcj_sim.hardware.robot_link.RobotLink` (``RobotService`` forwards each JPEG
    to :meth:`on_frame` after it was pushed, unchanged, to ``robot.<endpoint>``).

    * ``cm5`` is the legacy desktop UI "CM5 Cam Left": the raw frame of the Pi calibration server (``calib`` endpoint).
    * ``cm5.stream`` is the frame of the C++ vision streamer (``vision`` endpoint), which the streamer annotates.

    Selecting it never connects: with the endpoint not polling it is unavailable and says to connect it in Robot.
    The poller downloads frames only while ``RobotService`` counts a Vision subscriber as wanting them (``demand``), and
    skips an unchanged ``seq``, so the newest JPEG is *held* here (a reference, no copy) and a late subscriber still gets
    it. Decoding runs on a private thread (never the engine thread) and only while somebody subscribed.
    """

    def __init__(self, key: str, label: str, endpoint: str, endpoint_label: str, link_status: Callable[[], Any],
                 demand: Callable[[str], bool], wake: Callable[[], None] = lambda: None,
                 clock: Callable[[], float] = time.monotonic, stale_s: float = STALE_S,
                 configured: Callable[[], bool] = lambda: True) -> None:
        self._configured = configured
        self.key, self.label, self.endpoint, self.endpoint_label = key, label, endpoint, endpoint_label
        self._link_status, self._demand, self._wake, self._clock, self.stale_s = link_status, demand, wake, clock, stale_s
        self._lock = threading.Lock()
        self._held: tuple[int, bytes, float] | None = None  # (counter, jpeg, arrival)
        self._decoded: tuple[int, np.ndarray] | None = None
        self._counter = 0
        self._decoding = False
        self._pool = ThreadPoolExecutor(1, thread_name_prefix=f"vision-{key}")
        self.decodes = 0

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # -- feed (RobotLink poller thread) ---------------------------------------------------------------------

    def on_frame(self, endpoint: str, jpeg: bytes, w: int, h: int, meta: dict[str, Any]) -> None:  # noqa: ARG002
        if endpoint != self.endpoint:
            return
        with self._lock:
            self._counter += 1
            self._held = (self._counter, jpeg, self._clock())
        if self._demand(self.key):
            self._kick()

    def _kick(self) -> None:
        with self._lock:
            if self._decoding or self._held is None or (self._decoded and self._decoded[0] == self._held[0]):
                return
            self._decoding = True
        try:
            self._pool.submit(self._decode)
        except RuntimeError:  # closed
            with self._lock:
                self._decoding = False

    def _decode(self) -> None:
        try:
            with self._lock:
                held = self._held
            if held is None:
                return
            bgr = cv2.imdecode(np.frombuffer(held[1], dtype=np.uint8), cv2.IMREAD_COLOR)
            self.decodes += 1
            if bgr is not None:
                with self._lock:
                    self._decoded = (held[0], bgr)
                self._wake()
        except Exception:  # noqa: BLE001 - an undecodable frame: no new frame
            log.exception("%s frame decode failed", self.key)
        finally:
            with self._lock:
                self._decoding = False
            self._kick()  # a newer frame arrived while decoding

    # -- source protocol ----------------------------------------------------------------------------------

    def _fresh(self) -> tuple[SourceStatus, tuple[int, bytes, float] | None]:
        snap = self._link_status()
        name = self.endpoint_label
        if not self._configured():
            return SourceStatus("unavailable", "No robot host is set.", f"Set it in Robot > Connection, then connect the {name}."), None
        if not snap.polling:
            with self._lock:
                self._held = self._decoded = None  # nothing from a closed link may look live
            return SourceStatus("unavailable", f"The {name} is not connected.", "Connect it in Robot."), None
        with self._lock:
            held = self._held
        if held is None or snap.last_frame_at is None:  # last_frame_at is reset on (re)connect and on a host change
            if snap.state == "connected":
                err = f" ({snap.frame_error})" if snap.frame_error else ""
                why = f"Connected, but no frame has arrived yet{err}."
            else:
                err = f" ({snap.last_error})" if snap.last_error else ""
                why = f"The {name} is not answering{err}."
            return SourceStatus("unavailable", why, f"Wait a moment, or check the {name} in Robot."), None
        age = self._clock() - held[2]
        if age > self.stale_s:
            return SourceStatus("stale", f"No new frame for {age:.1f} s.", f"Check the {name} in Robot.", age), held
        return SourceStatus("live", age_s=age), held

    def status(self) -> SourceStatus:
        return self._fresh()[0]

    def unavailable(self) -> str | None:
        st = self.status()
        return None if st.state == "live" else st.text

    def signature(self, params: dict[str, Any], app: Any) -> Hashable | None:  # noqa: ARG002
        st, held = self._fresh()
        if st.state != "live" or held is None:
            return None
        with self._lock:
            dec = self._decoded
        if dec is None or dec[0] != held[0]:
            self._kick()  # a late subscriber: decode the frame already held
            return None
        return (self.key, dec[0])

    def grab(self, params: dict[str, Any], app: Any) -> SourceFrame | None:  # noqa: ARG002
        with self._lock:
            dec = self._decoded
        return SourceFrame(dec[1], (self.key, dec[0]), self.label) if dec is not None else None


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
    def __init__(self, hub: StreamHub, arena: ArenaStreams, data: DataStreams, detection: Any, wake: Any,
                 live_state: Callable[[], Any] = lambda: None) -> None:
        self.hub = hub
        self.arena = arena
        self.detection = detection
        self._wake = wake
        self.tabs: VisionTabs | None = None
        self.sources = SourceRegistry()
        self.sources.register(SimCamSource(arena, "left"))
        self.sources.register(SimCamSource(arena, "right"))
        self.sources.register(SimDualSource(arena))
        self.sources.register(StudioSource(data))
        for side in ("left", "right", "dual"):
            self.sources.register(ExternalSource(live_state, side))
        for key, label in CM5_SOURCES:
            self.sources.register(UnavailableSource(key, label, "The robot link is not set up in this server."))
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

    def attach_robot(self, robot: Any) -> None:
        """Make the CM5 sources real. ``robot`` is the :class:`~rcj_sim.server.robot_service.RobotService`: its link
        status feeds them, its frames are forwarded to them, and Vision subscribers count as wanting frames. Nothing
        here connects: the user connects an endpoint in Robot."""
        for key, label, endpoint, endpoint_label in CM5_ENDPOINTS:
            old = self.sources.get(key)
            if isinstance(old, Cm5Source):
                old.close()
            src = Cm5Source(key, label, endpoint, endpoint_label, lambda ep=endpoint: robot.link.status()[ep],
                            self.wants_source, self._wake, configured=lambda: robot.configured)
            self.sources.register(src)
            robot.add_frame_listener(src.on_frame)
        robot.add_frame_demand(self.wants_endpoint)

    def wants_source(self, key: str) -> bool:
        """True while a tab on source ``key`` has a Vision subscriber that could take a frame now (any thread)."""
        tabs = self.tabs
        if tabs is None:
            return False
        try:
            for tid in tabs.ids():
                tab = tabs.get(tid)
                if tab.source.kind == key and any(self.hub.wants_push(k) for k in tab.stream_keys()):
                    return True
        except KeyError:
            pass
        return False

    def wants_endpoint(self, endpoint: str) -> bool:
        return any(self.wants_source(key) for key, _l, ep, _el in CM5_ENDPOINTS if ep == endpoint)

    def _close_dataset_source(self) -> None:
        source = self.sources.get(DatasetSource.key)
        if isinstance(source, DatasetSource):
            source.close()

    def close(self) -> None:
        self._close_dataset_source()
        for key, *_ in CM5_ENDPOINTS:
            src = self.sources.get(key)
            if isinstance(src, Cm5Source):
                src.close()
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
        if source is None or source_status(source).state != "live":
            return  # unavailable or stale: nothing is evaluated, a frame already shown must not pass for live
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
                    if frame.right is not None:
                        result = evaluate_preview_dual(tab.graph, frame.bgr, frame.right, inspect_node_id=inspect, calib=calib)
                    else:
                        result = evaluate_preview(tab.graph, frame.bgr, inspect_node_id=inspect, calib=calib)
            self.evals += 1
            if st is not None:
                st.seq += 1
            seq = st.seq if st is not None else 0
            src_img = result.src if result is not None else (dual_src(frame.bgr, frame.right) if frame.right is not None else frame.bgr)
            sh, sw = src_img.shape[:2]
            for key, req in reqs.items():
                role = "src" if key == src_key else "out"
                img = src_img if role == "src" else result.right  # type: ignore[union-attr]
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
