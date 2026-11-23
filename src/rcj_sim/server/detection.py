"""Engine-side victim detection: runs the vision graph on both side cameras off the GL thread.

The engine thread reads the two camera frames (GL), hands them to a one-thread worker that evaluates the graph
(OpenCV/ONNX, no GL), and consumes the result on a later tick: it feeds the stand & blink state machine
(``core.sim_tick.signal_step``) and the detection meta of the ``arena.cam.*`` frames. Detection runs at most every
65 ms, and only while the robot animates or when a camera stream needs fresh overlay data for a changed scene.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

from ..core.app_context import AppContext
from ..core.sim_tick import (
    DETECTION_PERIOD_S,
    DetectionResult,
    detection_due,
    evaluate_detection,
    graph_has_detector,
    signal_step,
)
from .schemas.arena import DetectionBox, DetectionMeta
from .vision_events import VisionEventRecorder

log = logging.getLogger(__name__)


class DetectionService:
    def __init__(self, graph: Any = None) -> None:
        if graph is None:
            from ..vision.presets import build_default_smiley_graph

            graph = build_default_smiley_graph()
        self.graph = graph  # "active vision graph" (the default preset pipeline until the Vision chunk lands)
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="detect")
        self._fut: Future[DetectionResult] | None = None
        self._fut_sig: Any = None
        self._fut_ctx: Any = None
        self._gate = SimpleNamespace(last_det_t=0.0, last_det_ver=-1)
        self.result: DetectionResult | None = None
        self.result_sig: Any = None
        self.seq = 0
        self.runs = 0
        self.last_cam = "right"
        self.events = VisionEventRecorder()

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def cam_meta(self, key: str, *, pipeline_view: bool = False) -> DetectionMeta | None:
        """Detection meta for a camera frame; boxes match the picture shown (pipeline output or raw camera)."""
        res = self.result
        if res is None:
            return None
        cam = "left" if key.endswith("left") else "right"
        det = res.left if cam == "left" else res.right
        shows_output = pipeline_view and det.out_bgr is not None
        boxes = det.boxes if shows_output else (det.src_boxes or det.boxes)
        return DetectionMeta(
            cam=cam, seq=self.seq, boxes=[DetectionBox(**b) for b in boxes], label=det.label, conf=det.conf,
            ms=round(res.ms, 1),
        )

    def tick(self, engine: Any, app: AppContext, *, animating: bool, dt: float, cams_wanted: bool) -> None:
        """One engine tick (GL thread): collect a finished result, maybe start the next detection, step signaling."""
        arena = engine.arena
        fresh: DetectionResult | None = None
        if self._fut is not None and self._fut.done():
            fut, self._fut = self._fut, None
            fut_ctx, self._fut_ctx = self._fut_ctx, None
            try:
                fresh = fut.result()
            except Exception:
                log.exception("detection failed")
            if fresh is not None:
                self.result, self.result_sig = fresh, self._fut_sig
                if fut_ctx is not None:  # the frames' camera poses, so the victim is mapped from where they were taken
                    fresh.cam_poses = {"left": (fut_ctx[3], fut_ctx[4]), "right": (fut_ctx[5], fut_ctx[6])}
                self.seq += 1
                if fut_ctx is not None:
                    try:
                        c_l_bgr, c_r_bgr, c_calib, c_l_pos, c_l_rot, c_r_pos, c_r_rot = fut_ctx
                        self.events.record_tick(
                            maze=app.maze,
                            robot=app.robot,
                            calib=c_calib,
                            l_bgr=c_l_bgr,
                            r_bgr=c_r_bgr,
                            result=fresh,
                            l_pos=c_l_pos,
                            l_rot=c_l_rot,
                            r_pos=c_r_pos,
                            r_rot=c_r_rot,
                        )
                    except Exception:
                        log.exception("vision event capture failed")
                if cams_wanted:
                    arena.invalidate_cams()  # re-render the cam frames so they carry the new meta
                engine.wake()

        robot = app.robot
        vs = robot.victim_signal
        now = time.monotonic()
        if self._fut is None and (animating or cams_wanted):
            sig = arena.scene_sig(app)
            gver = self.graph.graph_version
            changed = sig != self.result_sig or gver != self._gate.last_det_ver
            blink_wants = animating and vs.cfg.enabled and not vs.signaling and vs.armed and graph_has_detector(self.graph)
            if ((cams_wanted and changed) or blink_wants) and detection_due(
                self._gate, now, gver, DETECTION_PERIOD_S
            ):
                self._gate.last_det_t, self._gate.last_det_ver = now, gver
                l_bgr, r_bgr = arena.read_cams(app)
                l_pos, l_rot, r_pos, r_rot, _, _ = app.robot.side_cameras_and_leds()
                calib = dataclasses.replace(app.fisheye)
                self._fut_sig = sig
                self._fut_ctx = (l_bgr, r_bgr, calib, l_pos.copy(), l_rot.copy(), r_pos.copy(), r_rot.copy())
                self.runs += 1
                self._fut = self._pool.submit(evaluate_detection, self.graph, calib, l_bgr, r_bgr, collect_roi_crops=True)
                self._fut.add_done_callback(lambda _f: engine.wake())

        if fresh is not None or vs.signaling:
            self.last_cam = signal_step(app, fresh, dt * max(1.0, float(engine.sim_speed)), self.last_cam)
