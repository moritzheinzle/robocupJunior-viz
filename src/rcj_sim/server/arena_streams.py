"""GL-pull producers for ``arena.main`` / ``arena.cam.left`` / ``arena.cam.right`` plus the ``arena.state`` topic.

Runs on the engine thread only. A stream renders when a subscriber has a free credit AND (a forced frame
was requested OR its signature changed), see docs/WEB_MIGRATION_PLAN.md section 1.4.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..core.app_context import AppContext
from ..core.math3d import mat4_look_at, mat4_perspective
from ..core.sim_tick import scene_signature
from ..render.debug_overlay import render_debug_overlay
from .streams import StreamHub, StreamSpec
from .topics import TopicBus

STREAM_MAIN = "arena.main"
STREAM_CAM_L = "arena.cam.left"
STREAM_CAM_R = "arena.cam.right"
STREAM_KEYS = (STREAM_MAIN, STREAM_CAM_L, STREAM_CAM_R)
CAM_SIZE = (640, 480)
STATE_MIN_PERIOD_S = 0.05
MSAA_SAMPLES = 4
_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)

ARENA_SPECS = [
    StreamSpec(STREAM_MAIN, qualities=(92, 85, 75, 65)),
    StreamSpec(STREAM_CAM_L, qualities=(88, 82, 75, 65), fixed_size=CAM_SIZE),
    StreamSpec(STREAM_CAM_R, qualities=(88, 82, 75, 65), fixed_size=CAM_SIZE),
]

TOF_FIELDS = (
    "tof_front_left",
    "tof_front_right",
    "tof_left_front",
    "tof_left_rear",
    "tof_right_front",
    "tof_right_rear",
    "tof_back",
)


@dataclass
class ArenaView:
    """Shared view toggles (single-user tool)."""

    show_debug_rays: bool = True
    show_3d_map: bool = True
    follow_robot: bool = False
    wall_preset_idx: int = 0
    alu_preset_idx: int = 0
    floor_preset_idx: int = 0


def _read_bgr(tex: Any) -> np.ndarray:
    w, h = tex.size
    raw = np.frombuffer(tex.read(), dtype=np.uint8).reshape((h, w, 4))
    return np.ascontiguousarray(cv2.cvtColor(raw[::-1], cv2.COLOR_RGBA2BGR))


class ArenaStreams:
    def __init__(self, hub: StreamHub, topics: TopicBus) -> None:
        self.hub = hub
        self.topics = topics
        self.view = ArenaView()
        self._sigs: dict[str, Any] = {}
        self._shadow_sig: Any = None
        self._rig_sig: Any = None
        # counters / timings (exposed for tests and perf reporting)
        self.render_counts = {k: 0 for k in STREAM_KEYS}
        self.rig_renders = 0
        self.render_ms = {k: 0.0 for k in STREAM_KEYS}
        self.readback_ms = {k: 0.0 for k in STREAM_KEYS}
        self._frame_times: list[float] = []
        self._state_hash: int | None = None
        self._state_t = 0.0

    @property
    def total_renders(self) -> int:
        return sum(self.render_counts.values()) + self.rig_renders

    # -- tick (engine thread) ----------------------------------------------------------------

    def tick(self, app: AppContext) -> None:
        if self.view.follow_robot and self.hub.has_subscribers(STREAM_MAIN):
            r = app.robot
            app.orbit.target = np.array([r.x, r.y + 0.05, r.z], dtype=np.float32)
        self._render_streams(app)
        self._publish_state(app)

    def _render_streams(self, app: AppContext) -> None:
        hub = self.hub
        wanted = {k: req for k in STREAM_KEYS if (req := hub.render_request(k, consume=False)) is not None}
        if not wanted:
            return
        res = app.resources
        v = self.view
        scene_sig = scene_signature(app, v.wall_preset_idx, v.alu_preset_idx, v.floor_preset_idx)
        if res.last_sim_sig is None:  # rebuild_scene invalidated everything -> redo shadow/rig/streams
            self._shadow_sig = self._rig_sig = None
            self._sigs.clear()
        res.last_sim_sig = scene_sig
        robot = app.robot
        robot_model = robot.model_matrix()
        l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = robot.side_cameras_and_leds()

        def ensure_shadow() -> None:
            if self._shadow_sig != scene_sig:
                self._shadow_sig = scene_sig
                app.renderer.begin_frame(app.lighting, led_pos=led_pos, led_dir=led_dir)
                app.renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=app.lighting)

        for key in (STREAM_CAM_L, STREAM_CAM_R):
            req = wanted.get(key)
            if req is None or not (req.forced or self._sigs.get(key) != scene_sig):
                continue
            req = hub.render_request(key)
            if req is None:
                continue
            t0 = time.perf_counter()
            if self._rig_sig != scene_sig:
                ensure_shadow()
                self._rig_sig = scene_sig
                self.rig_renders += 1
                app.rig.render(
                    renderer=app.renderer, left_pos=l_pos, left_rot=l_rot, right_pos=r_pos, right_rot=r_rot,
                    robot_model=robot_model, led_pos=led_pos, led_dir=led_dir, lighting=app.lighting,
                    params=app.fisheye,
                )
            t1 = time.perf_counter()
            bgr = _read_bgr((app.rig.left if key == STREAM_CAM_L else app.rig.right).out_tex)
            self._finish(key, req, scene_sig, bgr, t0, t1)

        req = wanted.get(STREAM_MAIN)
        if req is None:
            return
        vp_w, vp_h = req.w, req.h
        vp_sig = (
            scene_sig,
            vp_w,
            vp_h,
            round(app.orbit.yaw, 4),
            round(app.orbit.pitch, 4),
            round(app.orbit.distance, 4),
            tuple(round(float(c), 4) for c in app.orbit.target),
            v.show_debug_rays,
            v.show_3d_map,
            len(robot.visited_tiles),
            len(robot.mapped_victims),
            app.lighting.show_light_fixtures,
            robot.victim_signal.blink_on,
        )
        if not (req.forced or self._sigs.get(STREAM_MAIN) != vp_sig):
            return
        req = hub.render_request(STREAM_MAIN)
        if req is None:
            return
        t0 = time.perf_counter()
        ensure_shadow()
        fbo, resolve_fbo, tex = res.ensure_msaa_sim_fbo(app.ctx, vp_w, vp_h, MSAA_SAMPLES)
        cam_pos = app.orbit.position()
        view = mat4_look_at(cam_pos, app.orbit.target, _UP)
        vp_main = mat4_perspective(48.0, vp_w / max(vp_h, 1), 0.03, 25.0) @ view
        app.renderer.render_scene(
            fbo=fbo, viewport=(0, 0, vp_w, vp_h), vp_matrix=vp_main, cam_pos=cam_pos, robot_model=robot_model,
            led_pos=led_pos, led_dir=led_dir, lighting=app.lighting, include_robot=True,
        )
        render_debug_overlay(
            app, vp_main, vp_w, vp_h, show_debug_rays=v.show_debug_rays, show_3d_map=v.show_3d_map, fbo=fbo
        )
        app.ctx.copy_framebuffer(resolve_fbo, fbo)  # MSAA resolve
        t1 = time.perf_counter()
        bgr = _read_bgr(tex)
        self._finish(STREAM_MAIN, req, vp_sig, bgr, t0, t1)

    def _finish(self, key: str, req: Any, sig: Any, bgr: np.ndarray, t0: float, t1: float) -> None:
        t2 = time.perf_counter()
        first = self.render_counts[key] == 0
        for d, ms in ((self.render_ms, (t1 - t0) * 1000.0), (self.readback_ms, (t2 - t1) * 1000.0)):
            d[key] = ms if first else d[key] * 0.8 + ms * 0.2
        self.render_counts[key] += 1
        self._sigs[key] = sig
        if key == STREAM_MAIN:
            now = time.monotonic()
            self._frame_times = [t for t in self._frame_times if now - t <= 1.0] + [now]
        self.hub.submit_frame(req, bgr)

    # -- arena.state topic -------------------------------------------------------------------

    def fps(self) -> int:
        now = time.monotonic()
        return len([t for t in self._frame_times if now - t <= 1.0])

    def build_state(self, app: AppContext) -> dict[str, Any]:
        r = app.robot
        st = r.map_stats()
        return {
            "pose": {"x": round(r.x, 4), "z": round(r.z, 4), "yaw_deg": round(math.degrees(r.yaw_rad), 2)},
            "nav": {
                "state": r.nav_state,
                "auto": bool(r.auto_explore),
                "returning": bool(getattr(r, "returning_to_start", False)),
                "finished": bool(getattr(r, "run_finished", False)),
            },
            "tof": {k[4:]: round(float(getattr(r, k)), 3) for k in TOF_FIELDS},
            "coverage": {
                "visited": int(st["visited_tiles"]),
                "total": int(st["total_tiles"]),
                "pct": round(float(st["coverage_pct"]), 1),
            },
            "victims": {
                "mapped": int(st["mapped_victims"]),
                "total": len(app.maze.victims),
                "signaling": bool(r.victim_signal.signaling),
                "label": r.victim_signal.signal_label,
                "reported": int(r.victim_signal.total_victims_found),
            },
            "fps": self.fps(),
        }

    def _publish_state(self, app: AppContext) -> None:
        if not self.topics.has_subscribers("arena.state"):
            return
        now = time.monotonic()
        if now - self._state_t < STATE_MIN_PERIOD_S:
            return
        self._state_t = now
        state = self.build_state(app)
        h = hash(repr(state))
        if h != self._state_hash:
            self._state_hash = h
            self.topics.publish("arena.state", state)

    def reset_state_hash(self) -> None:
        """Force the next tick to publish (a new subscriber needs the current value)."""
        self._state_hash = None
