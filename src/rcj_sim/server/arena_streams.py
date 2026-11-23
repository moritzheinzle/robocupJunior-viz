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
from .streams import FMT_BGR, FMT_RGBA_FLIP, StreamHub, StreamSpec
from .topics import TopicBus

STREAM_MAIN = "arena.main"
STREAM_CAM_L = "arena.cam.left"
STREAM_CAM_R = "arena.cam.right"
STREAM_KEYS = (STREAM_MAIN, STREAM_CAM_L, STREAM_CAM_R)
CAM_SIZE = (640, 480)
STATE_MIN_PERIOD_S = 0.05
CAM_MAX_HZ = 60.0  # animating cams re-render at most this often (forced frames bypass the cap)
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
    cam_pipeline: bool = False


def _read_bgr(tex: Any) -> np.ndarray:
    w, h = tex.size
    raw = np.frombuffer(tex.read(), dtype=np.uint8).reshape((h, w, 4))
    return np.ascontiguousarray(cv2.cvtColor(raw[::-1], cv2.COLOR_RGBA2BGR))


@dataclass
class _PendingRead:
    """A main-view readback issued into a PBO, completed on a later tick (or at once for forced frames)."""

    buf: Any
    req: Any
    sig: Any
    w: int
    h: int
    t0: float
    t1: float
    t_issue: float


class ArenaStreams:
    def __init__(self, hub: StreamHub, topics: TopicBus) -> None:
        self.hub = hub
        self.topics = topics
        self.cam_max_hz = CAM_MAX_HZ
        self.async_readback = True
        self._cam_t = {STREAM_CAM_L: 0.0, STREAM_CAM_R: 0.0}
        self._pending: list[_PendingRead] = []
        self._pbo_pool: dict[tuple[int, int], list[Any]] = {}
        self.view = ArenaView()
        self.detection: Any = None  # DetectionService, set by the engine
        self.sim_speed = 1.0
        self.replay_playing = False
        self.replay_idx = 0
        self._map_hash: Any = None
        self._map_t = 0.0
        self._maze_ref: Any = None
        self.maze_rev = 0
        self._sigs: dict[str, Any] = {}
        self._shadow_sig: Any = None
        self._rig_sig: Any = None
        # counters / timings (exposed for tests and perf reporting)
        self.render_counts = {k: 0 for k in STREAM_KEYS}
        self.rig_renders = 0
        self.render_ms = {k: 0.0 for k in STREAM_KEYS}
        self.readback_ms = {k: 0.0 for k in STREAM_KEYS}
        self.resolve_ms = {k: 0.0 for k in STREAM_KEYS}
        self._frame_times: list[float] = []
        self._state_hash: int | None = None
        self._state_t = 0.0

    @property
    def total_renders(self) -> int:
        return sum(self.render_counts.values()) + self.rig_renders

    # -- tick (engine thread) ----------------------------------------------------------------

    def tick(self, app: AppContext, animating: bool = False) -> None:
        if self.view.follow_robot and self.hub.has_subscribers(STREAM_MAIN):
            r = app.robot
            app.orbit.target = np.array([r.x, r.y + 0.05, r.z], dtype=np.float32)
        # The previous tick's PBO had a whole tick of GPU time: complete it first (its credit gets released and its
        # JPEG encode overlaps this tick's render). When not animating nothing follows to overlap with, so a frame
        # rendered this tick is completed at the end of it instead of waiting for the slow idle tick.
        self._flush(0)
        self._render_streams(app)
        if not animating:
            self._flush(0)
        self._publish_state(app)

    def _render_streams(self, app: AppContext) -> None:
        hub = self.hub
        wanted = {k: req for k in STREAM_KEYS if (req := hub.render_request(k, consume=False)) is not None}
        if not wanted:
            return
        v = self.view
        res = app.resources
        scene_sig = self.scene_sig(app)
        robot = app.robot
        robot_model = robot.model_matrix()
        l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = robot.side_cameras_and_leds()

        def ensure_shadow() -> None:
            self._ensure_shadow(app, scene_sig, robot_model, led_pos, led_dir)

        for key in (STREAM_CAM_L, STREAM_CAM_R):
            req = wanted.get(key)
            if req is None or not (req.forced or self._sigs.get(key) != scene_sig):
                continue
            if not req.forced and time.monotonic() - self._cam_t[key] < 1.0 / self.cam_max_hz:
                continue
            req = hub.render_request(key)
            if req is None:
                continue
            t0 = time.perf_counter()
            self.ensure_rig(app, scene_sig)
            t1 = time.perf_counter()
            bgr = None
            if v.cam_pipeline and self.detection is not None and self.detection.result is not None:
                det = self.detection.result.left if key == STREAM_CAM_L else self.detection.result.right
                if getattr(det, "out_bgr", None) is not None:
                    bgr = det.out_bgr
            if bgr is None:
                bgr = _read_bgr((app.rig.left if key == STREAM_CAM_L else app.rig.right).out_tex)
            self._cam_t[key] = time.monotonic()
            self._finish(key, req, scene_sig, bgr, t0, t1, meta=self._cam_meta(key))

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
        from ..render.pbr_renderer import resolve_render_flags

        flags = resolve_render_flags(app.lighting, "arena")
        fbo, resolve_fbo, tex = res.ensure_msaa_sim_fbo(app.ctx, vp_w, vp_h, MSAA_SAMPLES)
        cam_pos = app.orbit.position()
        view = mat4_look_at(cam_pos, app.orbit.target, _UP)
        vp_main = mat4_perspective(48.0, vp_w / max(vp_h, 1), 0.03, 25.0) @ view

        if flags.hdr_bloom:
            hdr_fbo, hdr_resolve_fbo, hdr_tex = res.ensure_hdr_msaa_sim_fbo(app.ctx, vp_w, vp_h, MSAA_SAMPLES)
            app.renderer.render_scene(
                fbo=hdr_fbo, viewport=(0, 0, vp_w, vp_h), vp_matrix=vp_main, cam_pos=cam_pos, robot_model=robot_model,
                led_pos=led_pos, led_dir=led_dir, lighting=app.lighting, include_robot=True,
                render_target="arena", hdr_output=True,
            )
            render_debug_overlay(
                app, vp_main, vp_w, vp_h, show_debug_rays=v.show_debug_rays, show_3d_map=v.show_3d_map, fbo=hdr_fbo
            )
            t_r = time.perf_counter()
            app.ctx.copy_framebuffer(hdr_resolve_fbo, hdr_fbo)  # MSAA HDR resolve
            app.renderer.post_process_hdr(hdr_tex, resolve_fbo, vp_w, vp_h, app.lighting.bloom_intensity)
        else:
            app.renderer.render_scene(
                fbo=fbo, viewport=(0, 0, vp_w, vp_h), vp_matrix=vp_main, cam_pos=cam_pos, robot_model=robot_model,
                led_pos=led_pos, led_dir=led_dir, lighting=app.lighting, include_robot=True,
                render_target="arena", hdr_output=False,
            )
            render_debug_overlay(
                app, vp_main, vp_w, vp_h, show_debug_rays=v.show_debug_rays, show_3d_map=v.show_3d_map, fbo=fbo
            )
            t_r = time.perf_counter()
            app.ctx.copy_framebuffer(resolve_fbo, fbo)  # MSAA resolve
        t1 = time.perf_counter()
        self._ema(self.resolve_ms, STREAM_MAIN, (t1 - t_r) * 1000.0)
        if not self.async_readback:
            self._finish(STREAM_MAIN, req, vp_sig, _read_bgr(tex), t0, t1)
            return
        # Async path: DMA the resolved image into a PBO now, complete the previous frame's PBO while this one
        # is in flight. Forced frames/keyframes complete synchronously so they arrive within the same tick.
        t_i = time.perf_counter()
        buf = self._acquire_pbo(app.ctx, vp_w, vp_h)
        resolve_fbo.read_into(buf, components=4, alignment=1)
        self.render_counts[STREAM_MAIN] += 1  # counted when rendered; the frame is delivered by a later flush
        self._pending.append(_PendingRead(buf, req, vp_sig, vp_w, vp_h, t0, t1, t_i))
        self._flush(0 if req.forced else 1)
        self._sigs[STREAM_MAIN] = vp_sig

    # -- shared render helpers ---------------------------------------------------------------

    def scene_sig(self, app: AppContext) -> tuple:
        """The render-gating signature; also invalidates cached stream signatures after a scene rebuild."""
        v = self.view
        sig = scene_signature(app, v.wall_preset_idx, v.alu_preset_idx, v.floor_preset_idx)
        res = app.resources
        if res.last_sim_sig is None:  # rebuild_scene invalidated everything -> redo shadow/rig/streams
            self._shadow_sig = self._rig_sig = None
            self._sigs.clear()
        res.last_sim_sig = sig
        return sig

    def _ensure_shadow(self, app: AppContext, scene_sig: tuple, robot_model: Any, led_pos: Any, led_dir: Any) -> None:
        if self._shadow_sig != scene_sig:
            self._shadow_sig = scene_sig
            app.renderer.begin_frame(app.lighting, led_pos=led_pos, led_dir=led_dir)
            app.renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=app.lighting)

    def ensure_rig(self, app: AppContext, scene_sig: tuple | None = None) -> None:
        """Render both fisheye cameras for the current scene unless they are already up to date."""
        if scene_sig is None:
            scene_sig = self.scene_sig(app)
        if self._rig_sig == scene_sig:
            return
        robot = app.robot
        robot_model = robot.model_matrix()
        l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = robot.side_cameras_and_leds()
        self._ensure_shadow(app, scene_sig, robot_model, led_pos, led_dir)
        self._rig_sig = scene_sig
        self.rig_renders += 1
        app.rig.render(
            renderer=app.renderer, left_pos=l_pos, left_rot=l_rot, right_pos=r_pos, right_rot=r_rot,
            robot_model=robot_model, led_pos=led_pos, led_dir=led_dir, lighting=app.lighting, params=app.fisheye,
        )

    def read_cams(self, app: AppContext) -> tuple[np.ndarray, np.ndarray]:
        self.ensure_rig(app)
        return _read_bgr(app.rig.left.out_tex), _read_bgr(app.rig.right.out_tex)

    def read_cam(self, app: AppContext, side: str) -> np.ndarray:
        """One fisheye camera frame (BGR) for the current scene; ``side`` is ``left`` or ``right``."""
        self.ensure_rig(app)
        return _read_bgr((app.rig.left if side == "left" else app.rig.right).out_tex)

    def invalidate_cams(self) -> None:
        """Re-render the cam streams on the next tick (new detection meta is available)."""
        self._sigs.pop(STREAM_CAM_L, None)
        self._sigs.pop(STREAM_CAM_R, None)

    def _cam_meta(self, key: str) -> bytes:
        det = self.detection
        if det is None:
            return b""
        m = det.cam_meta(STREAM_CAM_L if key == STREAM_CAM_L else STREAM_CAM_R, pipeline_view=self.view.cam_pipeline)
        return m.model_dump_json().encode() if m is not None else b""

    def _acquire_pbo(self, ctx: Any, w: int, h: int) -> Any:
        for k in [k for k in self._pbo_pool if k != (w, h)]:  # size changed: drop stale buffers
            for b in self._pbo_pool.pop(k):
                b.release()
        pool = self._pbo_pool.setdefault((w, h), [])
        return pool.pop() if pool else ctx.buffer(reserve=w * h * 4)

    def _flush(self, keep: int) -> None:
        """Complete pending readbacks (oldest first) until at most ``keep`` remain."""
        while len(self._pending) > keep:
            p = self._pending.pop(0)
            t_c = time.perf_counter()
            arr = np.empty((p.h, p.w, 4), dtype=np.uint8)
            p.buf.read_into(arr)
            self._pbo_pool.setdefault((p.w, p.h), []).append(p.buf)
            now = time.perf_counter()
            self._finish(
                STREAM_MAIN, p.req, p.sig, arr, p.t0, p.t1, fmt=FMT_RGBA_FLIP, count=False,
                readback_ms=((p.t_issue - p.t1) + (now - t_c)) * 1000.0,
            )

    @staticmethod
    def _ema(d: dict[str, float], key: str, ms: float) -> None:
        d[key] = ms if d[key] == 0.0 else d[key] * 0.8 + ms * 0.2

    def _finish(
        self, key: str, req: Any, sig: Any, bgr: np.ndarray, t0: float, t1: float, *, fmt: str = FMT_BGR,
        readback_ms: float | None = None, count: bool = True, meta: bytes = b"",
    ) -> None:
        t2 = time.perf_counter()
        if readback_ms is None:
            readback_ms = (t2 - t1) * 1000.0
        self._ema(self.render_ms, key, (t1 - t0) * 1000.0)
        self._ema(self.readback_ms, key, readback_ms)
        if count:
            self.render_counts[key] += 1
        self._sigs[key] = sig
        if key == STREAM_MAIN:
            now = time.monotonic()
            self._frame_times = [t for t in self._frame_times if now - t <= 1.0] + [now]
        self.hub.submit_frame(req, bgr, meta=meta, fmt=fmt)

    # -- arena.state topic -------------------------------------------------------------------

    def fps(self) -> int:
        now = time.monotonic()
        return len([t for t in self._frame_times if now - t <= 1.0])

    def build_state(self, app: AppContext) -> dict[str, Any]:
        r = app.robot
        st = r.map_stats()
        vs = r.victim_signal
        return {
            "pose": {
                "x": round(r.x, 4),
                "y": round(r.y, 4),
                "z": round(r.z, 4),
                "yaw_deg": round(math.degrees(r.yaw_rad), 2),
            },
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
                "signaling": bool(vs.signaling),
                "label": vs.signal_label,
                "reported": int(vs.total_victims_found),
                "timer_s": round(float(vs.signal_timer_s), 1),
                "blink_on": bool(vs.blink_on),
            },
            "sim": {
                "speed": float(self.sim_speed),
                "replay_playing": bool(self.replay_playing),
                "replay_idx": int(self.replay_idx),
                "replay_len": len(r.replay_frames),
            },
            "perf": {
                "render_ms": round(float(self.render_ms.get("arena.main", 0.0)), 1),
                "readback_ms": round(float(self.readback_ms.get("arena.main", 0.0)), 1),
                "encode_ms": round(float(getattr(self.hub, "encode_ms", 0.0)), 1),
            },
            "fps": self.fps(),
        }

    def note_maze(self, maze: Any) -> int:
        """Return the current ``maze_rev``, bumping it when ``maze`` is a new object (engine thread)."""
        if self._maze_ref is not maze:
            self._maze_ref = maze
            self.maze_rev += 1
            self._map_hash = None  # republish ``arena.map`` for the new maze
        return self.maze_rev

    def build_map(self, app: AppContext) -> dict[str, Any]:
        """Compact SLAM map for the client-side 2D view (see :class:`schemas.arena.ArenaMap`)."""
        r = app.robot
        maze = app.maze
        self.note_maze(maze)
        bits = {"north": 1, "east": 2, "south": 4, "west": 8}
        walls = [
            [int(c), int(rw), int(f), sum(bits.get(side, 0) for side in sides)]
            for (c, rw, f), sides in r.discovered_walls.items()
        ]
        floors = int(maze.max_level) + 1
        start = (maze.spawn.col, maze.spawn.row, 0)
        return {
            "maze_rev": self.maze_rev,
            "cols": int(maze.cols),
            "rows": int(maze.rows),
            "floors": int(floors),
            "tile_size_m": float(maze.settings.tile_size_m),
            "start": [int(x) for x in start],
            "visited": [[int(c), int(rw), int(f)] for (c, rw, f) in r.visited_tiles],
            "walls": walls,
            "victims": [
                {
                    "col": int(m["col"]), "row": int(m["row"]), "floor": int(m.get("floor", 0)),
                    "side": str(m.get("wall_side", "")), "label": str(m["label"]), "sub_label": str(m.get("sub_label", "")),
                    "conf": float(m["conf"]), "cam": str(m.get("cam", "")),
                }
                for m in r.mapped_victims
            ],
        }

    def _map_signature(self, app: AppContext) -> tuple:
        r = app.robot
        return (
            id(app.maze),
            len(r.visited_tiles),
            sum(len(s) for s in r.discovered_walls.values()),
            len(r.discovered_walls),
            tuple((m["col"], m["row"], m.get("wall_side"), m["label"], m.get("sub_label", "")) for m in r.mapped_victims),
        )

    def _publish_map(self, app: AppContext) -> None:
        if not self.topics.has_subscribers("arena.map"):
            return
        now = time.monotonic()
        if now - self._map_t < STATE_MIN_PERIOD_S:
            return
        self._map_t = now
        sig = self._map_signature(app)
        if sig != self._map_hash:
            self._map_hash = sig
            self.topics.publish("arena.map", self.build_map(app))

    def reset_map_hash(self) -> None:
        self._map_hash = None

    def _publish_state(self, app: AppContext) -> None:
        self._publish_map(app)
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
