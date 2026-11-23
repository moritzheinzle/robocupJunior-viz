"""Engine thread: the only thread that touches GL, ``AppContext`` and the robot.

Everything else talks to it through :meth:`Engine.call` (futures) or :class:`InputState`
(high-rate input such as held keys), see docs/WEB_MIGRATION_PLAN.md section 1.1.
"""

from __future__ import annotations

import logging
import math
import queue
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import moderngl

from ..core.app_context import AppContext
from ..core.live_api import LiveRunState
from ..core.maze_schema import load_maze
from ..core.sim_tick import step_sim
from .arena_streams import ARENA_SPECS, STREAM_CAM_L, STREAM_CAM_R, STREAM_MAIN, ArenaStreams
from .data_streams import DATA_SPECS, DataStreams
from .detection import DetectionService
from .evolve_service import EvolveService
from .robot_service import ROBOT_SPECS
from .jobs import GL_BUDGET_IDLE_S, GL_BUDGET_INTERACTIVE_S, JobManager
from .streams import StreamHub
from .topics import TopicBus
from .vision_streams import VisionStreams

log = logging.getLogger(__name__)

T = TypeVar("T")

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_MAZE = ROOT_DIR / "assets" / "sample_maze.json"

ANIM_TIMEOUT_S = 1.0 / 120.0
IDLE_TIMEOUT_S = 0.1
GL_WORK_TIMEOUT_S = 0.001

_FWD_KEYS = {"w": 1.0, "up": 1.0, "arrowup": 1.0, "s": -1.0, "down": -1.0, "arrowdown": -1.0}
_TURN_KEYS = {"a": 1.0, "left": 1.0, "arrowleft": 1.0, "d": -1.0, "right": -1.0, "arrowright": -1.0}


@dataclass
class InputSnapshot:
    fwd: float
    turn: float
    keys_held: bool
    toggle_auto_explore: bool
    orbit_dyaw: float
    orbit_dpitch: float
    zoom: float
    pan_dx: float = 0.0
    pan_dy: float = 0.0
    set_auto: bool | None = None
    reset_robot: bool = False


@dataclass
class InputState:
    """Lock-protected high-rate input, written by any thread and consumed once per engine tick."""

    _lock: threading.Lock = field(default_factory=threading.Lock)
    _keys: set[str] = field(default_factory=set)
    _toggle_auto: bool = False
    _orbit_dyaw: float = 0.0
    _orbit_dpitch: float = 0.0
    _zoom: float = 0.0
    _pan_dx: float = 0.0
    _pan_dy: float = 0.0
    _set_auto: bool | None = None
    _reset: bool = False
    _wake: threading.Event | None = None

    def set_key(self, key: str, down: bool) -> None:
        key = key.lower()
        with self._lock:
            (self._keys.add if down else self._keys.discard)(key)
        self._poke()

    def release_all(self) -> None:
        with self._lock:
            self._keys.clear()
        self._poke()

    def toggle_auto_explore(self) -> None:
        with self._lock:
            self._toggle_auto = True
        self._poke()

    def set_auto_explore(self, on: bool) -> None:
        with self._lock:
            self._set_auto = on
        self._poke()

    def reset_robot(self) -> None:
        with self._lock:
            self._reset = True
        self._poke()

    def orbit(self, dyaw: float = 0.0, dpitch: float = 0.0, zoom: float = 0.0) -> None:
        with self._lock:
            self._orbit_dyaw += dyaw
            self._orbit_dpitch += dpitch
            self._zoom += zoom
        self._poke()

    def pan(self, dx: float, dy: float) -> None:
        with self._lock:
            self._pan_dx += dx
            self._pan_dy += dy
        self._poke()

    def held(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._keys)

    def snapshot(self) -> InputSnapshot:
        """Return the current input and clear the one-shot accumulators."""
        with self._lock:
            fwd = sum(v for k, v in _FWD_KEYS.items() if k in self._keys)
            turn = sum(v for k, v in _TURN_KEYS.items() if k in self._keys)
            snap = InputSnapshot(
                fwd=max(-1.0, min(1.0, fwd)),
                turn=max(-1.0, min(1.0, turn)),
                keys_held=bool(self._keys),
                toggle_auto_explore=self._toggle_auto,
                orbit_dyaw=self._orbit_dyaw,
                orbit_dpitch=self._orbit_dpitch,
                zoom=self._zoom,
                pan_dx=self._pan_dx,
                pan_dy=self._pan_dy,
                set_auto=self._set_auto,
                reset_robot=self._reset,
            )
            self._toggle_auto = False
            self._set_auto = None
            self._reset = False
            self._orbit_dyaw = self._orbit_dpitch = self._zoom = 0.0
            self._pan_dx = self._pan_dy = 0.0
        return snap

    def _poke(self) -> None:
        if self._wake is not None:
            self._wake.set()


@dataclass
class GLInfo:
    backend: str = ""
    renderer: str = ""
    vendor: str = ""
    version: str = ""

    def as_dict(self) -> dict[str, str]:
        return {"backend": self.backend, "renderer": self.renderer, "vendor": self.vendor, "version": self.version}


class Engine:
    """Owns the engine thread, the GL context and the :class:`AppContext`."""

    def __init__(
        self,
        maze_path: Path | None = None,
        calib_path: Path | None = None,
        gl: str = "auto",
        root_dir: Path = ROOT_DIR,
    ) -> None:
        if gl not in ("auto", "egl", "glfw"):
            raise ValueError(f"gl must be auto|egl|glfw, got {gl!r}")
        self.maze_path = Path(maze_path) if maze_path else DEFAULT_MAZE
        self.calib_path = calib_path
        self.gl_mode = gl
        self.root_dir = root_dir
        self.input = InputState()
        self.gl_info = GLInfo()
        self.maze_status = ""
        # Replay playback state (mirrors UIState.replay_* for the legacy desktop UI loop).
        self.replay_playing = False
        self.replay_idx = 0
        self.sim_speed = 1.0
        self.max_fps = 120
        self.tick_count = 0
        # Live HTTP API state (``--live-api``). HTTP handlers only write it (under its lock); the engine thread reads it.
        self.live_state: LiveRunState | None = None
        self._live_pose_seq = 0

        self._wake = threading.Event()
        self.input._wake = self._wake
        self.hub = StreamHub([*ARENA_SPECS, *DATA_SPECS, *ROBOT_SPECS], wake=self._wake.set, encoders=3)
        self.topics = TopicBus()
        self.arena = ArenaStreams(self.hub, self.topics)
        self.data = DataStreams(self.hub)
        self.detection = DetectionService()
        self.arena.detection = self.detection
        self.vision = VisionStreams(self.hub, self.arena, self.data, self.detection, self._wake.set,
                                    live_state=lambda: self.live_state)
        # Latest ``(app, force) -> None`` that applies the arena settings (set by ``arena_apply.install_arena_settings``).
        self.arena_apply: Callable[..., None] | None = None
        self._arena_applied: tuple | None = None
        self.jobs = JobManager(self.topics, on_gl_call=self.call, wake=self._wake.set)
        self.evolve = EvolveService(self.hub, self.jobs, self._wake.set)
        # ``fn(app)`` callbacks run on the engine thread at shutdown, before the AppContext is released (private GL
        # scenes of services, e.g. the eval debug view, free their objects here).
        self.gl_cleanup: list[Callable[[AppContext], None]] = []
        self._cmds: queue.SimpleQueue[tuple[Callable[[AppContext], Any], Future]] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._start_error: BaseException | None = None
        self._stop = threading.Event()
        self._closed = False
        self._glfw_window: Any = None
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self, timeout: float = 120.0) -> Engine:
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("Engine already started")
            self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
            self._thread.start()
        if not self._ready.wait(timeout):
            raise TimeoutError("Engine did not become ready")
        if self._start_error is not None:
            self._thread.join(5.0)
            raise RuntimeError(f"Engine failed to start: {self._start_error}") from self._start_error
        return self

    def stop(self, timeout: float = 15.0) -> None:
        with self._lock:
            thread = self._thread
            if thread is None or self._closed:
                return
            self._closed = True
        self._stop.set()
        self._wake.set()
        thread.join(timeout)
        self.jobs.shutdown()
        self.hub.close()
        self.detection.close()
        self.vision.close()
        self.evolve.close()

    def __enter__(self) -> Engine:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- public API --------------------------------------------------------------------------

    def call(self, fn: Callable[[AppContext], T]) -> Future[T]:
        """Run ``fn(app)`` on the engine thread; the returned future carries the result or exception."""
        fut: Future[T] = Future()
        if self._stop.is_set() or self._thread is None:
            fut.set_exception(RuntimeError("Engine is not running"))
            return fut
        self._cmds.put((fn, fut))
        self._wake.set()
        return fut

    def wake(self) -> None:
        self._wake.set()

    # -- engine thread -----------------------------------------------------------------------

    def _create_context(self) -> moderngl.Context:
        errors: list[str] = []
        if self.gl_mode in ("auto", "egl"):
            try:
                ctx = moderngl.create_standalone_context(backend="egl")
                self.gl_info.backend = "egl"
                return ctx
            except Exception as exc:  # noqa: BLE001
                errors.append(f"egl: {exc}")
                if self.gl_mode == "egl":
                    raise RuntimeError("; ".join(errors)) from exc
                log.warning("EGL context failed (%s), falling back to hidden GLFW window", exc)
        try:
            import glfw

            if not glfw.init():
                raise RuntimeError("glfw.init() failed")
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            win = glfw.create_window(640, 480, "rcj-sim-engine", None, None)
            if not win:
                glfw.terminate()
                raise RuntimeError("glfw.create_window() failed")
            glfw.make_context_current(win)
            self._glfw_window = win
            self.gl_info.backend = "glfw"
            return moderngl.create_context()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"glfw: {exc}")
            raise RuntimeError("; ".join(errors)) from exc

    def _run(self) -> None:
        winmm = None
        if sys.platform == "win32":
            try:
                import ctypes

                winmm = ctypes.windll.winmm  # type: ignore[attr-defined]
                winmm.timeBeginPeriod(1)
            except Exception:  # noqa: BLE001
                winmm = None
        ctx: moderngl.Context | None = None
        app: AppContext | None = None
        try:
            try:
                ctx = self._create_context()
                info = ctx.info
                self.gl_info.renderer = str(info.get("GL_RENDERER", ""))
                self.gl_info.vendor = str(info.get("GL_VENDOR", ""))
                self.gl_info.version = str(info.get("GL_VERSION", ""))
                maze = load_maze(self.maze_path)
                app = AppContext(ctx, self.root_dir, maze, calib_path=self.calib_path)
                self.maze_status = app.rebuild_scene(maze, reset_robot=True)
            except BaseException as exc:  # noqa: BLE001
                self._start_error = exc
                self._stop.set()
                return
            finally:
                self._ready.set()
            self._loop(app)
        finally:
            if winmm is not None:
                try:
                    winmm.timeEndPeriod(1)
                except Exception:  # noqa: BLE001
                    pass
            self._stop.set()
            self.jobs.close_gl()
            self._drain_cmds_with_error()
            for cleanup in self.gl_cleanup:
                try:
                    cleanup(app)  # type: ignore[arg-type]
                except Exception:
                    log.exception("gl cleanup failed")
            if app is not None:
                try:
                    app.release()
                except Exception:
                    log.exception("AppContext.release failed")
            if ctx is not None:
                try:
                    ctx.release()
                except Exception:
                    pass
            if self._glfw_window is not None:
                try:
                    import glfw

                    glfw.destroy_window(self._glfw_window)
                    glfw.terminate()
                except Exception:
                    pass

    def _reapply_arena_if_needed(self, app: AppContext) -> None:
        """Apply the arena settings on a new settings value, or force-apply after the scene/robot was rebuilt."""
        fn = self.arena_apply
        if fn is None:
            return
        key = (id(fn), id(app.robot), id(app.wall_item), id(app.posts_item), id(app.white_floor_item))
        prev = self._arena_applied
        if key == prev:
            return
        self._arena_applied = key
        force = prev is None or prev[1:] != key[1:]
        try:
            fn(app, force=force)
        except Exception:
            log.exception("applying arena settings failed")

    def _drain_cmds_with_error(self) -> None:
        while True:
            try:
                _fn, fut = self._cmds.get_nowait()
            except queue.Empty:
                return
            fut.set_exception(RuntimeError("Engine stopped"))

    def _loop(self, app: AppContext) -> None:
        prev = time.perf_counter()
        animating = False
        next_wait = 0.0
        while not self._stop.is_set():
            if next_wait > 0.0005:
                self._wake.wait(next_wait)
            self._wake.clear()
            if self._stop.is_set():
                break
            tick_start = time.perf_counter()
            # 1. drain commands
            while True:
                try:
                    fn, fut = self._cmds.get_nowait()
                except queue.Empty:
                    break
                if not fut.set_running_or_notify_cancel():
                    continue
                try:
                    fut.set_result(fn(app))
                except BaseException as exc:  # noqa: BLE001
                    fut.set_exception(exc)

            self._reapply_arena_if_needed(app)

            # 2. input + physics
            now = time.perf_counter()
            dt = max(1e-4, min(0.1, now - prev))
            prev = now
            robot = app.robot
            snap = self.input.snapshot()
            if snap.reset_robot:
                robot.auto_explore = False
                robot.reset_to_spawn()
            if snap.set_auto is not None:
                robot.auto_explore = snap.set_auto
            if snap.toggle_auto_explore:
                robot.auto_explore = not robot.auto_explore
            if snap.orbit_dyaw or snap.orbit_dpitch:
                app.orbit.yaw -= snap.orbit_dyaw
                app.orbit.pitch = max(0.15, min(1.48, app.orbit.pitch + snap.orbit_dpitch))
            if snap.zoom:
                app.orbit.zoom(snap.zoom)
            if snap.pan_dx or snap.pan_dy:
                orb = app.orbit
                pan_scale = orb.distance * 0.0014
                orb.target[0] -= (snap.pan_dx * math.cos(orb.yaw) + snap.pan_dy * math.sin(orb.yaw)) * pan_scale
                orb.target[2] -= (-snap.pan_dx * math.sin(orb.yaw) + snap.pan_dy * math.cos(orb.yaw)) * pan_scale

            live = self.live_state
            pose_new = False
            if live is not None:
                seq = live.pose_seq
                pose_new = seq != self._live_pose_seq and not robot.auto_explore
                self._live_pose_seq = seq
            animating = (
                robot.auto_explore or snap.keys_held or self.replay_playing or robot.victim_signal.signaling or pose_new
            )
            if animating:
                try:
                    res = step_sim(
                        app,
                        dt,
                        snap.fwd,
                        snap.turn,
                        need_sim=robot.auto_explore or robot.victim_signal.signaling or pose_new,
                        replay_playing=self.replay_playing,
                        replay_idx=self.replay_idx,
                        sim_speed=self.sim_speed,
                        ext_pose_fn=live.get_pose_copy if live is not None else None,
                    )
                    self.replay_playing = res.replay_playing
                    self.replay_idx = res.replay_idx
                except Exception:
                    log.exception("sim tick failed")
                self.tick_count += 1

            # 2a. victim detection (worker thread) + stand & blink
            try:
                self.detection.tick(
                    self, app, animating=animating, dt=dt,
                    cams_wanted=self.hub.has_subscribers(STREAM_CAM_L) or self.hub.has_subscribers(STREAM_CAM_R),
                )
            except Exception:
                log.exception("detection tick failed")

            # 2b. GL-job slices inside the per-tick budget (before rendering so the view shows fresh state)
            if self.jobs.gl_pending():
                interactive = animating and self.hub.has_subscribers(STREAM_MAIN)
                budget = GL_BUDGET_INTERACTIVE_S if interactive else GL_BUDGET_IDLE_S
                try:
                    ran = self.jobs.gl_tick(app, budget) > 0
                except Exception:
                    ran = False
                    log.exception("GL job tick failed")
                if ran and not animating:
                    self.tick_count += 1

            # 3. render-on-demand streams + state topic (no-ops while nothing is subscribed)
            self.arena.sim_speed = self.sim_speed
            self.arena.replay_playing = self.replay_playing
            self.arena.replay_idx = self.replay_idx
            try:
                self.arena.tick(app, animating)
            except Exception:
                log.exception("arena stream tick failed")
            try:
                self.data.tick()
            except Exception:
                log.exception("data stream tick failed")
            try:
                self.vision.tick(app)
            except Exception:
                log.exception("vision stream tick failed")
            try:
                self.evolve.tick()
            except Exception:
                log.exception("evolve stream tick failed")

            idle = GL_WORK_TIMEOUT_S if self.jobs.gl_pending() else IDLE_TIMEOUT_S
            anim_timeout = 1.0 / max(1, int(self.max_fps))
            tick_elapsed = time.perf_counter() - tick_start
            next_wait = max(0.001, anim_timeout - tick_elapsed) if animating else idle
