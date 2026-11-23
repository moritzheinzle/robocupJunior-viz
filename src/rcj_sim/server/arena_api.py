"""REST routes for the Arena: robot/camera commands, lights, lens calibration, replay, state/map/maze snapshots.

GL-touching work goes through ``engine.call`` (engine thread). These handlers are plain ``def`` functions, so
Starlette runs them on its thread pool (the "io pool"): file reads/writes (lens calibration JSON) and the maze
export happen there, never on the GL thread. Settings-backed controls (lighting, lens, drive, ...) are patched
through the :class:`SettingsStore`, which persists them and applies them to the live ``AppContext``.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import Response

from ..core.app_context import AppContext
from ..core.robot_controller import ReplayFrame
from ..render.shaders import MAX_OVERHEAD_LIGHTS
from .arena_apply import lens_from_params
from .engine import Engine
from .paths import PathNotAllowed, resolve_allowed
from .schemas.arena import (
    ArenaMap,
    BlinkRequest,
    CommandResult,
    LensResult,
    LensSettings,
    LightSettings,
    LightsResult,
    OnOff,
    PathRequest,
    ReplayLoad,
    ReplaySeek,
    ReplayStatus,
    RobotPose,
    SimSpeedRequest,
)
from .schemas.ws import ArenaState
from .schemas.vision_events import (
    VisionEventsResponse,
    VisionExportRequest,
    VisionExportResult,
    VisionRecordRequest,
    VisionRecordStatus,
)
from .settings import SettingsError, SettingsStore
from .vision_events import export_events_to_dataset

T = TypeVar("T")
CALL_TIMEOUT_S = 15.0

# Positions of the 2nd, 3rd, ... overhead diffuser (same pattern as the legacy desktop UI "Add Diffuser" button).
_NEW_LIGHT = dict(intensity=2.4, size=0.8)


def build_replay_status(engine: Engine, a: AppContext) -> ReplayStatus:
    frames = a.robot.replay_frames
    idx = max(0, min(engine.replay_idx, len(frames) - 1)) if frames else 0
    return ReplayStatus(
        loaded=bool(frames), playing=bool(engine.replay_playing and frames), idx=idx, length=len(frames),
        time_s=float(frames[idx].sim_time_s) if frames else 0.0,
    )


def install_replay(engine: Engine, a: AppContext, frames: list[ReplayFrame], play: bool) -> ReplayStatus:
    """Make ``frames`` the live arena replay (engine thread)."""
    a.robot.auto_explore = False
    a.robot.replay_frames = list(frames)
    engine.replay_idx = 0
    engine.replay_playing = play
    a.robot.apply_replay_frame(0)
    return build_replay_status(engine, a)


def register_arena(
    app: FastAPI,
    engine: Engine,
    settings: SettingsStore,
    file_roots: Callable[[], list[Path]],
    runs: Any = None,
) -> None:
    def call(fn: Callable[[AppContext], T]) -> T:
        try:
            return engine.call(fn).result(CALL_TIMEOUT_S)
        except FutureTimeout:
            raise HTTPException(504, "engine did not answer in time") from None
        except RuntimeError as exc:
            if "not running" in str(exc) or "stopped" in str(exc):
                raise HTTPException(503, str(exc)) from None
            raise

    def patch(p: dict[str, Any]) -> Any:
        try:
            return settings.apply_patch(p)
        except SettingsError as exc:
            raise HTTPException(422, detail=exc.errors or str(exc)) from None

    def path_of(req: PathRequest) -> Path:
        try:
            return resolve_allowed(req.path, file_roots(), base=engine.root_dir)
        except PathNotAllowed as exc:
            raise HTTPException(403, str(exc)) from None

    # -- snapshots ---------------------------------------------------------------------------------

    @app.get("/api/arena/state", response_model=ArenaState)
    def get_state() -> dict[str, Any]:
        return call(engine.arena.build_state)

    @app.get("/api/arena/map", response_model=ArenaMap)
    def get_map() -> dict[str, Any]:
        return call(engine.arena.build_map)

    @app.get("/api/arena/maze")
    def get_maze() -> dict[str, Any]:
        """The current maze as an RCJMaze 2027.1 document (for the client-side 2D map)."""
        from ..core.maze_generator import maze_data_to_rcjmaze_2027

        maze = call(lambda a: a.maze)
        return maze_data_to_rcjmaze_2027(maze)

    # -- robot / camera commands -------------------------------------------------------------------

    @app.post("/api/arena/robot/reset", response_model=CommandResult)
    def robot_reset() -> CommandResult:
        def f(a: AppContext) -> None:
            a.robot.auto_explore = False
            engine.replay_playing = False
            a.robot.reset_to_spawn()

        call(f)
        return CommandResult()

    @app.post("/api/arena/robot/auto", response_model=OnOff)
    def robot_auto(body: OnOff = Body(default_factory=OnOff)) -> OnOff:
        def f(a: AppContext) -> bool:
            a.robot.auto_explore = (not a.robot.auto_explore) if body.on is None else body.on
            if a.robot.auto_explore:
                engine.replay_playing = False
            return a.robot.auto_explore

        return OnOff(on=call(f))

    @app.post("/api/arena/robot/pose", response_model=CommandResult)
    def robot_pose(body: RobotPose) -> CommandResult:
        def f(a: AppContext) -> None:
            r = a.robot
            r.auto_explore = False
            engine.replay_playing = False
            r.x, r.z = float(body.x), float(body.z)
            r.y = float(body.y) if body.y is not None else float(a.maze.elevation_at(r.x, r.z))
            if body.yaw is not None:
                r.yaw_rad = float(body.yaw)
            a.orbit.target = np.array([r.x, r.y + 0.05, r.z], dtype=np.float32)

        call(f)
        return CommandResult()

    @app.post("/api/arena/robot/blink", response_model=CommandResult)
    def robot_blink(body: BlinkRequest = Body(default_factory=BlinkRequest)) -> CommandResult:
        """Trigger the stand-and-blink victim signal now (409 while victim signaling is disabled)."""

        def f(a: AppContext) -> bool:
            r = a.robot
            return r.victim_signal.trigger(r.current_tile(), body.label)

        if not call(f):
            raise HTTPException(409, "victim signaling is disabled (arena.signal.enable)")
        return CommandResult()

    @app.post("/api/arena/robot/clear-map", response_model=CommandResult)
    def robot_clear_map() -> CommandResult:
        call(lambda a: a.robot.clear_map())
        return CommandResult()

    @app.post("/api/arena/camera/center", response_model=CommandResult)
    def camera_center() -> CommandResult:
        patch({"arena": {"follow_robot": False}})

        def f(a: AppContext) -> None:
            engine.arena.view.follow_robot = False  # do not wait for the settings round trip
            a.orbit.center_on_maze(a.maze, reset_distance=True)

        call(f)
        return CommandResult()

    @app.post("/api/arena/camera/follow", response_model=OnOff)
    def camera_follow(body: OnOff = Body(default_factory=OnOff)) -> OnOff:
        cur = settings.get().arena.follow_robot
        want = (not cur) if body.on is None else body.on
        patch({"arena": {"follow_robot": want}})
        return OnOff(on=want)

    @app.post("/api/arena/sim-speed", response_model=SimSpeedRequest)
    def sim_speed(body: SimSpeedRequest) -> SimSpeedRequest:
        patch({"arena": {"sim_speed": body.speed}})
        return body

    # -- lights ------------------------------------------------------------------------------------

    @app.post("/api/arena/lights", response_model=LightsResult)
    def add_light(body: LightSettings | None = Body(default=None)) -> LightsResult:
        cur = settings.get().arena.lighting.lights
        if len(cur) >= MAX_OVERHEAD_LIGHTS:
            raise HTTPException(409, f"at most {MAX_OVERHEAD_LIGHTS} overhead lights")
        if body is None:
            n = len(cur)
            body = LightSettings(
                offset_x=0.55 if n % 2 == 1 else -0.55, offset_z=0.45 if (n // 2) % 2 == 0 else -0.45, **_NEW_LIGHT
            )
        new = patch({"arena": {"lighting": {"lights": [x.model_dump() for x in cur] + [body.model_dump()]}}})
        return LightsResult(lights=new.arena.lighting.lights)

    @app.delete("/api/arena/lights/{idx}", response_model=LightsResult)
    def remove_light(idx: int) -> LightsResult:
        cur = settings.get().arena.lighting.lights
        if not 0 <= idx < len(cur):
            raise HTTPException(404, f"no light {idx}")
        if len(cur) <= 1:
            raise HTTPException(409, "at least one overhead light is required")
        rest = [x.model_dump() for i, x in enumerate(cur) if i != idx]
        new = patch({"arena": {"lighting": {"lights": rest}}})
        return LightsResult(lights=new.arena.lighting.lights)

    # -- lens --------------------------------------------------------------------------------------

    @app.post("/api/arena/lens/load", response_model=LensResult)
    def lens_load(body: PathRequest) -> LensResult:
        """Load an OpenCV fisheye calibration JSON into ``arena.lens`` (file I/O on the io pool)."""
        from ..render.fisheye_rig import FisheyeParams

        p = path_of(body)
        params = FisheyeParams(**settings.get().arena.lens.model_dump())
        try:
            params.load_calibration_json(p)
            lens = lens_from_params(params)
        except FileNotFoundError:
            raise HTTPException(404, f"{body.path}: not found") from None
        except Exception as exc:  # bad JSON / out of range values
            raise HTTPException(422, f"{body.path}: {exc}") from None
        new = patch({"arena": {"lens": lens.model_dump()}})
        return LensResult(path=str(p), lens=new.arena.lens)

    @app.post("/api/arena/lens/save", response_model=LensResult)
    def lens_save(body: PathRequest) -> LensResult:
        from ..render.fisheye_rig import FisheyeParams
        from .arena_streams import CAM_SIZE

        p = path_of(body)
        lens = settings.get().arena.lens
        try:
            FisheyeParams(**lens.model_dump()).save_calibration_json(p, CAM_SIZE[0], CAM_SIZE[1])
        except OSError as exc:
            raise HTTPException(500, f"{body.path}: {exc}") from None
        return LensResult(path=str(p), lens=lens)

    @app.post("/api/arena/lens/reset", response_model=LensResult)
    def lens_reset() -> LensResult:
        new = patch({"arena": {"lens": LensSettings().model_dump()}})
        return LensResult(lens=new.arena.lens)

    # -- replay ------------------------------------------------------------------------------------

    def replay_status(a: AppContext) -> ReplayStatus:
        return build_replay_status(engine, a)

    @app.get("/api/arena/replay", response_model=ReplayStatus)
    def replay_get() -> ReplayStatus:
        return call(replay_status)

    @app.post("/api/arena/replay", response_model=ReplayStatus)
    def replay_load(body: ReplayLoad) -> ReplayStatus:
        """Load recorded frames as the replay (an eval run's ``replay.npz`` goes through this in the eval chunk)."""

        frames = [ReplayFrame(**fr.model_dump()) for fr in body.frames]
        return call(lambda a: install_replay(engine, a, frames, body.play))

    @app.delete("/api/arena/replay", response_model=ReplayStatus)
    def replay_clear() -> ReplayStatus:
        def f(a: AppContext) -> ReplayStatus:
            a.robot.replay_frames = []
            engine.replay_idx = 0
            engine.replay_playing = False
            return replay_status(a)

        return call(f)

    def need_replay(a: AppContext) -> None:
        if not a.robot.replay_frames:
            raise HTTPException(409, "no replay loaded (run auto-explore first or POST /api/arena/replay)")

    @app.post("/api/arena/replay/play", response_model=ReplayStatus)
    def replay_play() -> ReplayStatus:
        def f(a: AppContext) -> ReplayStatus:
            need_replay(a)
            a.robot.auto_explore = False
            if engine.replay_idx >= len(a.robot.replay_frames) - 1:
                engine.replay_idx = 0
            engine.replay_playing = True
            return replay_status(a)

        return call(f)

    @app.post("/api/arena/replay/pause", response_model=ReplayStatus)
    def replay_pause() -> ReplayStatus:
        def f(a: AppContext) -> ReplayStatus:
            need_replay(a)
            engine.replay_playing = False
            return replay_status(a)

        return call(f)

    @app.post("/api/arena/replay/seek", response_model=ReplayStatus)
    def replay_seek(body: ReplaySeek) -> ReplayStatus:
        def f(a: AppContext) -> ReplayStatus:
            need_replay(a)
            a.robot.auto_explore = False
            engine.replay_playing = False
            engine.replay_idx = min(body.idx, len(a.robot.replay_frames) - 1)
            a.robot.apply_replay_frame(engine.replay_idx)
            return replay_status(a)

        return call(f)

    # -- vision events & hard-example mining ---------------------------------------------------

    @app.post("/api/arena/cam-pipeline", response_model=CommandResult)
    def set_cam_pipeline(body: OnOff) -> CommandResult:
        engine.arena.view.cam_pipeline = bool(body.on)
        engine.arena.invalidate_cams()
        engine.wake()
        return CommandResult(ok=True, detail="pipeline" if body.on else "raw")

    @app.get("/api/arena/vision-events", response_model=VisionEventsResponse)
    def list_arena_vision_events() -> VisionEventsResponse:
        rec = engine.detection.events
        recording, run_id = rec.status()
        return VisionEventsResponse(recording=recording, run_id=run_id, events=rec.list_events())

    @app.post("/api/arena/vision-events/record", response_model=VisionRecordStatus)
    def toggle_arena_vision_record(body: VisionRecordRequest) -> VisionRecordStatus:
        rec = engine.detection.events
        if body.on:
            recording, cur_id = rec.status()
            if recording and cur_id:
                return VisionRecordStatus(recording=True, run_id=cur_id)
            if runs is None:
                raise HTTPException(503, "RunStore unavailable")
            r = runs.create(kind="eval", name=(body.name or "Arena Vision Capture").strip())
            rec.start_recording(r.id, runs.run_dir(r.id))
            return VisionRecordStatus(recording=True, run_id=r.id)
        prev_id = rec.stop_recording()
        if prev_id and runs is not None:
            try:
                runs.finish(prev_id, "succeeded", summary={"vision_events": True})
            except Exception:
                pass
        return VisionRecordStatus(recording=False, run_id=prev_id)

    @app.get("/api/arena/vision-events/{event_id}/image")
    def get_arena_vision_event_image(event_id: str) -> Response:
        jpeg = engine.detection.events.get_image(event_id)
        if jpeg is None:
            raise HTTPException(404, "Vision event image not found")
        return Response(content=jpeg, media_type="image/jpeg")

    @app.post("/api/arena/vision-events/export", response_model=VisionExportResult)
    def export_arena_vision_events(body: VisionExportRequest) -> VisionExportResult:
        try:
            return export_events_to_dataset(
                datasets_root=engine.root_dir / "datasets",
                dataset_name=body.dataset_name,
                items=body.items,
                recorder=engine.detection.events,
                run_dir_resolver=(runs.run_dir if runs is not None else (lambda rid: engine.root_dir / "runs" / rid)),
                target_size=body.target_size,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

