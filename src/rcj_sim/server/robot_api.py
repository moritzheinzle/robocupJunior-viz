"""Robot section REST (chunk G1): link status/connect/disconnect and the streamer actions.

Nothing here accepts a host: the target is always ``robot.connection`` from the settings. Connecting is explicit
(``POST /api/robot/link/connect``); a fresh server never contacts the robot. Streams ``robot.vision`` and
``robot.calib`` and the topic ``robot.telemetry`` are served over ``/ws``.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from ..hardware.robot_config import InvalidRobotConfig
from ..hardware.robot_link import LinkError
from .engine import Engine
from .jobs import JobInfo
from .robot_calib import CalibRejected, CalibService
from .robot_deploy import DeployRejected, DeployService
from .robot_power import PowerDenied, PowerFailed, PowerService
from .robot_service import RobotBusy, RobotService
from .runs import RunStore
from .schemas.robot import (
    CalibApplyRequest,
    CalibApplyResult,
    CalibCaptureRequest,
    CalibCaptureResult,
    CalibClearResult,
    CalibFolder,
    CalibPushResult,
    CalibRunRequest,
    CalibSetStatus,
    DeployRequest,
    LinkRequest,
    ModeRequest,
    PowerRequest,
    PowerResponse,
    RobotStatus,
    StreamerResult,
)
from .vision_tabs import VisionTabs


def register_robot(app: FastAPI, robot: RobotService, engine: Engine, runs: RunStore, tabs: VisionTabs) -> None:
    deploy = DeployService(robot, engine, runs, tabs, app.state.tester)
    app.state.deploy = deploy
    calib = CalibService(robot, engine, runs)
    app.state.calib = calib
    power = PowerService(robot)
    app.state.power = power

    @app.get("/api/robot/status", response_model=RobotStatus)
    def robot_status() -> RobotStatus:
        return robot.status()

    @app.post("/api/robot/link/connect", response_model=RobotStatus)
    def link_connect(body: LinkRequest) -> RobotStatus:
        """Start polling one endpoint of the configured robot. 409 when no host is configured."""
        try:
            robot.link.connect(body.endpoint)
        except LinkError as exc:
            raise HTTPException(409, str(exc)) from None
        return robot.status()

    @app.post("/api/robot/link/disconnect", response_model=RobotStatus)
    def link_disconnect(body: LinkRequest) -> RobotStatus:
        robot.link.disconnect(body.endpoint)
        return robot.status()

    def _action(fn) -> StreamerResult:  # noqa: ANN001
        try:
            return fn()
        except InvalidRobotConfig as exc:
            raise HTTPException(409, str(exc)) from None
        except RobotBusy as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/robot/streamer/start", response_model=StreamerResult)
    def streamer_start() -> StreamerResult:
        """Start ``rcj_vision_stream`` over SSH with the ``robot.streamer`` options on the configured host."""
        return _action(robot.start_streamer)

    @app.post("/api/robot/streamer/stop", response_model=StreamerResult)
    def streamer_stop() -> StreamerResult:
        return _action(robot.stop_streamer)

    @app.post("/api/robot/streamer/refresh", response_model=StreamerResult)
    def streamer_refresh() -> StreamerResult:
        """Is the remote process running? Also returns the tail of its log."""
        return _action(robot.refresh_streamer)

    @app.post("/api/robot/streamer/mode", response_model=StreamerResult)
    def streamer_mode(body: ModeRequest) -> StreamerResult:
        return _action(lambda: robot.set_mode(body.mode))

    @app.post("/api/robot/deploy", response_model=JobInfo)
    def robot_deploy(body: DeployRequest) -> JobInfo:
        """Deploy to the configured robot as ONE job (poll ``/api/jobs/{id}``, log at ``/api/jobs/{id}/log``) and record a
        ``deploy`` run. Steps run in order model, vision, calib_server; the first failure stops the rest. Cancel with
        ``POST /api/jobs/{id}/cancel``. 409: no host configured, or another SSH action (streamer or deploy) is running.
        404: unknown model/run/tab. 422: bad model reference (outside models/, traversal) or a missing model/tab."""
        try:
            return deploy.start(body)
        except (InvalidRobotConfig, RobotBusy) as exc:
            raise HTTPException(409, str(exc)) from None
        except DeployRejected as exc:
            raise HTTPException(exc.status, str(exc)) from None

    # -- calibration -------------------------------------------------------------------------------------------------

    def _calib(fn):  # noqa: ANN001, ANN202
        try:
            return fn()
        except (InvalidRobotConfig, RobotBusy) as exc:
            raise HTTPException(409, str(exc)) from None
        except CalibRejected as exc:
            raise HTTPException(exc.status, str(exc)) from None

    @app.get("/api/robot/calib/status", response_model=CalibSetStatus)
    def calib_status() -> CalibSetStatus:
        """The captured image set of the configured camera: count, the board/size it was started with, whether a run holds it."""
        return calib.status()

    @app.post("/api/robot/calib/capture", response_model=CalibCaptureResult)
    def calib_capture(body: CalibCaptureRequest | None = None) -> CalibCaptureResult:
        """Fetch one frame from the calibration server (HTTP, no SSH), detect the board and store it in the set. 409: no host,
        board not detected (unless `force`), a run is active, or the set belongs to another board/resolution (clear it).
        502: the robot did not deliver a frame."""
        return _calib(lambda: calib.capture(bool(body and body.force)))

    @app.post("/api/robot/calib/clear", response_model=CalibClearResult)
    def calib_clear() -> CalibClearResult:
        """Delete the captured set of the configured camera (409 while a run uses it)."""
        return _calib(calib.clear)

    @app.post("/api/robot/calib/push", response_model=CalibPushResult)
    def calib_push() -> CalibPushResult:
        """Send `robot.calib` and the board to the running calibration server (`POST /config`). Also automatic on a settings change while the calib link is connected."""
        return _calib(calib.push)

    @app.post("/api/robot/calib/run", response_model=JobInfo)
    def calib_run(body: CalibRunRequest | None = None) -> JobInfo:
        """Calibrate the captured set with `robot.calib.model` and `robot.calib_board` as ONE job (kind `calib`, poll `/api/jobs/{id}`)
        and record a `calib` run with the `calibration.json` artifact. 409: fewer than 3 images, set/board mismatch, a run is already active.
        With `folder` (offline, needs no robot): calibrate the images of an allowed folder instead; 422 for a folder outside the allowed
        directories. Never applies the result."""
        if body is not None and body.folder is not None:
            return _calib(lambda: calib.start_folder_run(body))
        return _calib(calib.start_run)

    @app.get("/api/robot/calib/folders", response_model=list[CalibFolder])
    def calib_folders() -> list[CalibFolder]:
        """Image folders selectable for an offline calibration run (`assets/checkerboards/*` and the calibration state directory)."""
        return calib.folders()

    @app.post("/api/robot/calib/apply", response_model=CalibApplyResult)
    def calib_apply(body: CalibApplyRequest) -> CalibApplyResult:
        """Apply the fisheye result of ONE succeeded calibration run (by run id) to `arena.lens` and re-render. 404: no such run;
        409: not a calib run or not succeeded; 422: invalid, out-of-range or non-fisheye result. Never writes a lens JSON file."""
        return _calib(lambda: calib.apply(body.run_id))

    # -- power -------------------------------------------------------------------------------------------------------

    @app.post("/api/robot/power", response_model=PowerResponse)
    def robot_power(body: PowerRequest) -> PowerResponse:
        """Two steps. Without `confirm`: returns `confirm_required` and a single-use token (about 30 s) bound to this action and the
        configured host; nothing is sent to the robot. With `confirm`: executes. 403: token missing/wrong/used/expired/for another
        action or host; 409: no host or another SSH action is running; 502: the robot did not accept the action."""
        try:
            return power.request(body.action, body.confirm)
        except PowerDenied:
            raise HTTPException(403, "confirmation token is invalid, expired, already used or for another action/host; request a new one") from None
        except (InvalidRobotConfig, RobotBusy) as exc:
            raise HTTPException(409, str(exc)) from None
        except PowerFailed as exc:
            raise HTTPException(502, str(exc)) from None
