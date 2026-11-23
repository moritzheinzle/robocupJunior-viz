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
from .robot_deploy import DeployRejected, DeployService
from .robot_service import RobotBusy, RobotService
from .runs import RunStore
from .schemas.robot import DeployRequest, LinkRequest, ModeRequest, RobotStatus, StreamerResult
from .vision_tabs import VisionTabs


def register_robot(app: FastAPI, robot: RobotService, engine: Engine, runs: RunStore, tabs: VisionTabs) -> None:
    deploy = DeployService(robot, engine, runs, tabs, app.state.tester)
    app.state.deploy = deploy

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
