"""Robot section DTOs: link status (REST + ``robot.telemetry`` topic), stream meta, streamer actions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .arena import LensSettings

LinkEndpointName = Literal["vision", "calib"]
LinkState = Literal["connecting", "connected", "disconnected"]
StreamerMode = Literal["json", "image", "both"]


class VisionTelemetry(BaseModel):
    """``/result.json`` of the C++ streamer."""

    seq: int | None = None
    has_victim: bool = False
    cnn: str = ""
    cog: str = ""
    proc_ms: float = 0.0
    fps: float = 0.0


class CalibTelemetry(BaseModel):
    """``/status`` of the Pi calibration server."""

    cpu_temp_c: float | None = None
    cpu_percent: float = 0.0
    cpu_load_1m: float = 0.0
    mem_used_mb: int = 0
    mem_total_mb: int = 0
    stream_fps: float = 0.0
    error: str = ""


class LinkBase(BaseModel):
    """Honest connection state of one endpoint. ``telemetry`` is only set while ``state == "connected"`` and fresh."""

    state: LinkState = "disconnected"
    polling: bool = False  # a poller thread is running (it retries with backoff while the robot is unreachable)
    host: str = ""
    port: int = 0
    last_error: str = ""
    last_seen_ms: float | None = None  # epoch ms of the last successful response
    age_s: float | None = None  # seconds since last_seen_ms when the status was built
    stale: bool = False  # was connected but nothing arrived for too long (reported as disconnected)
    failures: int = 0
    retry_in_s: float | None = None
    frames: int = 0
    last_frame_ms: float | None = None
    frame_error: str = ""


class VisionLink(LinkBase):
    telemetry: VisionTelemetry | None = None


class CalibLink(LinkBase):
    telemetry: CalibTelemetry | None = None


class StreamerStatus(BaseModel):
    busy: bool = False  # an SSH action is running
    running: bool | None = None  # last known state of the remote process (None = unknown)
    message: str = ""
    log: str = ""
    updated_ms: float | None = None


class RobotStatus(BaseModel):
    """``GET /api/robot/status`` and the ``robot.telemetry`` topic."""

    configured: bool = False  # robot.connection.host is set
    host: str = ""
    server_time_ms: float = 0.0
    vision: VisionLink = Field(default_factory=VisionLink)
    calib: CalibLink = Field(default_factory=CalibLink)
    streamer: StreamerStatus = Field(default_factory=StreamerStatus)


class LinkRequest(BaseModel):
    endpoint: LinkEndpointName


class ModeRequest(BaseModel):
    mode: StreamerMode


class StreamerResult(BaseModel):
    ok: bool
    running: bool | None = None
    message: str = ""
    output: str = ""
    log: str = ""


class RobotFrameMeta(BaseModel):
    """Per-frame meta of ``robot.vision`` / ``robot.calib`` (the JPEG itself is the robot's, unmodified)."""

    endpoint: LinkEndpointName
    captured_ms: float
    seq: int | None = None  # vision: result.json seq
    board: list[int] | None = None  # calib: [cols, rows] searched
    found: bool | None = None  # calib: checkerboard detected
    corners: list[list[float]] = Field(default_factory=list)  # calib: pixel coordinates of the inner corners


DeployTarget = Literal["model", "vision", "calib_server"]


class DeployRequest(BaseModel):
    """``POST /api/robot/deploy``. The robot is always the host from ``robot.connection``; nothing here names a host or a path."""

    targets: list[DeployTarget] = Field(min_length=1, description="Run in the fixed order model, vision, calib_server.")
    model: str | None = Field(
        default=None,
        description="Model id as in the tester: a .onnx under models/ (or the runs dir), or `run:<train run id>`. Needed for target `model`.",
    )
    tab: str | None = Field(default=None, description="Vision tab id whose graph is exported and compiled. Needed for target `vision`.")


# -- calibration -----------------------------------------------------------------------------------------------------


class CalibBoardInfo(BaseModel):
    cols: int
    rows: int
    square_mm: float


class CalibSetStatus(BaseModel):
    """``GET /api/robot/calib/status``: the captured image set of the configured camera."""

    camera: int
    count: int
    min_views: int
    board: CalibBoardInfo | None = Field(default=None, description="The board the captured set was started with.")
    image_size: list[int] | None = Field(default=None, description="[width, height] of the captured images.")
    configured_board: CalibBoardInfo
    board_matches: bool = Field(description="False when the set belongs to another board than `robot.calib_board`: clear it first.")
    model: Literal["fisheye", "pinhole"]
    run_active: bool = Field(description="A calibration run is using the set: capture and clear answer 409.")


class CalibCaptureRequest(BaseModel):
    force: bool = Field(default=False, description="Store the frame even when the checkerboard was not detected.")


class CalibCaptureResult(BaseModel):
    file: str
    count: int
    found: bool = Field(description="The checkerboard was detected in the stored frame.")
    image_size: list[int]


class CalibClearResult(BaseModel):
    removed: int
    count: int = 0


class CalibFolder(BaseModel):
    path: str = Field(description="Folder to pass as `CalibRunRequest.folder` (relative to the repo root when inside it).")
    count: int = Field(description="Images in the folder.")


class CalibRunRequest(BaseModel):
    """Offline calibration from an image folder. Without a body the captured set is calibrated (the live flow)."""

    folder: str | None = Field(default=None, description="An allowed image folder (see `GET /api/robot/calib/folders`). Unset = the captured set.")
    cols: int | None = Field(default=None, ge=2, le=40, description="Board inner corners; default `robot.calib_board`.")
    rows: int | None = Field(default=None, ge=2, le=40)
    square_mm: float | None = Field(default=None, gt=0, le=1000)
    model: Literal["fisheye", "pinhole"] | None = None


class CalibPushResult(BaseModel):
    ok: bool
    message: str = ""


class CalibApplyRequest(BaseModel):
    run_id: str = Field(description="Id of a succeeded `calib` run (`JobInfo.run_id` of the run job).")


class CalibApplyResult(BaseModel):
    run_id: str
    rms_px: float
    fov_deg: float
    lens: LensSettings = Field(description="The new `arena.lens`.")
    rerendered: bool = Field(description="The arena cameras were invalidated and re-render with the new lens.")
    lens_file_written: bool = Field(default=False, description="Always false: apply never overwrites a lens JSON file.")


# -- power -----------------------------------------------------------------------------------------------------------

PowerAction = Literal["reboot", "shutdown", "restart_stream"]


class PowerRequest(BaseModel):
    action: PowerAction
    confirm: str | None = Field(
        default=None,
        max_length=256,
        description="Omit to request a confirmation token. Send the token from the previous response to execute the same action on the same host.",
    )


class PowerResponse(BaseModel):
    status: Literal["confirm_required", "done"]
    action: PowerAction
    host: str
    token: str | None = Field(default=None, description="Single-use token bound to this action and host (only with `confirm_required`).")
    expires_in_s: float | None = None
    via: Literal["http", "ssh"] | None = None
    message: str = ""
