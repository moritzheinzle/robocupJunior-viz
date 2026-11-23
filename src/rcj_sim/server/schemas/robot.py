"""Robot section DTOs: link status (REST + ``robot.telemetry`` topic), stream meta, streamer actions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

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
