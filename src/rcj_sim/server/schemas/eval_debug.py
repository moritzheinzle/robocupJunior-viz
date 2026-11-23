"""DTOs of the eval detector debug view (``GET /api/runs/{id}/debug...``, issue #150)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Cam = Literal["left", "right"]
LostStage = Literal["not_visible", "no_contour", "shape_gate", "classifier", "ring_decode", "signal_gate", "reported", "n/a"]
StageStatus = Literal["pass", "fail", "n/a", "skipped"]
Box = tuple[int, int, int, int]


class DebugComboInfo(BaseModel):
    slug: str
    name: str
    frames: int
    stateful: bool = Field(False, description="graph keeps state across frames (temporal voting): single frames may differ from the eval")
    has_debug: bool = Field(description="this combo recorded debug data")
    has_diagnosis: bool = False


class DebugInfo(BaseModel):
    run_id: str
    available: bool = Field(description="false: the run predates debug recording (or its data is unreadable); `reason` says why")
    reason: str = ""
    width: int = 0
    height: int = 0
    combos: list[DebugComboInfo] = []


class DetectionDto(BaseModel):
    label: str
    conf: float


class FrameRow(BaseModel):
    index: int
    t: float = Field(description="sim time, s")
    tile: tuple[int, int, int]
    cam: Cam | None = Field(None, description="camera of the eval's detection in this frame")
    detection: DetectionDto | None = Field(None, description="what the eval itself detected in this frame (recorded)")
    visible_left: list[int] = Field([], description="GT victim indices visible on the left camera")
    visible_right: list[int] = []


class VictimRow(BaseModel):
    index: int
    label: str = Field(description="`(col,row) side type sub`")
    type: str
    status: str = Field(description="eval result: MATCH | WRONG_TYPE | MISSED")
    visible_frames: int = 0
    best_frame: int | None = Field(None, description="frame to jump to (diagnosis best frame, else the largest GT box)")
    best_cam: Cam | None = None
    stage: LostStage | None = Field(None, description="lost stage; null until the diagnosis ran")
    furthest: str | None = None
    detail: str = ""
    stages: dict[str, StageStatus] = {}


class FalsePositiveRow(BaseModel):
    detected: str
    frame: int | None = None
    t: float = 0.0


class FrameList(BaseModel):
    run_id: str
    combo: str
    name: str
    width: int
    height: int
    stateful: bool
    frames: list[FrameRow]
    victims: list[VictimRow]
    false_positives: list[FalsePositiveRow]
    diagnosis: Literal["none", "stale", "ready"]
    graph_nodes: list[str] = Field([], description="ops of the stored graph, for the capability hint")


class NodeRow(BaseModel):
    id: int
    op: str
    title: str
    info: str
    ms: float
    bypass: bool
    has_preview: bool


class RoiRow(BaseModel):
    index: int
    bbox: Box = Field(description="pipeline-image pixels (after any undistort)")
    src_bbox: Box = Field(description="raw-frame pixels")
    area: float
    circ: float
    aspect: float
    sol: float


class CandidateRow(BaseModel):
    src_bbox: Box
    area: float
    rejected: str | None = Field(None, description="ellipse filter rejection reason; null when kept")


class GtBox(BaseModel):
    victim: int
    label: str
    box: Box | None = Field(None, description="raw-frame GT box, null when not visible on this camera")


class VictimFrameStatus(BaseModel):
    victim: int
    stages: dict[str, StageStatus]
    detected: bool
    failed: str | None = None
    detail: str = ""


class FrameDetail(BaseModel):
    run_id: str
    combo: str
    frame: int
    cam: Cam
    t: float
    pose: dict[str, float]
    tile: tuple[int, int, int]
    width: int
    height: int
    recorded: DetectionDto | None = None
    recorded_cam: Cam | None = None
    detection: DetectionDto | None = Field(None, description="re-evaluated detection on this camera")
    matches_recorded: bool | None = Field(None, description="null when the recorded detection is from the other camera")
    stateful: bool
    nodes: list[NodeRow]
    rois: list[RoiRow]
    candidates: list[CandidateRow]
    gt: list[GtBox]
    victims: list[VictimFrameStatus]
    render_ms: float
    eval_ms: float


class DiagnosisVictim(BaseModel):
    index: int
    label: str
    reported: str
    visible_frames: int
    detected_frames: int
    best_frame: int | None
    best_cam: Cam | None
    stage: LostStage
    furthest: str
    detail: str
    stages: dict[str, StageStatus]


class Diagnosis(BaseModel):
    run_id: str
    combo: str
    frames_total: int
    frames_analyzed: int
    victims: list[DiagnosisVictim]
