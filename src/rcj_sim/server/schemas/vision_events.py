"""Pydantic schemas for Vision Event capture, Run Replay Inspector, and Hard-Example export."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

VisionEventKind = Literal["tp", "fp", "miss", "low_conf", "keyframe"]
MissReason = Literal["roi_miss", "cnn_reject"]


class VisionBoxDto(BaseModel):
    model_config = ConfigDict(extra="ignore")
    x0: float
    y0: float
    x1: float
    y1: float
    label: str = ""
    conf: float = 0.0


class VisionPoseDto(BaseModel):
    x: float
    z: float
    yaw_deg: float
    floor: int = 0


class VisionEventInfo(BaseModel):
    id: str
    seq: int
    t_s: float
    sim_time_s: float
    cam: Literal["left", "right"]
    kind: VisionEventKind
    label: str = ""
    conf: float = 0.0
    gt_label: str | None = None
    miss_reason: MissReason | None = None
    boxes: list[VisionBoxDto] = Field(default_factory=list)
    gt_box: VisionBoxDto | None = None
    pose: VisionPoseDto
    suggested_label: str = ""
    image_url: str


class VisionEventsResponse(BaseModel):
    recording: bool = False
    run_id: str | None = None
    events: list[VisionEventInfo] = Field(default_factory=list)


class VisionRecordRequest(BaseModel):
    on: bool
    name: str | None = None


class VisionRecordStatus(BaseModel):
    recording: bool
    run_id: str | None = None


class VisionExportItem(BaseModel):
    id: str
    label: str
    run_id: str | None = None


class VisionExportRequest(BaseModel):
    dataset_name: str = Field(..., min_length=1, max_length=80)
    target_size: int = Field(32, ge=16, le=256)
    items: list[VisionExportItem] = Field(..., min_length=1)


class VisionExportResult(BaseModel):
    dataset_dir: str
    exported: int
    classes: list[str]
