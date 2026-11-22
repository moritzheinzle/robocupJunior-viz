"""DTOs for the maze evaluation API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EvalComboInfo(BaseModel):
    id: str = Field(description="stable slug, pass it in EvalRequest.combos")
    name: str
    kind: Literal["file", "preset"]
    preset_idx: int
    num_rays: int
    file_path: str = ""
    default_enabled: bool = False


class EvalCombosResponse(BaseModel):
    combos: list[EvalComboInfo]


class EvalRequest(BaseModel):
    combos: list[str] = Field(min_length=1, max_length=64, description="combo ids from GET /api/eval/combos")
    max_sim_s: float = Field(45.0, ge=2.0, le=600.0, description="simulated seconds per combo")
    speed: float = Field(0.28, ge=0.1, le=0.6, description="robot target speed, m/s")
    cam_hz: float = Field(12.0, ge=1.0, le=60.0, description="camera/vision rate during the run")


class ReplayFromRun(BaseModel):
    run_id: str
    combo: str = Field(description="combo name or slug (see the eval run's metrics rows)")
    play: bool = True
