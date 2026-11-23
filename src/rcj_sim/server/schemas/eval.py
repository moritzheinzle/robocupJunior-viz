"""DTOs for the maze evaluation API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .arena import _Dto, _ui

MAX_REF_LEN = 512
DEFAULT_MAX_SIM_S = 120.0  # shared by EvalRequest and EvalSettings
COMBO_REF_PREFIXES = ("file:", "tab:")


class EvalComboInfo(BaseModel):
    id: str = Field(description="stable slug, pass it in EvalRequest.combos")
    name: str
    kind: Literal["file", "preset", "tab"]
    preset_idx: int
    num_rays: int
    file_path: str = ""
    default_enabled: bool = False
    removable: bool = Field(False, description="added by the user (file or tab), can be removed from the list")


class EvalCombosResponse(BaseModel):
    combos: list[EvalComboInfo]


class EvalRequest(BaseModel):
    combos: list[str] = Field(
        min_length=1,
        max_length=64,
        description="combo ids from GET /api/eval/combos; also `file:<path>` (allowed roots) and `tab:<id>` (snapshot at submit)",
    )
    max_sim_s: float = Field(DEFAULT_MAX_SIM_S, ge=2.0, le=600.0, description="simulated seconds per combo")
    speed: float = Field(0.28, ge=0.1, le=0.6, description="robot target speed, m/s")
    cam_hz: float = Field(12.0, ge=1.0, le=120.0, description="camera/vision rate during the run")

    @field_validator("combos")
    @classmethod
    def _combo_len(cls, v: list[str]) -> list[str]:
        if any(len(i) > MAX_REF_LEN for i in v):
            raise ValueError("combo id too long")
        return v


class ReplayFromRun(BaseModel):
    run_id: str
    combo: str = Field(description="combo name or slug (see the eval run's metrics rows)")
    play: bool = True


class ComboCheck(BaseModel):
    ref: str = Field(max_length=MAX_REF_LEN, description="`file:<path>` or `tab:<id>`")


class EvalSettings(_Dto):
    """``eval``: the Arena evaluation form. ``selected`` null means the server defaults; ``extra_combos`` are the
    user-added `file:` / `tab:` refs shown beside the discovered combos."""

    selected: list[str] | None = Field(None, max_length=96)
    max_sim_s: float = Field(DEFAULT_MAX_SIM_S, ge=2.0, le=600.0, json_schema_extra=_ui(1, "s"))
    speed: float = Field(0.28, ge=0.1, le=0.6, json_schema_extra=_ui(0.02, "m/s"))
    cam_hz: float = Field(12.0, ge=1.0, le=120.0, json_schema_extra=_ui(1, "Hz"))
    extra_combos: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("selected")
    @classmethod
    def _selected(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and any(not i or len(i) > MAX_REF_LEN for i in v):
            raise ValueError("invalid combo id")
        return v

    @field_validator("extra_combos")
    @classmethod
    def _extra(cls, v: list[str]) -> list[str]:
        for r in v:
            if not r.startswith(COMBO_REF_PREFIXES) or len(r) > MAX_REF_LEN or "\x00" in r or len(r.split(":", 1)[1].strip()) == 0:
                raise ValueError(f"invalid combo ref {r[:40]!r}: expected file:<path> or tab:<id>")
        return list(dict.fromkeys(v))


class EvalMapVictim(BaseModel):
    col: int
    row: int
    floor: int = 0
    label: str = ""


class EvalMapRobot(BaseModel):
    x: float = Field(description="world metres")
    z: float
    floor: int = 0
    yaw_rad: float = 0.0


class EvalMap(BaseModel):
    """SLAM map of one eval combo, live (from `GET /api/eval/live`) or final (artifact `combos/<slug>/map.json`).

    Wall keys are `"col,row,floor"`, values the sides `north|south|east|west`. `gt_walls` are the maze's real walls,
    `tof_walls` the walls the robot's ToF sensors discovered."""

    run_id: str = ""
    job_id: str = ""
    combo: str = ""
    slug: str = ""
    final: bool = False
    cols: int
    rows: int
    floors: int = 1
    tile_size_m: float
    sim_time_s: float = 0.0
    coverage_pct: float = 0.0
    visited: list[list[int]] = Field(default_factory=list, description="[col,row,floor] of mapped tiles")
    gt_walls: dict[str, list[str]] = Field(default_factory=dict)
    tof_walls: dict[str, list[str]] = Field(default_factory=dict)
    victims_gt: list[EvalMapVictim] = Field(default_factory=list)
    victims_mapped: list[EvalMapVictim] = Field(default_factory=list)
    path: list[list[float]] = Field(default_factory=list, description="robot path [x_m, z_m, floor], thinned")
    robot: EvalMapRobot | None = None
