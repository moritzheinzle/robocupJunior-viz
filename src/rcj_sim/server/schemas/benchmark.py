"""DTOs for the Benchmark API (pipelines x mazes x lighting presets)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from .eval import DEFAULT_MAX_SIM_S, MAX_REF_LEN

MAX_PIPELINES = 16
MAX_MAZES = 8
MAX_LIGHTING = 8
MAX_CELLS = 96  # pipelines x mazes x lighting evaluations per benchmark


class LightingPresetInfo(BaseModel):
    id: str
    name: str
    description: str


class BenchmarkOptions(BaseModel):
    lighting: list[LightingPresetInfo]
    max_cells: int
    max_pipelines: int
    max_mazes: int
    max_lighting: int


class MatrixBenchmarkRequest(BaseModel):
    pipelines: list[str] = Field(
        min_length=1, max_length=MAX_PIPELINES, description="combo ids / refs as in POST /api/eval (each with its configured model)"
    )
    mazes: list[str] = Field(min_length=1, max_length=MAX_MAZES, description="maze paths from GET /api/mazes; loaded privately")
    lighting: list[str] = Field(min_length=1, max_length=MAX_LIGHTING, description="preset ids from GET /api/benchmark/options")
    max_sim_s: float = Field(DEFAULT_MAX_SIM_S, ge=2.0, le=600.0, description="simulated seconds per cell")
    speed: float = Field(0.28, ge=0.1, le=0.6)
    cam_hz: float = Field(12.0, ge=1.0, le=120.0)

    @field_validator("pipelines", "mazes", "lighting")
    @classmethod
    def _len(cls, v: list[str]) -> list[str]:
        if any(not i or len(i) > MAX_REF_LEN for i in v):
            raise ValueError("invalid entry")
        return v


class BenchmarkVictim(BaseModel):
    index: int
    gt: str
    type: str
    found: bool = Field(description="correctly reported (type matched)")
    detected: str
    time_s: float | None = Field(None, description="sim time of the first correct report; null when never found")
    sub_ok: bool | None = Field(None, description="sub-state correct; null when not a cognitive victim or not found")


class BenchmarkCell(BaseModel):
    pipeline: str
    maze: str
    lighting: str
    tp: int
    fp: int
    fn: int
    expected: int
    precision: float
    recall: float
    f1: float
    sub_correct: int
    sub_matched: int = Field(description="cognitive victims that were matched (denominator of sub-state accuracy)")
    sub_accuracy: float | None = Field(None, description="null (n/a) when no cognitive victim was matched")
    found: int
    found_rate: float | None = Field(None, description="found / expected; null when the maze has no victims")
    mean_time_found_s: float | None = Field(None, description="mean over found victims only; null when none found")
    never_found: int
    vision_ms: float
    sim_time_s: float
    map_pct: float
    victims: list[BenchmarkVictim]


class BenchmarkStat(BaseModel):
    mean: float | None
    std: float | None
    n: int


class BenchmarkAggregate(BaseModel):
    pipeline: str
    cells: int
    f1: BenchmarkStat
    vision_ms: BenchmarkStat
    tp: int
    fp: int
    fn: int
    sub_accuracy: float | None = Field(None, description="pooled over matched cognitive victims; null (n/a) when none matched")
    sub_matched: int
    found_rate: float | None
    found: int
    expected: int
    never_found: int
    mean_time_found_s: float | None = Field(None, description="mean over found victims only; never-found are counted separately")


class BenchmarkResult(BaseModel):
    run_id: str = ""
    pipelines: list[str]
    mazes: list[str]
    lighting: list[str]
    max_sim_s: float
    leaderboard: list[BenchmarkAggregate]
    cells: list[BenchmarkCell]
