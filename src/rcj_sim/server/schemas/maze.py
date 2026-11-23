"""Maze DTOs: the editable ``MazeDoc``, generator parameters (ranges mirror the legacy desktop UI panel), listing, issues."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..jobs import JobInfo

Side = Literal["N", "E", "S", "W"]
Surface = Literal["standard", "silver", "blue", "black", "red", "ramp"]
EyeShape = Literal["circle", "oval", "arc", "dot"]
Category = Literal["smiley", "cognitive"]


class _Dto(BaseModel):
    model_config = ConfigDict(extra="forbid")


# -- the editable document -------------------------------------------------------------------------------------


class MazeSettingsDoc(_Dto):
    tile_size_mm: float = Field(300.0, ge=260, le=320, description="Rulebook 260..320 mm")
    wall_height_mm: float = Field(150.0, ge=50, le=400)
    wall_thickness_mm: float = Field(20.0, ge=1, le=60)
    ceiling_clearance_mm: float = Field(250.0, ge=0, le=1000)
    ramp_elevation_mm: float = Field(80.0, ge=0, le=1000, description="v1.0 level step (elevation per level)")


class StartDoc(_Dto):
    col: int = Field(0, ge=0)
    row: int = Field(0, ge=0)
    heading_deg: float = 0.0


class LevelDoc(_Dto):
    level: int = Field(ge=0)
    elevation_mm: float = 0.0


class WallsDoc(_Dto):
    N: bool = False
    E: bool = False
    S: bool = False
    W: bool = False


class SpeedBumpDoc(_Dto):
    height_mm: float = Field(15.0, ge=0, le=100)
    orientation: Literal["N-S", "E-W"] = "E-W"


class ObstacleDoc(_Dto):
    shape: Literal["cylinder", "box"] = "cylinder"
    x: float = Field(0.5, ge=0, le=1, description="Position in the tile, 0..1")
    y: float = Field(0.5, ge=0, le=1)
    radius_mm: float = Field(35.0, ge=0)
    width_mm: float = Field(60.0, ge=0)
    depth_mm: float = Field(60.0, ge=0)
    height_mm: float = Field(150.0, ge=0)


class RampDoc(_Dto):
    """Ramp tile geometry: the floor rises towards ``direction`` from ``elevation_mm`` to ``end_elevation_mm``."""

    direction: Side
    end_elevation_mm: float


class TileDoc(_Dto):
    level: int = Field(0, ge=0, description="Floor level (elevation_level)")
    col: int = Field(ge=0)
    row: int = Field(ge=0)
    surface: Surface = "standard"
    walls: WallsDoc = Field(default_factory=WallsDoc)
    hazard_zone: bool = False
    debris: bool = False
    elevation_mm: float | None = Field(None, description="null = the level's elevation")
    speed_bump: SpeedBumpDoc | None = None
    obstacles: list[ObstacleDoc] = Field(default_factory=list)
    ramp: RampDoc | None = None
    layer: int | None = Field(
        None, description="Storage layer when it differs from the level (2027 ramps overlay a ground tile at 100+level)"
    )


class WallPosDoc(_Dto):
    x: float = Field(0.5, ge=0, le=1, description="Along the wall, 0 = left edge, 1 = right edge (seen from inside)")
    y: float | None = Field(0.64, ge=0, le=1, description="Height on the wall, 0 = floor line, 1 = top; null = default")


class SmileyStyleDoc(_Dto):
    stroke_color: str = "#222222"
    stroke_width: float = Field(5.0, ge=0, le=20)
    bg_color: str = "#f5f5f5"
    eye_shape: EyeShape = "oval"


class VictimDoc(_Dto):
    id: str
    level: int = Field(0, ge=0)
    col: int = Field(ge=0)
    row: int = Field(ge=0)
    side: Side
    category: Category
    subtype: str = Field(description="smiley: happy|sad|neutral|fake_*; cognitive: harmed|stable|unharmed|fake_*")
    wall_pos: WallPosDoc = Field(default_factory=WallPosDoc)
    offset_y_mm: float = 0.0
    rotation_deg: float = 0.0
    scale: float = Field(1.0, gt=0)
    diameter_mm: float = Field(40.0, gt=0, le=200)
    protrusion_mm: float = Field(1.2, ge=0, le=10)
    style: SmileyStyleDoc = Field(default_factory=SmileyStyleDoc)
    rings: list[str] = Field(default_factory=list, description="Hex colours outer to inner (cognitive)")


class MazeDoc(_Dto):
    """Canonical editable maze: one flat tile list per level, mm units, N/E/S/W sides."""

    format: Literal["rcj-maze-doc/1"] = "rcj-maze-doc/1"
    name: str = "RCJ Maze"
    settings: MazeSettingsDoc = Field(default_factory=MazeSettingsDoc)
    cols: int = Field(ge=1, le=64)
    rows: int = Field(ge=1, le=64)
    start: StartDoc = Field(default_factory=StartDoc)
    levels: list[LevelDoc] = Field(default_factory=list)
    tiles: list[TileDoc] = Field(default_factory=list)
    victims: list[VictimDoc] = Field(default_factory=list)


# -- issues / requests / results -------------------------------------------------------------------------------


class IssueDto(BaseModel):
    code: str
    severity: Literal["error", "warning"]
    message: str
    level: int = 0
    col: int = 0
    row: int = 0
    side: Side | None = None


class MazeInfo(BaseModel):
    path: str
    name: str
    source: Literal["assets", "user"]
    format: Literal["2027", "v1"] | None = None
    cols: int = 0
    rows: int = 0
    levels: int = 0
    victims: int = 0
    size_bytes: int = 0
    error: str | None = None


class MazeList(BaseModel):
    mazes: list[MazeInfo]
    current: str | None = None


class MazeState(BaseModel):
    maze_rev: int
    path: str | None = None
    doc: MazeDoc


class MazePath(BaseModel):
    path: str


class MazePut(BaseModel):
    doc: MazeDoc
    rebuild: bool = Field(True, description="false only validates")


class MazeValidate(BaseModel):
    doc: MazeDoc


class MazeIssues(BaseModel):
    issues: list[IssueDto]


class MazeApplyResponse(BaseModel):
    job: JobInfo | None = None
    issues: list[IssueDto] = Field(default_factory=list)


class MazeExport(BaseModel):
    path: str
    format: Literal["2027", "v1"] = "2027"
    doc: MazeDoc | None = Field(None, description="null exports the maze that is live in the arena")


class MazeExportResult(BaseModel):
    path: str
    format: Literal["2027", "v1"]
    issues: list[IssueDto] = Field(default_factory=list)


class MazeJobResult(BaseModel):
    """Result of a maze job (``GET /api/maze/jobs/{id}``); ``doc`` is set for generate jobs."""

    job: JobInfo
    maze_rev: int | None = None
    doc: MazeDoc | None = None
    issues: list[IssueDto] = Field(default_factory=list)
    applied: bool = False
    upload_ms: float | None = None


def _gen(default: Any, lo: float | None = None, hi: float | None = None, *, step: float | None = None,
         unit: str | None = None, desc: str | None = None) -> Any:
    extra: dict[str, Any] = {}
    if step is not None:
        extra["step"] = step
    if unit is not None:
        extra["unit"] = unit
    kw: dict[str, Any] = {}
    if lo is not None:
        kw["ge"] = lo
    if hi is not None:
        kw["le"] = hi
    return Field(default, description=desc, json_schema_extra=extra or None, **kw)


class GeneratorParams(_Dto):
    """Mirrors ``core.maze_generator.GeneratorConfig``; ranges are those of the legacy desktop UI generator panel."""

    width: int = _gen(6, 3, 24, unit="tiles")
    height: int = _gen(6, 3, 24, unit="tiles")
    seed: int = _gen(42)
    tile_size_mm: int = _gen(280, 260, 320, unit="mm")
    wall_height_mm: int = _gen(125, 125, 200, unit="mm")
    wall_thickness_mm: int = _gen(20, 12, 30, unit="mm")
    ceiling_clearance_mm: int = _gen(250, 250, 400, unit="mm")
    loop_ratio: float = _gen(0.25, 0.0, 0.65, step=0.01)
    corridor_straightness: float = _gen(0.55, 0.0, 0.95, step=0.01)
    room_openness: float = _gen(0.0, 0.0, 0.8, step=0.01)
    void_cutouts: int = _gen(0, 0, 10)
    include_upper_floor: bool = False
    upper_floor_width: int = _gen(3, 2, 12, unit="tiles")
    upper_floor_height: int = _gen(3, 2, 12, unit="tiles")
    upper_floor_elevation_mm: int = _gen(260, 200, 380, unit="mm")
    upper_floor_offset_x: int = _gen(2, 2, 24)
    upper_floor_offset_y: int = _gen(1, 0, 24)
    ramp_length_tiles: int = _gen(1, 1, 4, unit="tiles")
    ramp_speed_bump: bool = False
    use_stairs: bool = False
    silver_count: int = _gen(1, 0, 50)
    blue_count: int = _gen(1, 0, 50)
    black_count: int = _gen(1, 0, 50)
    hazard_zone_size: int = _gen(2, 0, 50, unit="tiles")
    debris_count: int = _gen(1, 0, 50)
    speed_bump_count: int = _gen(1, 0, 50)
    obstacle_count: int = _gen(1, 0, 50)
    smiley_harmed: int = _gen(2, 0, 200)
    smiley_stable: int = _gen(2, 0, 200)
    smiley_unharmed: int = _gen(2, 0, 200)
    cog_harmed: int = _gen(2, 0, 200)
    cog_stable: int = _gen(2, 0, 200)
    cog_unharmed: int = _gen(2, 0, 200)
    fake_decoys: int = _gen(1, 0, 200)
    multiple_victims_per_wall: bool = True
    smiley_diameter_mm: int = _gen(40, 30, 55, unit="mm")
    cog_diameter_mm: int = _gen(50, 40, 65, unit="mm")
    smiley_stroke_width: float = _gen(5.0, 2.0, 6.5, step=0.1)
    victim_protrusion_mm: float = _gen(1.0, 0.5, 3.0, step=0.1, unit="mm")
    rotation_max_deg: float = _gen(15.0, 0.0, 180.0, step=1, unit="deg")
    wall_pos_x_min: float = _gen(0.25, 0.0, 1.0, step=0.01)
    wall_pos_x_max: float = _gen(0.75, 0.0, 1.0, step=0.01)
    wall_pos_y_min: float = _gen(0.72, 0.0, 1.0, step=0.01)
    wall_pos_y_max: float = _gen(0.84, 0.0, 1.0, step=0.01)
    allow_color_variance: bool = True


class MazeGenerate(BaseModel):
    config: GeneratorParams = Field(default_factory=GeneratorParams)
    load: bool = Field(False, description="true also loads the generated maze into the arena")
