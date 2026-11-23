"""Arena settings DTOs (ranges, steps and units for the web inspector) plus arena topic/meta/REST models.

The core dataclasses (``LightingSettings``, ``FisheyeParams``, ``PIDSettings``, ``VictimSignalConfig``) stay
pydantic-free; :func:`apply_dto` / :func:`dto_from_obj` map between them and these models by field name, with
an explicit ``attr_map`` where the DTO name differs from the dataclass attribute.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ...core.material_presets import ALU_PRESETS, FLOOR_PRESETS, WALL_PRESETS
from ...render.shaders import MAX_OVERHEAD_LIGHTS


def _ui(step: float | None = None, unit: str | None = None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = dict(extra)
    if step is not None:
        out["step"] = step
    if unit is not None:
        out["unit"] = unit
    return out


class _Dto(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)


# -- generic core <-> DTO mapping ------------------------------------------------------------------------------


def apply_dto(dto: BaseModel, obj: Any, attr_map: dict[str, str] | None = None) -> None:
    """Copy the scalar fields of ``dto`` onto the same-named (or ``attr_map``-renamed) attributes of ``obj``."""
    attr_map = attr_map or {}
    for name in type(dto).model_fields:
        val = getattr(dto, name)
        if isinstance(val, (BaseModel, list)):
            continue
        setattr(obj, attr_map.get(name, name), val)


def dto_from_obj(cls: type[BaseModel], obj: Any, attr_map: dict[str, str] | None = None) -> dict[str, Any]:
    """Inverse of :func:`apply_dto`: a dict of ``cls`` scalar fields read from ``obj``."""
    attr_map = attr_map or {}
    out: dict[str, Any] = {}
    for name, f in cls.model_fields.items():
        attr = attr_map.get(name, name)
        if hasattr(obj, attr) and f.annotation in (float, int, bool, str):
            out[name] = getattr(obj, attr)
    return out


# -- scene material presets (enum ids; labels come from core/material_presets) ---------------------------------


class WallPreset(StrEnum):
    white_plywood = "white_plywood"
    raw_plywood = "raw_plywood"
    melamine = "melamine"
    plaster = "plaster"


class AluPreset(StrEnum):
    brushed = "brushed"
    metal009 = "metal009"
    anodized_silver = "anodized_silver"
    black_anodized = "black_anodized"


class FloorPreset(StrEnum):
    matte_white = "matte_white"
    glossy_white = "glossy_white"
    scuffed_white = "scuffed_white"


WALL_IDS = list(WallPreset)
ALU_IDS = list(AluPreset)
FLOOR_IDS = list(FloorPreset)
assert len(WALL_IDS) == len(WALL_PRESETS) and len(ALU_IDS) == len(ALU_PRESETS) and len(FLOOR_IDS) == len(FLOOR_PRESETS)


def _labels(ids: list[Any], labels: list[str]) -> dict[str, Any]:
    return {"enum_labels": {str(i.value): lbl for i, lbl in zip(ids, labels, strict=True)}}


class SceneSettings(_Dto):
    wall: WallPreset = Field(WallPreset.white_plywood, json_schema_extra=_labels(WALL_IDS, WALL_PRESETS))
    alu: AluPreset = Field(AluPreset.brushed, json_schema_extra=_labels(ALU_IDS, ALU_PRESETS))
    floor: FloorPreset = Field(FloorPreset.matte_white, json_schema_extra=_labels(FLOOR_IDS, FLOOR_PRESETS))

    def indices(self) -> tuple[int, int, int]:
        return WALL_IDS.index(self.wall), ALU_IDS.index(self.alu), FLOOR_IDS.index(self.floor)


# -- drive / PID / victim signaling ----------------------------------------------------------------------------


class DriveSettings(_Dto):
    manual_speed: float = Field(0.18, ge=0.05, le=0.40, json_schema_extra=_ui(0.01, "m/s"))
    target_speed: float = Field(0.18, ge=0.06, le=0.36, json_schema_extra=_ui(0.01, "m/s"))


class PidSettings(_Dto):
    kp: float = Field(4.2, ge=0.5, le=10.0, json_schema_extra=_ui(0.05))
    ki: float = Field(0.15, ge=0.0, le=2.0, json_schema_extra=_ui(0.01))
    kd: float = Field(0.65, ge=0.0, le=3.0, json_schema_extra=_ui(0.01))
    tof_noise_mm: float = Field(3.0, ge=0.0, le=15.0, json_schema_extra=_ui(0.1, "mm"))
    steering_bias: float = Field(0.0, ge=-0.5, le=0.5, json_schema_extra=_ui(0.01))
    motor_wobble: float = Field(0.08, ge=0.0, le=0.6, json_schema_extra=_ui(0.01))
    wall_offset_cm: float = Field(0.0, ge=-5.0, le=5.0, json_schema_extra=_ui(0.1, "cm"))


PID_ATTR_MAP = {"tof_noise_mm": "sensor_noise_mm", "motor_wobble": "wobble_amp"}
SIGNAL_ATTR_MAP = {
    "enable": "enabled",
    "min_frames": "min_same_frames",
    "frame_window": "window_frames",
    "blink_duration": "blink_duration_s",
}


class SignalSettings(_Dto):
    """Victim signaling (stand still + blink once per tile)."""

    enable: bool = True
    min_frames: int = Field(6, ge=1, le=30, json_schema_extra=_ui(1, "frames"))
    frame_window: int = Field(10, ge=1, le=40, json_schema_extra=_ui(1, "frames"))
    blink_duration: float = Field(5.0, ge=1.0, le=10.0, json_schema_extra=_ui(0.5, "s"))


# -- lighting --------------------------------------------------------------------------------------------------


class LightSettings(_Dto):
    enabled: bool = True
    intensity: float = Field(3.2, ge=0.0, le=6.0, json_schema_extra=_ui(0.05))
    kelvin: float = Field(5200.0, ge=2700.0, le=8500.0, json_schema_extra=_ui(50, "K"))
    height: float = Field(1.65, ge=0.4, le=3.5, json_schema_extra=_ui(0.05, "m"))
    offset_x: float = Field(0.0, ge=-1.5, le=1.5, json_schema_extra=_ui(0.05, "m"))
    offset_z: float = Field(0.0, ge=-1.5, le=1.5, json_schema_extra=_ui(0.05, "m"))
    size: float = Field(1.05, ge=0.25, le=2.5, json_schema_extra=_ui(0.05, "m"))


QualityPreset = Literal["fast", "high", "ultra_rt", "custom"]


class LightingSettings(_Dto):
    exposure: float = Field(1.15, ge=0.4, le=2.5, json_schema_extra=_ui(0.05))
    shadow_softness: float = Field(1.6, ge=0.5, le=4.0, json_schema_extra=_ui(0.05))
    bounce_intensity: float = Field(0.55, ge=0.0, le=1.5, json_schema_extra=_ui(0.05))
    surface_noise: float = Field(0.0, ge=0.0, le=1.5, json_schema_extra=_ui(0.05))
    led_left_brightness: float = Field(1.35, ge=0.0, le=4.0, json_schema_extra=_ui(0.05))
    led_right_brightness: float = Field(1.35, ge=0.0, le=4.0, json_schema_extra=_ui(0.05))
    led_falloff: float = Field(1.0, ge=0.2, le=3.0, json_schema_extra=_ui(0.05))
    led_cone_deg: float = Field(140.0, ge=60.0, le=170.0, json_schema_extra=_ui(1, "deg"))
    show_fixtures: bool = True
    raytraced_fx: bool = True
    arena_quality: QualityPreset = "ultra_rt"
    fisheye_quality: QualityPreset = "high"
    rt_reflections: bool = True
    rt_soft_shadows_gi: bool = True
    hdr_bloom: bool = True
    bloom_intensity: float = Field(0.28, ge=0.0, le=1.5, json_schema_extra=_ui(0.02))
    material_detail: bool = True
    lights: list[LightSettings] = Field(
        default_factory=lambda: [LightSettings()], min_length=1, max_length=MAX_OVERHEAD_LIGHTS
    )


LIGHTING_ATTR_MAP = {"show_fixtures": "show_light_fixtures"}


# -- lens ------------------------------------------------------------------------------------------------------


class LensSettings(_Dto):
    # Same range as calibration results: the real CM5 lens calibrates to about 93 deg in this convention.
    fov_deg: float = Field(160.0, ge=60.0, le=200.0, json_schema_extra=_ui(0.5, "deg"))
    k1: float = Field(-0.042, ge=-0.25, le=0.25, json_schema_extra=_ui(0.0005))
    k2: float = Field(0.012, ge=-0.10, le=0.10, json_schema_extra=_ui(0.0005))
    k3: float = Field(-0.004, ge=-0.05, le=0.05, json_schema_extra=_ui(0.0005))
    k4: float = Field(0.001, ge=-0.02, le=0.02, json_schema_extra=_ui(0.0005))
    cx_norm: float = Field(0.5, ge=0.0, le=1.0, json_schema_extra=_ui(0.005))
    cy_norm: float = Field(0.5, ge=0.0, le=1.0, json_schema_extra=_ui(0.005))
    aspect_ratio: float = Field(1.0, ge=0.5, le=2.0, json_schema_extra=_ui(0.005))
    fx_norm: float = Field(0.0, ge=0.0, le=8.0, json_schema_extra=_ui(0.005))
    fy_norm: float = Field(0.0, ge=0.0, le=8.0, json_schema_extra=_ui(0.005))
    circular_mask: bool = False


# -- topics / meta / REST bodies -------------------------------------------------------------------------------


class DetectionBox(BaseModel):
    x0: int
    y0: int
    x1: int
    y1: int
    label: str = ""
    conf: float = 0.0


class DetectionMeta(BaseModel):
    """Frame meta block of ``arena.cam.left/right`` (header flag b2): the detection result for that camera."""

    kind: str = "detection"
    cam: str
    seq: int
    w: int = 640
    h: int = 480
    boxes: list[DetectionBox] = []
    label: str = ""
    conf: float = 0.0
    ms: float = 0.0


class MappedVictim(BaseModel):
    col: int
    row: int
    floor: int
    side: str
    label: str
    sub_label: str = ""
    conf: float
    cam: str


class ArenaMap(BaseModel):
    """Topic ``arena.map`` (only on change). Walls are bit masks per tile: N=1, E=2, S=4, W=8.
    Tiles are ``[col, row, floor]``; the maze itself comes from ``GET /api/arena/maze`` (refetch on ``maze_rev``)."""

    maze_rev: int
    cols: int
    rows: int
    floors: int
    tile_size_m: float
    start: list[int]
    visited: list[list[int]]
    walls: list[list[int]]  # [col, row, floor, mask]
    victims: list[MappedVictim]


class OnOff(BaseModel):
    on: bool | None = Field(None, description="null toggles")


class RobotPose(BaseModel):
    x: float
    z: float
    y: float | None = None
    yaw: float | None = Field(None, description="radians; omitted keeps the current heading")


class BlinkRequest(BaseModel):
    label: str = Field("happy", pattern="^(happy|sad|neutral|cognitive)$")


class SimSpeedRequest(BaseModel):
    speed: float = Field(ge=1.0, le=20.0)


class PathRequest(BaseModel):
    path: str = Field(min_length=1, max_length=1024)


class LensResult(BaseModel):
    path: str | None = None
    lens: LensSettings


class LightsResult(BaseModel):
    lights: list[LightSettings]


class ReplayFrameIn(BaseModel):
    sim_time_s: float
    x: float
    y: float
    z: float
    yaw_rad: float
    pitch_rad: float = 0.0
    nav_state: str = ""


class ReplayLoad(BaseModel):
    frames: list[ReplayFrameIn] = Field(min_length=1, max_length=200_000)
    play: bool = False


class ReplaySeek(BaseModel):
    idx: int = Field(ge=0)


class ReplayStatus(BaseModel):
    loaded: bool
    playing: bool
    idx: int
    length: int
    time_s: float


class CommandResult(BaseModel):
    ok: bool = True
