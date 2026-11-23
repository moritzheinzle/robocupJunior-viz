"""Data section DTOs: the ``data.studio`` settings (ranges/steps/units for the web inspector), the capture frame
meta and the REST bodies of the Victim Studio API.

The core configs (``dataset/variance.py``) stay pydantic-free; :func:`studio_config` maps these DTOs onto them.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from ...dataset.pose_sampler import SYNTH_CLASS_PRESETS
from ...dataset.variance import (
    CATEGORY_KEYS,
    SMILEY_COLOR_MODES,
    LightingVarianceConfig,
    NoiseVarianceConfig,
    RobotPoseRangeConfig,
    SmileyVarianceConfig,
)
from ...dataset.victim_studio import VictimStudioConfig
from .arena import _Dto, _ui, apply_dto


class VictimCategory(StrEnum):
    all = "all"
    smiley = "smiley"
    cognitive = "cognitive"
    fake = "fake"


assert [c.value for c in VictimCategory] == list(CATEGORY_KEYS)
_CATEGORY_LABELS = {"all": "All Victims", "smiley": "Valid Smileys", "cognitive": "Valid Cognitive", "fake": "Fake / Decoys"}
_CLASS_LABELS = {str(i): name for i, (name, _) in enumerate(SYNTH_CLASS_PRESETS)}
_COLOR_LABELS = {str(i): name for i, name in enumerate(SMILEY_COLOR_MODES)}


class PoseRangeSettings(_Dto):
    dist_min_cm: float = Field(2.0, ge=1.5, le=14.0, json_schema_extra=_ui(0.1, "cm"))
    dist_max_cm: float = Field(14.0, ge=2.5, le=22.0, json_schema_extra=_ui(0.1, "cm"))
    yaw_max_deg: float = Field(24.0, ge=0.0, le=45.0, json_schema_extra=_ui(1, "deg"))


class LightingVarianceSettings(_Dto):
    enabled: bool = True
    diffuser_jitter: bool = True
    overhead_scale_min: float = Field(0.65, ge=0.1, le=1.5, json_schema_extra=_ui(0.05, "x"))
    overhead_scale_max: float = Field(1.95, ge=0.5, le=3.0, json_schema_extra=_ui(0.05, "x"))
    led_min: float = Field(1.10, ge=0.0, le=2.0, json_schema_extra=_ui(0.05))
    led_max: float = Field(3.40, ge=0.5, le=4.5, json_schema_extra=_ui(0.05))
    kelvin_min: float = Field(3600.0, ge=2700.0, le=6000.0, json_schema_extra=_ui(50, "K"))
    kelvin_max: float = Field(7000.0, ge=4000.0, le=8500.0, json_schema_extra=_ui(50, "K"))
    exposure_min: float = Field(1.15, ge=0.5, le=1.5, json_schema_extra=_ui(0.05))
    exposure_max: float = Field(1.85, ge=0.8, le=2.5, json_schema_extra=_ui(0.05))


class NoiseVarianceSettings(_Dto):
    enabled: bool = True
    surface_noise_min: float = Field(0.0, ge=0.0, le=1.0, json_schema_extra=_ui(0.01))
    surface_noise_max: float = Field(0.45, ge=0.0, le=1.5, json_schema_extra=_ui(0.01))
    cam_grain_min: float = Field(0.0, ge=0.0, le=15.0, json_schema_extra=_ui(0.1))
    cam_grain_max: float = Field(8.0, ge=0.0, le=25.0, json_schema_extra=_ui(0.1))
    jpeg_quality_min: int = Field(85, ge=40, le=100, json_schema_extra=_ui(1, "q"))
    motion_blur_max: int = Field(3, ge=0, le=9, json_schema_extra=_ui(1, "px"))
    vignette_max: float = Field(0.25, ge=0.0, le=0.65, json_schema_extra=_ui(0.01))
    chromatic_max: float = Field(1.0, ge=0.0, le=2.5, json_schema_extra=_ui(0.1, "px"))


class SmileyStyleSettings(_Dto):
    """The one shared smiley-style variance config (victim studio and Fast 2D generation)."""

    enabled: bool = True
    stroke_min: float = Field(1.6, ge=1.0, le=6.0, json_schema_extra=_ui(0.1))
    stroke_max: float = Field(7.2, ge=1.5, le=9.5, json_schema_extra=_ui(0.1))
    color_mode: int = Field(0, ge=0, le=len(SMILEY_COLOR_MODES) - 1, json_schema_extra=_ui(1, enum_labels=_COLOR_LABELS))
    rot_max_deg: float = Field(45.0, ge=0.0, le=180.0, json_schema_extra=_ui(1, "deg"))
    vary_eye_shape: bool = True


class StudioSettings(_Dto):
    category: VictimCategory = Field(VictimCategory.all, json_schema_extra={"enum_labels": _CATEGORY_LABELS})
    target: str | None = None  # maze victim id; None = random in the category
    vary_image: bool = True  # randomize the victim decal after every capture
    studio_3tile: bool = False  # isolated 3-tile PBR studio instead of the maze
    include_wall_fakes: bool = False
    classes_preset: int = Field(
        2, ge=0, le=len(SYNTH_CLASS_PRESETS) - 1, json_schema_extra=_ui(1, enum_labels=_CLASS_LABELS)
    )  # studio + vary_image: which classes the synthetic victim is drawn from
    pose: PoseRangeSettings = Field(default_factory=PoseRangeSettings)
    lighting: LightingVarianceSettings = Field(default_factory=LightingVarianceSettings)
    noise: NoiseVarianceSettings = Field(default_factory=NoiseVarianceSettings)
    smiley: SmileyStyleSettings = Field(default_factory=SmileyStyleSettings)


class GenMode(StrEnum):
    fast2d = "fast2d"
    pbr3d = "pbr3d"


class GenFormat(StrEnum):
    """One field for the output format (replaces the legacy desktop UI ``dataset_fast2d_bw`` / ``dataset_gt_bw`` pair)."""

    gray = "gray"
    otsu = "otsu"


class RoiMode(StrEnum):
    vision_iou = "vision_iou"  # Vision ROI + IoU check
    ground_truth = "ground_truth"  # ground-truth 3D ROI (jittered)
    vision = "vision"  # Vision ROI, no IoU


class Difficulty(StrEnum):
    off = "off"
    easy = "easy"
    medium = "medium"
    hard = "hard"


ROI_MODE_INDEX = {RoiMode.vision_iou: 0, RoiMode.ground_truth: 1, RoiMode.vision: 2}
_MODE_LABELS = {"fast2d": "Fast Synthetic 2D (no 3D/ROI)", "pbr3d": "3D PBR + Fisheye/ROI"}
_FORMAT_LABELS = {"gray": "Grayscale", "otsu": "Otsu BW"}
_ROI_LABELS = {"vision_iou": "Vision ROI + IoU check", "ground_truth": "Ground-truth 3D ROI", "vision": "Vision ROI (no IoU)"}
_DIFF_LABELS = {"off": "Off (manual)", "easy": "Easy", "medium": "Medium", "hard": "Hard"}


class GenerateSettings(_Dto):
    """``data.generate``: everything the dataset generator needs (the smiley style comes from ``data.studio.smiley``,
    pose/lighting/noise variance of the 3D mode from ``data.studio``: one config, both modes)."""

    mode: GenMode = Field(GenMode.fast2d, json_schema_extra={"enum_labels": _MODE_LABELS})
    out_dir: str = Field("datasets/smiley_32x32", min_length=1, max_length=256)  # relative to the project root
    append: bool = False
    classes_preset: int = Field(
        1, ge=0, le=len(SYNTH_CLASS_PRESETS) - 1, json_schema_extra=_ui(1, enum_labels=_CLASS_LABELS)
    )
    group_unknown: bool = True  # group fakes / FP crops into the "unknown" class
    size: Literal[32, 64] = Field(32, json_schema_extra={"unit": "px"})
    format: GenFormat = Field(GenFormat.gray, json_schema_extra={"enum_labels": _FORMAT_LABELS})
    samples: int = Field(200, ge=1, le=100000, json_schema_extra=_ui(10))
    seed: int = Field(123, ge=0, le=2**31 - 1)
    max_fps: int = Field(0, ge=0, le=240, json_schema_extra=_ui(5, "fps"))
    # fast2d: style and camera/sensor realism
    white_outside: bool = True
    fake_white_ratio: float = Field(0.40, ge=0.0, le=1.0, json_schema_extra=_ui(0.01))
    rim_pad_min: float = Field(1.04, ge=1.0, le=1.25, json_schema_extra=_ui(0.01, "x"))
    rim_pad_max: float = Field(1.16, ge=1.0, le=1.35, json_schema_extra=_ui(0.01, "x"))
    persp_deg: float = Field(20.0, ge=0.0, le=45.0, json_schema_extra=_ui(1, "deg"))
    blur_prob: float = Field(0.30, ge=0.0, le=1.0, json_schema_extra=_ui(0.01))
    noise_max: float = Field(8.0, ge=0.0, le=25.0, json_schema_extra=_ui(0.1))
    jpeg_min: int = Field(60, ge=30, le=100, json_schema_extra=_ui(1, "q"))
    gain_min: float = Field(0.75, ge=0.45, le=1.2, json_schema_extra=_ui(0.01, "x"))
    gain_max: float = Field(1.25, ge=0.8, le=1.6, json_schema_extra=_ui(0.01, "x"))
    # pbr3d: scene, ROI and curriculum
    category: VictimCategory = Field(VictimCategory.all, json_schema_extra={"enum_labels": _CATEGORY_LABELS})
    studio_3tile: bool = False  # isolated 3-tile PBR studio instead of the maze
    vary_image: bool = True  # randomize the victim decal after every sample
    include_wall_fakes: bool = False  # 3D wall fakes (rendered decoys)
    roi_mode: RoiMode = Field(RoiMode.vision_iou, json_schema_extra={"enum_labels": _ROI_LABELS})
    roi_script: str = "active"  # see GET /api/data/roi-scripts
    save_fp: bool = True  # save stray ROIs as background_fp / unknown
    iou_min: float = Field(0.30, ge=0.05, le=0.75, json_schema_extra=_ui(0.05))
    roi_pad_px: int = Field(0, ge=0, le=32, json_schema_extra=_ui(1, "px"))
    difficulty: Difficulty = Field(Difficulty.off, json_schema_extra={"enum_labels": _DIFF_LABELS})
    curriculum_seed: int | None = Field(None, ge=0, le=2**31 - 1)  # None: follows ``seed``


class DataSettings(_Dto):
    studio: StudioSettings = Field(default_factory=StudioSettings)
    generate: GenerateSettings = Field(default_factory=GenerateSettings)


def _fill(dto: BaseModel, obj: Any) -> Any:
    apply_dto(dto, obj)
    return obj


def studio_config(s: StudioSettings) -> VictimStudioConfig:
    """Map the DTO onto the core config (min/max pairs are sanitized: a max below its min follows the min)."""
    pose = _fill(s.pose, RobotPoseRangeConfig())
    pose.dist_max_cm = max(pose.dist_min_cm, pose.dist_max_cm)
    light = _fill(s.lighting, LightingVarianceConfig())
    light.overhead_scale_max = max(light.overhead_scale_min, light.overhead_scale_max)
    light.led_max = max(light.led_min, light.led_max)
    light.kelvin_max = max(light.kelvin_min, light.kelvin_max)
    light.exposure_max = max(light.exposure_min, light.exposure_max)
    noise = _fill(s.noise, NoiseVarianceConfig())
    noise.surface_noise_max = max(noise.surface_noise_min, noise.surface_noise_max)
    noise.cam_grain_max = max(noise.cam_grain_min, noise.cam_grain_max)
    smiley = _fill(s.smiley, SmileyVarianceConfig())
    smiley.stroke_max = max(smiley.stroke_min, smiley.stroke_max)
    return VictimStudioConfig(
        category_idx=CATEGORY_KEYS.index(s.category.value),
        target_id=s.target or None,
        vary_image=s.vary_image,
        studio_3tile=s.studio_3tile,
        include_wall_fakes=s.include_wall_fakes,
        synth_preset_idx=s.classes_preset,
        pose_range=pose,
        light_var=light,
        noise_var=noise,
        smiley_var=smiley,
    )


# -- capture frame meta + REST bodies --------------------------------------------------------------------------


class VictimPoseMeta(BaseModel):
    dist_cm: float
    height_cm: float
    yaw_deg: float


class VictimLightingMeta(BaseModel):
    led: float
    exposure: float
    kelvin: float
    surface_noise: float


class VictimNoiseMeta(BaseModel):
    grain: float
    jpeg_quality: int
    motion_blur_k: int
    vignette: float
    chromatic_px: float


class VictimFrameMeta(BaseModel):
    """Meta block of a ``data.victim`` frame and the body of the capture response."""

    kind: str = "victim"
    capture_seq: int
    seed: int
    w: int
    h: int
    bbox: list[int] | None = None  # [x0, y0, x1, y1] in the w x h frame
    label: str  # victim subtype (happy, sad, neutral, fake_*, harmed, ...)
    victim_id: str
    victim_type: str
    victim_subtype: str
    mode: str  # studio | maze
    category: str
    location: str
    studio_config: str | None = None
    pose: VictimPoseMeta
    lighting: VictimLightingMeta
    noise: VictimNoiseMeta
    noise_applied: bool


class CaptureResponse(VictimFrameMeta):
    ms: float  # server-side capture time


class StudioVictim(BaseModel):
    id: str
    type: str
    subtype: str
    tile: list[int]  # [col, row, floor]
    wall_side: str
    category: str


class StudioVictims(BaseModel):
    victims: list[StudioVictim]
    class_presets: list[str]


class VictimPresetNames(BaseModel):
    names: list[str]


class VictimPresetSave(BaseModel):
    name: str = Field(min_length=1, max_length=64)


# -- generation presets + ROI scripts --------------------------------------------------------------------------


class GenPresetInfo(BaseModel):
    name: str
    builtin: bool  # built-ins (DATASET_GEN_PRESETS) cannot be saved over or deleted
    mode: GenMode | None = None


class GenPresets(BaseModel):
    presets: list[GenPresetInfo]


class GenPresetSave(BaseModel):
    name: str = Field(min_length=1, max_length=64)


class GenPresetApplied(BaseModel):
    """What applying a preset changed: ``data.generate`` and the smiley style in ``data.studio.smiley``."""

    generate: GenerateSettings
    smiley: SmileyStyleSettings


class RoiScript(BaseModel):
    id: str  # value for ``data.generate.roi_script``: "active", "preset:<name>" or "file:<name>.json"
    label: str
    kind: str  # active | preset | file


class RoiScripts(BaseModel):
    scripts: list[RoiScript]
    active_tab: str | None = None  # the Vision tab "active" resolves to now
    active_tab_name: str | None = None


# -- dataset explorer ------------------------------------------------------------------------------------------


class DatasetInfo(BaseModel):
    name: str
    rev: str  # changes whenever the dataset files are rewritten; pass it back to relabel/delete
    count: int
    classes: dict[str, int]
    size: list[int] | None = None  # [height, width] of the samples
    bytes: int
    has_npz: bool
    has_metadata: bool
    modified: float


class SampleRow(BaseModel):
    id: int
    file: str
    label: str
    meta: dict[str, Any]


class SamplePage(BaseModel):
    name: str
    rev: str
    total: int  # samples matching the filter
    offset: int
    limit: int
    samples: list[SampleRow]


class RelabelBody(BaseModel):
    ids: list[int] = Field(min_length=1, max_length=200000)
    label: str = Field(min_length=1, max_length=64)
    rev: str | None = None


class DeleteBody(BaseModel):
    ids: list[int] = Field(min_length=1, max_length=200000)
    rev: str | None = None


class MutationResult(BaseModel):
    changed: int
    dataset: DatasetInfo
