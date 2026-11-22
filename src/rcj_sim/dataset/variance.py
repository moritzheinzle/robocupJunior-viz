"""Pydantic-free victim-studio / dataset variance configs, shared by the ImGui UI, the web server and the exporters.

These used to live in ``ui/state.py``; ``dataset/pose_sampler.py`` and ``dataset/exporter_3d.py`` consume them
duck-typed. ``ui/state.py`` re-exports them for the old import paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CATEGORY_KEYS = ("all", "smiley", "cognitive", "fake")  # index == ImGui ``victim_category_idx``
SMILEY_COLOR_MODES = (
    "High-Contrast All",
    "Dark / Charcoal Only",
    "Vibrant Colors",
    "Low-Contrast / Pastel",
)


@dataclass
class LightingVarianceConfig:
    enabled: bool = True
    overhead_scale_min: float = 0.65
    overhead_scale_max: float = 1.95
    led_min: float = 1.10
    led_max: float = 3.40
    kelvin_min: float = 3600.0
    kelvin_max: float = 7000.0
    exposure_min: float = 1.15
    exposure_max: float = 1.85
    diffuser_jitter: bool = True


@dataclass
class RobotPoseRangeConfig:
    dist_min_cm: float = 2.0
    dist_max_cm: float = 14.0
    yaw_max_deg: float = 24.0


@dataclass
class NoiseVarianceConfig:
    enabled: bool = True
    surface_noise_min: float = 0.0
    surface_noise_max: float = 0.45
    cam_grain_min: float = 0.0
    cam_grain_max: float = 8.0
    jpeg_quality_min: int = 85
    motion_blur_max: int = 3
    vignette_max: float = 0.25
    chromatic_max: float = 1.0


@dataclass
class SmileyVarianceConfig:
    enabled: bool = True
    stroke_min: float = 1.6
    stroke_max: float = 7.2
    color_mode: int = 0  # 0=High-Contrast All, 1=Dark/Black Only, 2=Vibrant Colors, 3=Low-Contrast/Pastel
    rot_max_deg: float = 45.0
    vary_eye_shape: bool = True


@dataclass
class VictimViewConfig:
    """Everything a victim-view preset stores: the four variance groups plus free-form dataset keys."""

    pose_range: RobotPoseRangeConfig = field(default_factory=RobotPoseRangeConfig)
    light_var: LightingVarianceConfig = field(default_factory=LightingVarianceConfig)
    noise_var: NoiseVarianceConfig = field(default_factory=NoiseVarianceConfig)
    smiley_var: SmileyVarianceConfig = field(default_factory=SmileyVarianceConfig)
    dataset: dict = field(default_factory=dict)


def filter_victims_by_category(victims: list, category_idx: int) -> list:
    if category_idx == 1:
        return [v for v in victims if v.type == "smiley" and not v.subtype.startswith("fake")]
    if category_idx == 2:
        return [v for v in victims if v.type == "cognitive" and not v.subtype.startswith("fake")]
    if category_idx == 3:
        return [v for v in victims if v.subtype.startswith("fake")]
    return list(victims)
