"""Typed UI state dataclasses, action flags, and TTL-cached filesystem option helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

from ..cm5_vision_hub import CM5VisionState
from ..live_api import LiveRunServer
from ..maze_generator import GeneratorConfig
from ..pi_calib_hub import PiCalibState
from ..victim_presets import list_victim_presets
from ..vision_pipeline import VISION_PRESETS, VisionGraph, build_preset_graph, load_vision_graph
from .panels.dataset_panel import DatasetExplorerState
from .panels.evolve_panel import EvolveUIState
from .panels.file_browser import FileBrowserState
from .panels.maze_2d_view import Editor2DState
from .panels.vision_ui import VisionState
from .tasks import BackgroundTaskManager

WALL_PRESETS = [
    "White-Painted 4K Plywood",
    "Raw 4K Plywood",
    "Matte White Melamine",
    "Textured White Plaster",
]
ALU_PRESETS = [
    "4K Aluminum 1 (Brushed)",
    "4K Aluminum 2 (Metal009)",
    "Anodized Silver (Proc)",
    "Black Anodized 2020",
]
FLOOR_PRESETS = [
    "Matte Competition White",
    "Glossy Laminate White",
    "Scuffed Arena White",
]

_TOOL_NAMES = ["Inspect", "Toggle Wall", "Paint Tile", "Place / Remove Victim", "Set Start Tile"]
_SURFACE_LIST = ["white", "silver", "blue", "red", "black"]
_VICTIM_PRESETS = [
    "Smiley (Happy / Unharmed)",
    "Smiley (Sad / Harmed)",
    "Cognitive (Harmed, +2)",
    "Cognitive (Stable, +1)",
    "Cognitive (Fake Decoy)",
    "Cognitive (Custom Rings)",
]

_FS_CACHE_TTL_S = 2.0
_ROI_SCRIPT_CACHE: dict[Path, tuple[float, list[tuple[str, str, int | Path | None]]]] = {}
_VICTIM_PRESETS_CACHE: dict[Path, tuple[float, list[str]]] = {}


def invalidate_roi_script_cache(root_dir: Path | None = None) -> None:
    if root_dir is None:
        _ROI_SCRIPT_CACHE.clear()
    else:
        _ROI_SCRIPT_CACHE.pop(root_dir, None)


def invalidate_victim_presets_cache(root_dir: Path | None = None) -> None:
    if root_dir is None:
        _VICTIM_PRESETS_CACHE.clear()
    else:
        _VICTIM_PRESETS_CACHE.pop(root_dir, None)


def get_cached_victim_presets(root_dir: Path, *, force_refresh: bool = False) -> list[str]:
    """Return victim preset names with a 2s TTL cache to avoid per-frame directory scans."""
    now = time.monotonic()
    if not force_refresh:
        cached = _VICTIM_PRESETS_CACHE.get(root_dir)
        if cached is not None and (now - cached[0]) < _FS_CACHE_TTL_S:
            return cached[1]
    names = list_victim_presets(root_dir)
    _VICTIM_PRESETS_CACHE[root_dir] = (now, names)
    return names


def get_dataset_roi_script_options(
    root_dir: Path,
    *,
    use_cache: bool = True,
) -> list[tuple[str, str, int | Path | None]]:
    """Return (label, kind, ref) tuples for selecting the ROI Vision script in dataset export."""
    now = time.monotonic()
    if use_cache:
        cached = _ROI_SCRIPT_CACHE.get(root_dir)
        if cached is not None and (now - cached[0]) < _FS_CACHE_TTL_S:
            return cached[1]

    opts: list[tuple[str, str, int | Path | None]] = [("Active Vision Tab", "active", None)]
    for i, pname in enumerate(VISION_PRESETS):
        opts.append((f"Preset: {pname}", "preset", i))
    pdir = root_dir / "assets" / "vision_pipelines"
    if pdir.exists():
        for jp in sorted(pdir.glob("*.json")):
            opts.append((f"File: {jp.name}", "file", jp))
    _ROI_SCRIPT_CACHE[root_dir] = (now, opts)
    return opts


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
class UIState:
    active_workspace: int = 0  # 0 = 3D Simulator, 1 = 2D Maze & Generator, ...
    wall_preset_idx: int = 0
    alu_preset_idx: int = 0
    floor_preset_idx: int = 0
    selected_light_idx: int = 0
    show_debug_rays: bool = True
    available_mazes: list[str] = field(default_factory=list)
    selected_maze_idx: int = 0
    custom_maze_path: str = ""
    maze_status: str = ""
    export_filename: str = "assets/generated-2027.rcjmaze.json"
    gen_cfg: GeneratorConfig = field(default_factory=GeneratorConfig)
    editor_2d: Editor2DState = field(default_factory=Editor2DState)
    dirty_2d: bool = False
    follow_robot: bool = False
    victim_category_idx: int = 0  # 0=All, 1=Valid Smileys, 2=Valid Cognitive, 3=Fake/Decoys
    victim_view_idx: int = 0
    victim_view_info: str = "Press the button to capture a randomized 3D fisheye view of a victim."
    victim_preset_name: str = "default"
    victim_preset_idx: int = 0
    victim_preset_status: str = ""
    light_var: LightingVarianceConfig = field(default_factory=LightingVarianceConfig)
    pose_range: RobotPoseRangeConfig = field(default_factory=RobotPoseRangeConfig)
    noise_var: NoiseVarianceConfig = field(default_factory=NoiseVarianceConfig)
    smiley_var: SmileyVarianceConfig = field(default_factory=SmileyVarianceConfig)
    dataset_out_dir: str = "datasets/smiley_32x32"
    dataset_samples: int = 200
    dataset_seed: int = 123
    dataset_roi_mode: int = 0  # 0=Vision+IoU, 1=GT 3D ROI, 2=Vision Raw
    dataset_roi_script_idx: int = 0  # 0=Active Vision Tab, 1..N=Presets, N+1..=Saved JSONs
    dataset_gt_bw: int = 1     # 0=Grayscale, 1=Otsu BW
    dataset_save_fp: bool = True
    dataset_group_unknown: bool = True
    dataset_synth_all: bool = True
    dataset_synth_preset_idx: int = 2  # 2 = Valid Smileys (happy/sad/neutral) only on wall
    dataset_studio_1wall: bool = False
    dataset_include_wall_fakes: bool = False
    dataset_gen_mode: int = 0  # 0=Fast Synthetic 2D (No 3D/ROI), 1=3D PBR + Fisheye/ROI
    dataset_fast2d_size_idx: int = 0  # 0=32x32, 1=64x64
    dataset_fast2d_bw: bool = False
    dataset_fast2d_persp_deg: float = 28.0
    dataset_fast2d_noise_max: float = 10.0
    dataset_fast2d_preset_idx: int = 0
    dataset_fast2d_white_outside: bool = True
    dataset_fast2d_fake_white_ratio: float = 0.50
    dataset_fast2d_rim_pad_min: float = 1.01
    sim_speed: float = 1.0
    show_3d_map: bool = True
    eval_max_sim_s: float = 120.0
    eval_cam_hz: float = 12.0
    eval_speed: float = 0.28
    eval_file_input: str = ""
    eval_combos: list = field(default_factory=list)
    eval_combo_enabled: list[bool] = field(default_factory=list)
    eval_results: list = field(default_factory=list)
    eval_selected_idx: int = 0
    eval_selected_tile: tuple[int, int, int] | None = None
    eval_selected_victim_idx: int = 0
    eval_snap_glo: int = 0
    eval_ann_glo: int = 0
    eval_session: Any = None
    replay_playing: bool = False
    replay_idx: int = 0
    dataset_fast2d_rim_pad_max: float = 1.06
    dataset_fast2d_blur_prob: float = 0.60
    dataset_fast2d_jpeg_min: int = 55
    dataset_fast2d_gain_min: float = 0.78
    dataset_fast2d_gain_max: float = 1.18
    dataset_append: bool = False
    dataset_curriculum_idx: int = 0  # 0=off, 1=easy, 2=medium, 3=hard
    dataset_curriculum_seed: int = 123
    dataset_status: str = ""
    dataset_exporting: bool = False
    dataset_progress: float = 0.0
    dataset_progress_text: str = ""
    calib_json_path: str = "assets/fisheye_calib.json"
    calib_board_dir: str = "assets/checkerboards"
    calib_cols: int = 9
    calib_rows: int = 6
    calib_square_mm: float = 25.0
    calib_status: str = ""
    live_server: LiveRunServer = field(default_factory=LiveRunServer)
    dataset_explorer: DatasetExplorerState = field(default_factory=DatasetExplorerState)
    vision: VisionState = field(default_factory=VisionState)
    evolve: EvolveUIState = field(default_factory=EvolveUIState)
    pi_calib: PiCalibState = field(default_factory=PiCalibState)
    cm5_vision: CM5VisionState = field(default_factory=CM5VisionState)
    dark_theme: bool = True
    # 3-Studio DaVinci Resolve UX state
    arena_view_mode: int = 0          # 0=3D View, 1=2D Map, 2=Split 3D+2D
    arena_show_fisheye: bool = True
    arena_show_benchmark: bool = False
    perception_stage: int = 0         # 0=Vision Graph, 1=Victim Studio, 2=Dataset & CNN
    hardware_stage: int = 0           # 0=CM5 Streamer, 1=Camera Calib, 2=Live API
    cmd_palette_open: bool = False
    cmd_palette_just_opened: bool = False
    cmd_palette_query: str = ""
    cmd_palette_idx: int = 0
    vision_submode: int = 0           # legacy alias
    ml_submode: int = 0               # legacy alias
    sim_view_tex_glo: int = 0
    sim_det_left_glo: int = 0
    sim_det_right_glo: int = 0
    sim_view_size: tuple[int, int] = (800, 600)
    sim_view_hovered: bool = False
    dock_inited: set[int] = field(default_factory=set)
    # Typed UI-internal state (previously monkey-patched onto UIState)
    ds_auto_loaded: bool = False
    ds_preset_idx: int = 0
    ds_preset_file: str = "my_preset.json"
    ds_preset_fb: FileBrowserState = field(default_factory=FileBrowserState)
    tasks: BackgroundTaskManager = field(default_factory=BackgroundTaskManager, repr=False)


def resolve_dataset_roi_graph(ui_state: UIState, root_dir: Path) -> VisionGraph:
    """Build or return the VisionGraph selected in Batch Dataset Export."""
    opts = get_dataset_roi_script_options(root_dir, use_cache=False)
    idx = max(0, min(ui_state.dataset_roi_script_idx, len(opts) - 1))
    _, kind, ref = opts[idx]
    if kind == "preset" and isinstance(ref, int):
        return build_preset_graph(ref)
    if kind == "file" and isinstance(ref, Path):
        return load_vision_graph(ref)
    return ui_state.vision.graph


def filter_victims_by_category(victims: list, category_idx: int) -> list:
    if category_idx == 1:
        return [v for v in victims if v.type == "smiley" and not v.subtype.startswith("fake")]
    if category_idx == 2:
        return [v for v in victims if v.type == "cognitive" and not v.subtype.startswith("fake")]
    if category_idx == 3:
        return [v for v in victims if v.subtype.startswith("fake")]
    return list(victims)


@dataclass
class UIActions:
    wall_changed: bool = False
    alu_changed: bool = False
    floor_changed: bool = False
    maze_to_load: str | None = None
    generate_requested: bool = False
    export_path: str | None = None
    rebuild_3d_from_maze: bool = False
    center_camera: bool = False
    capture_victim_view: bool = False
    export_dataset: bool = False
    generate_fast2d: bool = False
    cancel_export: bool = False
    run_maze_eval: bool = False
    cancel_maze_eval: bool = False
    jump_to_pose: tuple[float, float, float, float] | None = None
    load_eval_replay: bool = False
