"""Victim studio capture: one randomized 3D fisheye view of a victim (extracted from ``main.py``).

Shared by the ImGui loop (``main.py``, ``read_image=False``: the victim cam texture stays on the GPU) and the web
server (``read_image=True``: BGR frame with sensor noise applied, plus the fisheye ground-truth bbox).
GL work: engine/main thread only.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.maze_schema import VictimSpec
from ..render.fisheye_rig import project_victim_bbox_fisheye
from ..vision.gl_interop import apply_sensor_noise, read_gl_texture_bgr
from .pose_sampler import (
    SYNTH_CLASS_PRESETS,
    VictimSamplePose,
    _build_synthetic_victim,
    _is_segment_clear_of_walls,
    randomize_victim_in_place,
    refresh_victim_gpu_material,
    sample_victim_render_pose,
)
from .studio_scene import STUDIO_CONFIGS, render_studio_victim_pose
from .variance import (
    CATEGORY_KEYS,
    LightingVarianceConfig,
    NoiseVarianceConfig,
    RobotPoseRangeConfig,
    SmileyVarianceConfig,
    filter_victims_by_category,
)


class NoVictimsError(ValueError):
    """The selected category/target has no victim in the maze (and the studio cannot synthesize one)."""


@dataclass
class VictimStudioConfig:
    """Everything one capture needs. Mirrors the ImGui ``UIState`` fields (see ``ui/victim_preset_adapter``)."""

    category_idx: int = 0  # index into CATEGORY_KEYS
    target_id: str | None = None  # a maze victim id; wins over ``target_idx``
    target_idx: int = 0  # ImGui style: 0 = random in category, n = n-th victim of the filtered pool
    vary_image: bool = True  # randomize the victim decal after every capture (ImGui ``dataset_synth_all``)
    studio_3tile: bool = False  # isolated 3-tile studio instead of the maze (ImGui ``dataset_studio_1wall``)
    include_wall_fakes: bool = False
    synth_preset_idx: int = 2  # SYNTH_CLASS_PRESETS index (studio + vary_image)
    pose_range: RobotPoseRangeConfig = field(default_factory=RobotPoseRangeConfig)
    light_var: LightingVarianceConfig = field(default_factory=LightingVarianceConfig)
    noise_var: NoiseVarianceConfig = field(default_factory=NoiseVarianceConfig)
    smiley_var: SmileyVarianceConfig = field(default_factory=SmileyVarianceConfig)

    @classmethod
    def from_ui_state(cls, ui: Any) -> VictimStudioConfig:
        """ImGui adapter: share the variance objects of ``UIState`` and copy the scalar fields."""
        return cls(
            category_idx=ui.victim_category_idx,
            target_idx=ui.victim_view_idx,
            vary_image=ui.dataset_synth_all,
            studio_3tile=ui.dataset_studio_1wall,
            include_wall_fakes=ui.dataset_include_wall_fakes,
            synth_preset_idx=ui.dataset_synth_preset_idx,
            pose_range=ui.pose_range,
            light_var=ui.light_var,
            noise_var=ui.noise_var,
            smiley_var=ui.smiley_var,
        )


@dataclass
class CaptureResult:
    pose: VictimSamplePose
    victim: VictimSpec
    mode: str  # "studio" | "maze"
    category: str  # CATEGORY_KEYS entry
    location: str  # human readable, e.g. "Floor 0 | Cell (1,0) north" or "Studio: 3-Tile: ..."
    bbox: tuple[int, int, int, int] | None  # (x0, y0, x1, y1) in the fisheye frame
    frame_size: tuple[int, int]  # (w, h) of the fisheye frame
    image: np.ndarray | None = None  # BGR uint8, sensor noise applied; None unless ``read_image``
    studio_config: str | None = None

    @property
    def target(self) -> str:
        return self.victim.id

    def info_text(self) -> str:
        sp, v = self.pose, self.victim
        return (
            f"Victim: {v.id} ({v.type}: {v.subtype})\n"
            f"{self.location}\n"
            f"Dist: {sp.dist_m*100:.1f} cm | H: {sp.cam_height_m*100:.1f} cm | Yaw: {sp.yaw_deg:+.1f} deg\n"
            f"LED: {sp.lighting.led_left_brightness:.2f} | Exp: {sp.lighting.exposure:.2f} | "
            f"Temp: {sp.lighting.overhead_lights[0].kelvin:.0f}K | Noise: {sp.lighting.surface_noise:.2f}"
        )


def victim_pool(maze: Any, cfg: VictimStudioConfig) -> list[VictimSpec]:
    """The maze victims matching the category (fakes only count in 'all' when ``include_wall_fakes``)."""
    pool = filter_victims_by_category(maze.victims, cfg.category_idx)
    if not cfg.include_wall_fakes and cfg.category_idx == 0:
        pool = [pv for pv in pool if not pv.subtype.startswith("fake")]
    return pool


def capture_victim_view(
    app: Any, studio_cfg: VictimStudioConfig, rng: random.Random | None = None, *, read_image: bool = True
) -> CaptureResult:
    """Render one randomized fisheye view of a victim into ``app.rig.victim_cam`` and return what was rendered.

    ``rng=None`` uses the global ``random`` module (ImGui behaviour); pass a seeded ``random.Random`` for
    reproducible poses. Raises :class:`NoVictimsError` when nothing can be captured.
    """
    r: Any = rng if rng is not None else random
    cfg = studio_cfg
    res = app.resources
    robot_model = app.robot.model_matrix()
    pool = victim_pool(app.maze, cfg)
    synth_studio = cfg.studio_3tile and cfg.vary_image
    if not pool and not synth_studio:
        raise NoVictimsError("No victims in selected category.")

    explicit: VictimSpec | None = None
    if cfg.target_id:
        explicit = next((x for x in app.maze.victims if x.id == cfg.target_id), None)
        if explicit is None:
            raise NoVictimsError(f"Unknown victim {cfg.target_id!r}.")
    elif cfg.target_idx > 0 and pool:
        explicit = pool[min(cfg.target_idx - 1, len(pool) - 1)]
    random_target = explicit is None

    if synth_studio and random_target:
        c_pool = SYNTH_CLASS_PRESETS[max(0, min(cfg.synth_preset_idx, len(SYNTH_CLASS_PRESETS) - 1))][1]
        if not cfg.include_wall_fakes:
            c_pool = [s for s in c_pool if not s.startswith("fake") and s != "__random_unknown__"] or [
                "happy", "sad", "neutral",
            ]
        v = _build_synthetic_victim(
            0, 0, 0, "north", r.choice(c_pool),
            app.maze.settings.tile_size_m, app.maze.settings.wall_height_m, rng if rng is not None else random.Random(),
            smiley_var=cfg.smiley_var,
        )
    else:
        v = explicit if explicit is not None else r.choice(pool)

    image: np.ndarray | None = None
    studio_name: str | None = None
    if cfg.studio_3tile:
        cfg_idx = r.randrange(len(STUDIO_CONFIGS))
        sp, studio_img, studio_name = render_studio_victim_pose(
            app.ctx, cfg_idx, v, app.maze.settings, app.rig, app.fisheye,
            robot_model, cfg.pose_range, cfg.light_var, cfg.noise_var, app.lighting, rng=rng,
        )
        loc_str = f"Studio: {studio_name}"
        mode = "studio"
        if read_image:
            image = studio_img  # the studio render already applied the sampled sensor noise
    else:
        mode = "maze"
        sp = None
        tile = app.maze.tiles.get((v.col, v.row, v.elevation_level))
        base_y = tile.elevation_m if tile else 0.0
        wall_aabbs = app.robot.wall_aabbs
        for _ in range(12):
            cand_sp = sample_victim_render_pose(
                app.maze, v, wall_aabbs, cfg.pose_range, cfg.light_var, cfg.noise_var, app.lighting, rng=rng
            )
            gt = project_victim_bbox_fisheye(
                cand_sp.v_pos, cand_sp.r_wall, max(0.015, v.diameter_m * 0.5),
                cand_sp.c_pos, cand_sp.c_rot, app.fisheye, app.rig.out_width, app.rig.out_height,
            )
            if gt is not None and (gt[2] - gt[0]) >= 10 and (gt[3] - gt[1]) >= 10:
                if _is_segment_clear_of_walls(cand_sp.c_pos, cand_sp.v_pos, wall_aabbs, base_y, app.maze.settings.wall_height_m):
                    sp = cand_sp
                    break
        if sp is None:
            sp = sample_victim_render_pose(
                app.maze, v, wall_aabbs, cfg.pose_range, cfg.light_var, cfg.noise_var, app.lighting, rng=rng
            )
        if cfg.vary_image:
            randomize_victim_in_place(v, rng=rng, vary_subtype=random_target, smiley_var=cfg.smiley_var)
            if v.id in app.victim_items:
                refresh_victim_gpu_material(app.renderer, app.victim_items[v.id], v)
                res.last_sim_sig = None
        app.renderer.begin_frame(sp.lighting, led_pos=sp.led_pos, led_dir=sp.led_dir)
        app.renderer.render_shadow_map(robot_model, led_pos=sp.led_pos, led_dir=sp.led_dir, lighting=sp.lighting)
        app.rig.render_victim_pose(
            app.renderer, sp.c_pos, sp.c_rot, robot_model, sp.led_pos, sp.led_dir, sp.lighting, app.fisheye
        )
        loc_str = f"Floor {v.elevation_level} | Cell ({v.col},{v.row}) {v.wall_side}"
        if read_image:
            image = read_gl_texture_bgr(app.rig.victim_cam.out_tex)
            if cfg.noise_var.enabled:  # the ImGui vision preview applies the sampled noise the same way
                image = apply_sensor_noise(
                    image,
                    grain_sigma=sp.grain_sigma,
                    jpeg_quality=sp.jpeg_quality,
                    motion_blur_k=sp.motion_blur_k,
                    vignette_strength=sp.vignette_strength,
                    chromatic_shift_px=sp.chromatic_shift_px,
                )

    res.last_victim_grain = sp.grain_sigma
    res.last_victim_jpeg = sp.jpeg_quality
    res.last_victim_mb = sp.motion_blur_k
    res.last_victim_vig = sp.vignette_strength
    res.last_victim_ca = sp.chromatic_shift_px
    res.victim_frame_gen += 1

    fw, fh = app.rig.out_width, app.rig.out_height
    bbox = project_victim_bbox_fisheye(
        sp.v_pos, sp.r_wall, max(0.015, v.diameter_m * 0.5), sp.c_pos, sp.c_rot, app.fisheye, fw, fh
    )
    cat = CATEGORY_KEYS[max(0, min(cfg.category_idx, len(CATEGORY_KEYS) - 1))]
    return CaptureResult(
        pose=sp, victim=v, mode=mode, category=cat, location=loc_str, bbox=bbox, frame_size=(fw, fh),
        image=image, studio_config=studio_name,
    )
