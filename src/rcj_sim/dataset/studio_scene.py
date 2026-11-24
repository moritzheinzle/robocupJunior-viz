"""Cached 3-tile PBR studio scene builder & renderer for isolated victim captures."""

from __future__ import annotations

import copy
import random
from collections import OrderedDict
from typing import Any

import numpy as np

from ..render.fisheye_rig import DualFisheyeRig, FisheyeParams
from ..core.maze_schema import MazeData, MazeSettings, SpawnSpec, TileSpec, VictimSpec
from ..render.mesh_builder import build_alu_posts_mesh, build_floor_meshes, build_victim_mesh, build_walls_mesh
from ..render.pbr_renderer import LightingSettings, PBRRenderer
from ..render.textures import generate_alu_extrusion_pbr, generate_floor_tile_pbr, generate_victim_pbr, generate_white_wall_pbr
from ..vision.gl_interop import apply_sensor_noise, read_gl_texture_bgr
from .pose_sampler import VictimSamplePose, sample_victim_render_pose

STUDIO_CONFIGS = [
    "3-Tile: 3-Wide Wall (Straight)",
    "3-Tile: 3-Wide Wall (Angled)",
    "3-Tile: Left 90° + Right Parallel",
    "3-Tile: Right 90° + Left Parallel",
    "3-Tile: Both 90° Corners",
    "3-Tile: Open Sides (1-Wall + 3-Floor)",
]

MAX_STUDIO_CACHE = 4
_STUDIO_CACHE: OrderedDict[tuple[int, int], tuple[PBRRenderer, list[Any], MazeData]] = OrderedDict()


def build_studio_1wall_maze(cfg_idx: int, v: VictimSpec, settings: MazeSettings) -> tuple[MazeData, VictimSpec]:
    """Build a 3-floor-in-a-line studio MazeData with parallel (2/3-wide) or 90-deg side walls."""
    cfg_idx = cfg_idx % len(STUDIO_CONFIGS)
    w_left = {"north": False, "south": False, "west": False, "east": False}
    w_mid = {"north": True, "south": False, "west": False, "east": False}
    w_right = {"north": False, "south": False, "west": False, "east": False}

    if cfg_idx in (0, 1):
        w_left["north"] = True
        w_right["north"] = True
    elif cfg_idx == 2:
        w_mid["west"] = True
        w_right["north"] = True
    elif cfg_idx == 3:
        w_left["north"] = True
        w_mid["east"] = True
    elif cfg_idx == 4:
        w_mid["west"] = True
        w_mid["east"] = True

    studio_v = VictimSpec(
        id=v.id, col=1, row=0, wall_side="north", type=v.type, subtype=v.subtype,
        elevation_level=0, offset_xy=v.offset_xy, mount_y_m=v.mount_y_m,
        diameter_m=v.diameter_m, protrusion_m=0.0028, rotation_deg=v.rotation_deg,
        style=v.style, rings=v.rings,
    )
    tiles = {
        (0, 0, 0): TileSpec(col=0, row=0, floor="white", elevation_level=0, elevation_m=0.0, walls=w_left),
        (1, 0, 0): TileSpec(col=1, row=0, floor="white", elevation_level=0, elevation_m=0.0, walls=w_mid),
        (2, 0, 0): TileSpec(col=2, row=0, floor="white", elevation_level=0, elevation_m=0.0, walls=w_right),
    }
    studio_maze = MazeData(
        schema_version="2027.1.0", name="Studio 3-Tile", cols=3, rows=1, settings=settings,
        tiles=tiles, victims=[studio_v], spawn=SpawnSpec(col=1, row=0, heading_deg=0.0),
    )
    return studio_maze, studio_v


def _get_cached_studio_scene(
    ctx: Any,
    cfg_idx: int,
    base_settings: MazeSettings,
    sample_v: VictimSpec,
) -> tuple[PBRRenderer, list[Any], MazeData]:
    key = (id(ctx), cfg_idx % len(STUDIO_CONFIGS))
    cached = _STUDIO_CACHE.get(key)
    if cached is not None:
        _STUDIO_CACHE.move_to_end(key)
        return cached

    studio_maze, _ = build_studio_1wall_maze(cfg_idx, sample_v, base_settings)
    sr = PBRRenderer(ctx, maze_extent_m=max(1.0, base_settings.tile_size_m * 3.0))
    f_meshes = build_floor_meshes(studio_maze)
    f_mat = sr.upload_material(generate_floor_tile_pbr("white", size=128), metallic=0.0)
    for fm in f_meshes.values():
        it = sr.create_draw_item(fm, f_mat)
        if it:
            sr.static_items.append(it)
    w_mesh, w_aabbs = build_walls_mesh(studio_maze)
    w_mat = sr.upload_material(generate_white_wall_pbr(size=128), metallic=0.0)
    w_it = sr.create_draw_item(w_mesh, w_mat)
    if w_it:
        sr.static_items.append(w_it)
    p_mesh, p_aabbs = build_alu_posts_mesh(studio_maze)
    p_mat = sr.upload_material(generate_alu_extrusion_pbr(dark=False, size=128), metallic=0.88)
    p_it = sr.create_draw_item(p_mesh, p_mat)
    if p_it:
        sr.static_items.append(p_it)
    w_aabbs.extend(p_aabbs)
    while len(_STUDIO_CACHE) >= MAX_STUDIO_CACHE:
        _old_k, (old_sr, _old_aabbs, _old_maze) = _STUDIO_CACHE.popitem(last=False)
        _release_renderer_gpu(old_sr)
    _STUDIO_CACHE[key] = (sr, w_aabbs, studio_maze)
    return sr, w_aabbs, studio_maze


def _release_renderer_gpu(sr: PBRRenderer) -> None:
    """Safely release VAOs, textures, and FBOs owned by a cached studio PBRRenderer."""
    seen_mats: set[int] = set()
    for item in list(getattr(sr, "static_items", ())):
        for attr in ("vao", "shadow_vao", "vbo"):
            obj = getattr(item, attr, None)
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        mat = getattr(item, "material", None)
        if mat is not None and id(mat) not in seen_mats:
            seen_mats.add(id(mat))
            for t_attr in ("albedo", "roughness", "normal"):
                tex = getattr(mat, t_attr, None)
                if tex is not None:
                    try:
                        tex.release()
                    except Exception:
                        pass
    sr.static_items.clear()

    if hasattr(sr, "release"):
        try:
            sr.release()
            return
        except Exception:
            pass

    for attr in ("shadow_fbo", "shadow_tex", "prog", "shadow_prog", "light_prog", "light_vao", "light_vbo"):
        obj = getattr(sr, attr, None)
        if obj is not None:
            try:
                obj.release()
            except Exception:
                pass


def release_studio_cache(ctx: Any | None = None) -> int:
    """Release cached studio PBRRenderers (all, or only those matching `ctx`) and return count released."""
    ctx_id = id(ctx) if ctx is not None else None
    keys = [k for k in list(_STUDIO_CACHE.keys()) if ctx_id is None or k[0] == ctx_id]
    for k in keys:
        sr, _aabbs, _maze = _STUDIO_CACHE.pop(k)
        _release_renderer_gpu(sr)
    return len(keys)


def render_studio_victim_pose(
    ctx: Any,
    studio_cfg_idx: int,
    v: VictimSpec,
    base_settings: MazeSettings,
    rig: DualFisheyeRig,
    fisheye: FisheyeParams,
    robot_model: np.ndarray,
    pose_range: Any,
    light_var: Any,
    noise_var: Any,
    base_lighting: LightingSettings,
    rng: random.Random | None = None,
) -> tuple[VictimSamplePose, np.ndarray, str]:
    """Render a victim in a cached 3-tile studio scene under the given config."""
    r = rng if rng is not None else random
    studio_maze, studio_v = build_studio_1wall_maze(studio_cfg_idx, v, base_settings)

    p_rng = copy.deepcopy(pose_range)
    cfg_name = STUDIO_CONFIGS[studio_cfg_idx % len(STUDIO_CONFIGS)]
    if "Straight" in cfg_name and "Angled" not in cfg_name:
        p_rng.yaw_max_deg = min(4.0, p_rng.yaw_max_deg)
    elif "Angled" in cfg_name and "Corridor" not in cfg_name:
        p_rng.yaw_max_deg = max(18.0, p_rng.yaw_max_deg)

    sr, w_aabbs, cached_maze = _get_cached_studio_scene(ctx, studio_cfg_idx, base_settings, studio_v)
    v_mesh = build_victim_mesh(cached_maze, studio_v)
    v_mat = sr.upload_material(generate_victim_pbr(studio_v, size=96), metallic=0.0, repeat=False)
    v_it = sr.create_draw_item(v_mesh, v_mat)
    if v_it:
        sr.static_items.append(v_it)

    try:
        sp = sample_victim_render_pose(
            studio_maze, studio_v, w_aabbs, p_rng, light_var, noise_var, base_lighting, rng=r
        )
        sr.render_shadow_map(robot_model, led_pos=sp.led_pos, led_dir=sp.led_dir, lighting=sp.lighting)
        rig.render_victim_pose(sr, sp.c_pos, sp.c_rot, robot_model, sp.led_pos, sp.led_dir, sp.lighting, fisheye)
        src_bgr = read_gl_texture_bgr(rig.victim_cam.out_tex)
        src_bgr = apply_sensor_noise(
            src_bgr,
            grain_sigma=sp.grain_sigma,
            jpeg_quality=sp.jpeg_quality,
            motion_blur_k=sp.motion_blur_k,
            vignette_strength=sp.vignette_strength,
            chromatic_shift_px=sp.chromatic_shift_px,
        )
    finally:
        if v_it and v_it in sr.static_items:
            sr.static_items.remove(v_it)
            v_it.vao.release()
            v_it.shadow_vao.release()
        v_mat.albedo.release()
        v_mat.roughness.release()
        v_mat.normal.release()

    return sp, src_bgr, cfg_name
