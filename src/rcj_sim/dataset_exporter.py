"""Shared physically-constrained victim sampler & batch 32x32 ML dataset exporter."""

from __future__ import annotations
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np

from .fisheye_rig import DualFisheyeRig, FisheyeParams, project_victim_bbox_fisheye
from .maze_generator import _COGNITIVE_RING_PRESETS, _random_high_contrast_pair
from .maze_schema import MazeData, MazeSettings, SmileyStyle, SpawnSpec, TileSpec, VictimSpec
from .mesh_builder import build_alu_posts_mesh, build_floor_meshes, build_victim_mesh, build_walls_mesh
from .pbr_renderer import GPUDrawItem, LightingSettings, PBRRenderer
from .textures import generate_alu_extrusion_pbr, generate_floor_tile_pbr, generate_victim_pbr, generate_white_wall_pbr
from .vision_pipeline import VisionGraph, apply_sensor_noise, read_gl_texture_bgr

STUDIO_CONFIGS = [
    "3-Tile: 3-Wide Wall (Straight)",
    "3-Tile: 3-Wide Wall (Angled)",
    "3-Tile: Left 90° + Right Parallel",
    "3-Tile: Right 90° + Left Parallel",
    "3-Tile: Both 90° Corners",
    "3-Tile: Open Sides (1-Wall + 3-Floor)",
]

SYNTH_SMILEY_SUBTYPES = ["happy", "sad", "neutral"]
SYNTH_FAKE_SUBTYPES = [
    "fake_empty",
    "fake_x_eyes",
    "fake_tape",
    "fake_scribble",
    "fake_letter_H",
    "fake_letter_S",
    "fake_letter_U",
    "fake_letter_A",
    "fake_letter_X",
    "fake_triangle",
    "fake_square",
    "fake_diamond",
    "fake_rect_grid",
    "fake_multi_dots",
    "fake_noise",
    "fake_ring_noise",
]


@dataclass
class VictimSamplePose:
    c_pos: np.ndarray
    c_rot: np.ndarray
    v_pos: np.ndarray
    r_wall: np.ndarray
    led_pos: tuple[np.ndarray, np.ndarray]
    led_dir: tuple[np.ndarray, np.ndarray]
    lighting: LightingSettings
    dist_m: float
    cam_height_m: float
    yaw_deg: float
    grain_sigma: float
    jpeg_quality: int
    motion_blur_k: int = 0
    vignette_strength: float = 0.0
    chromatic_shift_px: float = 0.0


@dataclass(frozen=True)
class CurriculumPreset:
    """Difficulty curriculum parameters for victim & decoy generation."""

    name: str
    yaw_max_deg: float
    occlusion_prob: float
    occlusion_max_frac: float
    glare_prob: float
    glare_strength: float
    low_contrast_prob: float
    decoy_prob: float


DIFFICULTY_CURRICULA: dict[str, CurriculumPreset] = {
    "off": CurriculumPreset("off", 24.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "easy": CurriculumPreset("easy", 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10),
    "medium": CurriculumPreset("medium", 22.0, 0.25, 0.22, 0.25, 0.45, 0.25, 0.25),
    "hard": CurriculumPreset("hard", 36.0, 0.55, 0.38, 0.55, 0.85, 0.50, 0.40),
}


def apply_curriculum_artifacts(
    src_bgr: np.ndarray,
    gt_box: tuple[int, int, int, int] | None,
    preset: CurriculumPreset,
    rng: random.Random,
) -> tuple[np.ndarray, dict[str, bool]]:
    """Apply curriculum partial occlusion, LED glare, and low-contrast attenuation."""
    flags = {"occluded": False, "glare": False, "low_contrast": False}
    if gt_box is None or preset.name == "off":
        return src_bgr, flags

    h, w = src_bgr.shape[:2]
    x0 = max(0, min(w - 1, int(gt_box[0])))
    y0 = max(0, min(h - 1, int(gt_box[1])))
    x1 = max(x0 + 1, min(w, int(gt_box[2])))
    y1 = max(y0 + 1, min(h, int(gt_box[3])))
    bw, bh = x1 - x0, y1 - y0
    if bw < 4 or bh < 4:
        return src_bgr, flags

    out = src_bgr.copy()

    if preset.low_contrast_prob > 0.0 and rng.random() < preset.low_contrast_prob:
        roi = out[y0:y1, x0:x1].astype(np.float32)
        mean_val = float(roi.mean())
        alpha = rng.uniform(0.35, 0.60)
        out[y0:y1, x0:x1] = np.clip(mean_val + (roi - mean_val) * alpha, 0, 255).astype(np.uint8)
        flags["low_contrast"] = True

    if preset.occlusion_prob > 0.0 and rng.random() < preset.occlusion_prob:
        frac = rng.uniform(0.10, max(0.12, preset.occlusion_max_frac))
        side = rng.choice(["left", "right", "top", "bottom"])
        shade = rng.randint(18, 65)
        if side == "left":
            ox1 = min(x1, x0 + max(1, int(bw * frac)))
            out[y0:y1, x0:ox1] = shade
        elif side == "right":
            ox0 = max(x0, x1 - max(1, int(bw * frac)))
            out[y0:y1, ox0:x1] = shade
        elif side == "top":
            oy1 = min(y1, y0 + max(1, int(bh * frac)))
            out[y0:oy1, x0:x1] = shade
        else:
            oy0 = max(y0, y1 - max(1, int(bh * frac)))
            out[oy0:y1, x0:x1] = shade
        flags["occluded"] = True

    if preset.glare_prob > 0.0 and rng.random() < preset.glare_prob:
        gx = rng.uniform(x0 + 0.2 * bw, x1 - 0.2 * bw)
        gy = rng.uniform(y0 + 0.2 * bh, y1 - 0.2 * bh)
        sigma = max(2.0, 0.24 * max(bw, bh))
        yy, xx = np.ogrid[y0:y1, x0:x1]
        spot = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sigma * sigma))
        boost = (spot[..., None] * (255.0 * preset.glare_strength)).astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1].astype(np.float32) + boost, 0, 255).astype(np.uint8)
        flags["glare"] = True

    return out, flags


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / max(area_a + area_b - inter, 1e-6)


def sample_victim_render_pose(
    maze: MazeData,
    v: VictimSpec,
    wall_aabbs: list[Any],
    pose_range: Any,
    light_var: Any,
    noise_var: Any,
    base_lighting: LightingSettings,
    rng: random.Random | None = None,
) -> VictimSamplePose:
    """Sample a physically reachable robot/camera pose, lighting, and noise for a victim."""
    r = rng if rng is not None else random
    tile = maze.tiles.get((v.col, v.row, v.elevation_level))
    if tile is None:
        tile = next((t for t in maze.tiles.values() if t.col == v.col and t.row == v.row), None)
    base_y = tile.elevation_m if tile else 0.0
    s_m = maze.settings.tile_size_m
    half_t = maze.settings.wall_thickness_m * 0.5
    cx_t, cz_t = (v.col + 0.5) * s_m, (v.row + 0.5) * s_m
    mount_y = base_y + (v.mount_y_m if v.mount_y_m is not None else 0.070) + v.offset_xy[1]
    along = v.offset_xy[0]

    if v.wall_side == "north":
        v_pos = np.array([cx_t + along, mount_y, v.row * s_m + half_t], dtype=np.float32)
        n_in = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        r_wall = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    elif v.wall_side == "south":
        v_pos = np.array([cx_t - along, mount_y, (v.row + 1) * s_m - half_t], dtype=np.float32)
        n_in = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        r_wall = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    elif v.wall_side == "west":
        v_pos = np.array([v.col * s_m + half_t, mount_y, cz_t - along], dtype=np.float32)
        n_in = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        r_wall = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    else:
        v_pos = np.array([(v.col + 1) * s_m - half_t, mount_y, cz_t + along], dtype=np.float32)
        n_in = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        r_wall = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    def _is_robot_clear(rx: float, rz: float, rad: float = 0.085) -> bool:
        for w in wall_aabbs:
            if abs(w.elevation_y - base_y) > maze.settings.wall_height_m:
                continue
            cx = max(w.min_x, min(rx, w.max_x))
            cz = max(w.min_z, min(rz, w.max_z))
            if (rx - cx) ** 2 + (rz - cz) ** 2 < rad * rad:
                return False
        return True

    d_lo = max(0.015, pose_range.dist_min_cm * 0.01)
    d_hi = max(d_lo, pose_range.dist_max_cm * 0.01)
    yaw_j = math.radians(r.uniform(-pose_range.yaw_max_deg, pose_range.yaw_max_deg))
    pitch_j = math.radians(r.uniform(-4.0, 4.0))
    roll_j = math.radians(r.uniform(-3.0, 3.0))
    cy_j, sy_j = math.cos(yaw_j), math.sin(yaw_j)
    base_fwd = -n_in
    side_dir = np.array(
        [base_fwd[0] * cy_j + base_fwd[2] * sy_j, 0.0, -base_fwd[0] * sy_j + base_fwd[2] * cy_j],
        dtype=np.float32,
    )
    side_dir /= max(float(np.linalg.norm(side_dir)), 1e-6)

    r_x, r_z = cx_t, cz_t
    cam_y = base_y + 0.070
    c_pos = np.array([cx_t, cam_y, cz_t], dtype=np.float32)
    aim_dir = np.array([base_fwd[0], 0.0, base_fwd[2]], dtype=np.float32)
    for _ in range(80):
        tgt_d = r.uniform(d_lo, d_hi)
        max_lat = min(s_m * 0.16, tgt_d * 0.65)
        tgt_lat = r.uniform(-max_lat, max_lat)
        cand_cam = v_pos + n_in * tgt_d + r_wall * tgt_lat
        if _is_robot_clear(float(cand_cam[0]), float(cand_cam[2]), 0.025):
            # Aim from cand_cam toward v_pos, then apply yaw_j jitter
            to_v = np.array([v_pos[0] - cand_cam[0], 0.0, v_pos[2] - cand_cam[2]], dtype=np.float32)
            n_tv = float(np.linalg.norm(to_v))
            if n_tv > 1e-5:
                to_v /= n_tv
            else:
                to_v = base_fwd
            aim_dir = np.array(
                [to_v[0] * cy_j + to_v[2] * sy_j, 0.0, -to_v[0] * sy_j + to_v[2] * cy_j],
                dtype=np.float32,
            )
            aim_dir /= max(float(np.linalg.norm(aim_dir)), 1e-6)
            cam_y = base_y + 0.070 + r.uniform(-0.006, 0.006)
            c_pos = np.array([cand_cam[0], cam_y, cand_cam[2]], dtype=np.float32)
            r_x = float(cand_cam[0]) - float(aim_dir[0]) * 0.075
            r_z = float(cand_cam[2]) - float(aim_dir[2]) * 0.075
            break
    else:
        margin = 0.055
        for _ in range(40):
            cand_cx = r.uniform(v.col * s_m + margin, (v.col + 1) * s_m - margin)
            cand_cz = r.uniform(v.row * s_m + margin, (v.row + 1) * s_m - margin)
            if _is_robot_clear(cand_cx, cand_cz, 0.025):
                to_v = np.array([v_pos[0] - cand_cx, 0.0, v_pos[2] - cand_cz], dtype=np.float32)
                n_tv = float(np.linalg.norm(to_v))
                aim_dir = (to_v / n_tv) if n_tv > 1e-5 else base_fwd
                cam_y = base_y + 0.070 + r.uniform(-0.006, 0.006)
                c_pos = np.array([cand_cx, cam_y, cand_cz], dtype=np.float32)
                r_x = cand_cx - float(aim_dir[0]) * 0.075
                r_z = cand_cz - float(aim_dir[2]) * 0.075
                break

    side_dir = aim_dir

    fwd = np.array([side_dir[0], math.sin(pitch_j), side_dir[2]], dtype=np.float32)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    cam_r = np.cross(fwd, up_w)
    cam_r /= max(float(np.linalg.norm(cam_r)), 1e-6)
    cam_u = np.cross(cam_r, fwd)
    cam_u /= max(float(np.linalg.norm(cam_u)), 1e-6)
    cr, sr = math.cos(roll_j), math.sin(roll_j)
    cam_r_r = cam_r * cr + cam_u * sr
    cam_u_r = -cam_r * sr + cam_u * cr
    c_rot = np.column_stack([cam_r_r, cam_u_r, fwd]).astype(np.float32)

    dist = float(np.linalg.norm(v_pos - c_pos))
    led_c = np.array([r_x + side_dir[0] * 0.065, base_y + 0.052, r_z + side_dir[2] * 0.065], dtype=np.float32)
    v_led_pos = (led_c + cam_r_r * 0.015, led_c - cam_r_r * 0.015)
    v_led_dir = (fwd, fwd)

    cap_light = copy.deepcopy(base_lighting)
    if light_var.enabled:
        ov_scale = r.uniform(light_var.overhead_scale_min, max(light_var.overhead_scale_min, light_var.overhead_scale_max))
        kv = r.uniform(light_var.kelvin_min, max(light_var.kelvin_min, light_var.kelvin_max))
        for ol in cap_light.overhead_lights:
            ol.intensity *= ov_scale
            ol.kelvin = kv
            if light_var.diffuser_jitter:
                ol.offset_x += r.uniform(-0.45, 0.45)
                ol.offset_z += r.uniform(-0.45, 0.45)
        led_val = r.uniform(light_var.led_min, max(light_var.led_min, light_var.led_max))
        cap_light.led_left_brightness = led_val
        cap_light.led_right_brightness = led_val
        cap_light.exposure = r.uniform(light_var.exposure_min, max(light_var.exposure_min, light_var.exposure_max))

    grain_sigma = 0.0
    jpeg_q = 100
    mb_k = 0
    vig_s = 0.0
    ca_px = 0.0
    if noise_var.enabled:
        cap_light.surface_noise = r.uniform(noise_var.surface_noise_min, max(noise_var.surface_noise_min, noise_var.surface_noise_max))
        cap_light.noise_seed = r.uniform(0.0, 1000.0)
        grain_sigma = r.uniform(noise_var.cam_grain_min, max(noise_var.cam_grain_min, noise_var.cam_grain_max))
        jpeg_q = r.randint(min(100, noise_var.jpeg_quality_min), 100)
        if getattr(noise_var, "motion_blur_max", 0) >= 3:
            mb_k = r.choice([0, r.randint(3, int(noise_var.motion_blur_max))])
        vig_s = r.uniform(0.0, max(0.0, float(getattr(noise_var, "vignette_max", 0.0))))
        ca_px = r.uniform(0.0, max(0.0, float(getattr(noise_var, "chromatic_max", 0.0))))

    return VictimSamplePose(
        c_pos=c_pos,
        c_rot=c_rot,
        v_pos=v_pos,
        r_wall=r_wall,
        led_pos=v_led_pos,
        led_dir=v_led_dir,
        lighting=cap_light,
        dist_m=dist,
        cam_height_m=cam_y - base_y,
        yaw_deg=math.degrees(yaw_j),
        grain_sigma=grain_sigma,
        jpeg_quality=jpeg_q,
        motion_blur_k=mb_k,
        vignette_strength=vig_s,
        chromatic_shift_px=ca_px,
    )


def victim_label(v: VictimSpec, group_unknown: bool = False) -> str:
    if v.subtype.startswith("fake"):
        return "unknown" if group_unknown else v.subtype
    if v.type == "cognitive":
        return "cognitive" if group_unknown else f"cognitive_{v.subtype}"
    return v.subtype


SYNTH_CLASS_PRESETS: list[tuple[str, list[str]]] = [
    ("4-Class CNN (happy/sad/neutral + unknown)", ["happy", "sad", "neutral", "__random_unknown__"]),
    ("5-Class CNN (happy/sad/neutral + cognitive + unknown)", ["happy", "sad", "neutral", "__cognitive__", "__random_unknown__"]),
    ("All (Individual Fake Classes)", SYNTH_SMILEY_SUBTYPES + SYNTH_FAKE_SUBTYPES),
    ("Valid Smileys (happy/sad/neutral)", SYNTH_SMILEY_SUBTYPES),
    ("happy only", ["happy"]),
    ("sad only", ["sad"]),
    ("neutral only", ["neutral"]),
    ("Cognitive Targets Only (1-5 rings)", ["__cognitive__"]),
    ("Unknown / Invalid Geometry Only", SYNTH_FAKE_SUBTYPES),
]


def collect_solid_walls(maze: MazeData) -> list[tuple[int, int, int, str]]:
    """Collect all solid wall faces (col, row, level, side) across the maze."""
    walls: list[tuple[int, int, int, str]] = []
    for t in maze.tiles.values():
        if t.ramp_direction is not None or t.floor == "hole":
            continue
        for side in ("north", "south", "east", "west"):
            if t.walls.get(side):
                walls.append((t.col, t.row, t.elevation_level, side))
    return walls


def _is_segment_clear_of_walls(
    p0: np.ndarray,
    p1: np.ndarray,
    wall_aabbs: list[Any],
    base_y: float,
    wall_h: float,
) -> bool:
    """Return True if segment p0->p1 (stopping just before p1's wall) hits no neighbor wall."""
    dx = float(p1[0] - p0[0])
    dz = float(p1[2] - p0[2])
    seg_len = math.hypot(dx, dz)
    if seg_len < 1e-4:
        return True
    # Test 8 interior samples along 10%..88% of segment (avoids victim's own wall at 100%)
    for k in range(1, 8):
        t = 0.10 + 0.78 * (k / 7.0)
        sx = float(p0[0]) + dx * t
        sz = float(p0[2]) + dz * t
        for w in wall_aabbs:
            if abs(w.elevation_y - base_y) > wall_h:
                continue
            if w.min_x <= sx <= w.max_x and w.min_z <= sz <= w.max_z:
                return False
    return True


_DARK_COLORS = ("#0a0a0a", "#1a1a1a", "#262626", "#383838", "#4a4a4a")
_VIBRANT_COLORS = ("#0d47a1", "#b71c1c", "#1b5e20", "#e65100", "#4a148c", "#006064", "#880e4f", "#1565c0", "#c62828")
_PASTEL_COLORS = ("#6e6e6e", "#8a8a8a", "#7c98b3", "#b08a7a", "#7fa68a", "#9e8bb8")
_LIGHT_BG = ("#f5f5f5", "#ffffff", "#eceff1", "#fafafa")


def _hex_luma(h: str) -> float:
    s = h.lstrip("#")
    if len(s) != 6:
        return 128.0
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _sample_smiley_style(r: random.Random, smiley_var: Any = None) -> tuple[float, SmileyStyle]:
    """Sample rotation and SmileyStyle according to SmileyVarianceConfig."""
    if smiley_var is not None and not getattr(smiley_var, "enabled", True):
        return 0.0, SmileyStyle()
    s_min = float(getattr(smiley_var, "stroke_min", 1.6)) if smiley_var is not None else 1.6
    s_max = max(s_min, float(getattr(smiley_var, "stroke_max", 7.2)) if smiley_var is not None else 7.2)
    rot_max = float(getattr(smiley_var, "rot_max_deg", 45.0)) if smiley_var is not None else 45.0
    cmode = int(getattr(smiley_var, "color_mode", 0)) if smiley_var is not None else 0
    vary_eye = bool(getattr(smiley_var, "vary_eye_shape", True)) if smiley_var is not None else True

    fg_hex, bg_hex = _random_high_contrast_pair(r)
    if cmode == 1:
        fg_hex = r.choice(_DARK_COLORS)
    elif cmode == 2:
        fg_hex = r.choice(_VIBRANT_COLORS)
    elif cmode == 3:
        fg_hex = r.choice(_PASTEL_COLORS)
    elif cmode == 0 and r.random() < 0.5:
        fg_hex = r.choice(_DARK_COLORS + _VIBRANT_COLORS)

    # Never allow same-luminance stroke & fill (e.g., black stroke on black fill)
    fg_lum = _hex_luma(fg_hex)
    if abs(fg_lum - _hex_luma(bg_hex)) < 85.0:
        bg_hex = "#ffffff" if fg_lum < 165.0 else "#1a1a1a"

    eye_sh = r.choice(["oval", "circle", "arc", "dot"]) if vary_eye else "oval"
    return r.uniform(-rot_max, rot_max), SmileyStyle(
        stroke_color=fg_hex,
        stroke_width=r.uniform(s_min, s_max),
        bg_color=bg_hex,
        eye_shape=eye_sh,
    )


def _build_synthetic_victim(
    col: int,
    row: int,
    level: int,
    wall_side: str,
    subtype: str,
    tile_size_m: float,
    wall_height_m: float,
    rng: random.Random,
    smiley_var: Any = None,
) -> VictimSpec:
    """Create a rule-compliant randomized VictimSpec on any solid maze wall."""
    rot_deg, style = _sample_smiley_style(rng, smiley_var)
    if subtype == "__cognitive__" or subtype.startswith("cognitive"):
        diam = 0.050
        max_lat = max(0.02, tile_size_m * 0.34 - diam * 0.5)
        mount_y = rng.uniform(0.038 + diam * 0.5, max(0.045 + diam * 0.5, wall_height_m - 0.028 - diam * 0.5))
        n_rings = rng.randint(1, 5)
        rings = [rng.choice(["#212121", "#388e3c", "#1976d2", "#fbc02d", "#d32f2f"]) for _ in range(n_rings)]
        return VictimSpec(
            id=f"synth_cognitive_{rng.randint(0, 999999)}",
            col=col,
            row=row,
            wall_side=wall_side,
            type="cognitive",
            subtype=rng.choice(["harmed", "stable", "unharmed"]),
            elevation_level=level,
            offset_xy=(rng.uniform(-max_lat, max_lat), 0.0),
            mount_y_m=mount_y,
            diameter_m=diam,
            protrusion_m=0.0028,
            rotation_deg=rot_deg,
            rings=rings,
        )
    diam = rng.uniform(0.035, 0.050)
    # Rule-compliant wall placement: keep inside tile margins & above floor/below wall top
    max_lat = max(0.02, tile_size_m * 0.34 - diam * 0.5)
    mount_y = rng.uniform(0.038 + diam * 0.5, max(0.045 + diam * 0.5, wall_height_m - 0.028 - diam * 0.5))
    return VictimSpec(
        id=f"synth_{subtype}_{rng.randint(0, 999999)}",
        col=col,
        row=row,
        wall_side=wall_side,
        type="smiley",
        subtype=subtype,
        elevation_level=level,
        offset_xy=(rng.uniform(-max_lat, max_lat), 0.0),
        mount_y_m=mount_y,
        diameter_m=diam,
        protrusion_m=0.0028,
        rotation_deg=rot_deg,
        style=style,
    )


def build_studio_1wall_maze(cfg_idx: int, v: VictimSpec, settings: MazeSettings) -> tuple[MazeData, VictimSpec]:
    """Build a 3-floor-in-a-line studio MazeData with parallel (2/3-wide) or 90-deg side walls."""
    cfg_idx = cfg_idx % len(STUDIO_CONFIGS)
    # Center tile (1, 0) always has the main north wall holding the victim.
    # Neighbor tiles (0, 0) and (2, 0) have either a parallel north wall or a 90-deg wall towards the robot.
    w_left = {"north": False, "south": False, "west": False, "east": False}
    w_mid = {"north": True, "south": False, "west": False, "east": False}
    w_right = {"north": False, "south": False, "west": False, "east": False}

    if cfg_idx in (0, 1):
        # 3-wide continuous long wall
        w_left["north"] = True
        w_right["north"] = True
    elif cfg_idx == 2:
        # Left 90-deg wall towards robot + Right parallel (2-wide wall)
        w_mid["west"] = True
        w_right["north"] = True
    elif cfg_idx == 3:
        # Right 90-deg wall towards robot + Left parallel (2-wide wall)
        w_left["north"] = True
        w_mid["east"] = True
    elif cfg_idx == 4:
        # Both left and right 90-deg walls towards robot (U-alcove)
        w_mid["west"] = True
        w_mid["east"] = True
    # cfg_idx == 5: Open sides (only center main wall + 3 floors)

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


_STUDIO_CACHE: dict[tuple[int, int], tuple[PBRRenderer, list[Any], MazeData]] = {}


def _get_cached_studio_scene(ctx: Any, cfg_idx: int, base_settings: MazeSettings, sample_v: VictimSpec) -> tuple[PBRRenderer, list[Any], MazeData]:
    key = (id(ctx), cfg_idx % len(STUDIO_CONFIGS))
    cached = _STUDIO_CACHE.get(key)
    if cached is not None:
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
    _STUDIO_CACHE[key] = (sr, w_aabbs, studio_maze)
    return sr, w_aabbs, studio_maze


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

    # Adjust pose_range temporarily for Straight vs Angled configs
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


def randomize_victim_in_place(
    v: VictimSpec,
    rng: random.Random | None = None,
    vary_subtype: bool = True,
    smiley_var: Any = None,
) -> None:
    """Mutate a maze victim's visual style (and optionally subtype) so every visit has a fresh look."""
    r = rng if rng is not None else random
    if v.type == "smiley":
        v.rotation_deg, v.style = _sample_smiley_style(r, smiley_var)
        if vary_subtype:
            if v.subtype.startswith("fake"):
                v.subtype = r.choice(SYNTH_FAKE_SUBTYPES)
            else:
                v.subtype = r.choice(SYNTH_SMILEY_SUBTYPES)
    elif v.type == "cognitive":
        if vary_subtype:
            v.subtype = r.choice(["harmed", "stable", "unharmed"])
        presets = _COGNITIVE_RING_PRESETS.get(v.subtype)
        if presets:
            v.rings = list(r.choice(presets))


def refresh_victim_gpu_material(renderer: PBRRenderer, v_item: GPUDrawItem, v: VictimSpec) -> None:
    """Re-upload a victim's PBR texture set and release its previous GPU textures."""
    old_mat = v_item.material
    v_item.material = renderer.upload_material(generate_victim_pbr(v, size=96), metallic=0.0, repeat=False)
    old_mat.albedo.release()
    old_mat.roughness.release()
    old_mat.normal.release()


def iter_export_32x32_dataset(
    maze: MazeData,
    victims: list[VictimSpec],
    renderer: PBRRenderer,
    rig: DualFisheyeRig,
    fisheye: FisheyeParams,
    robot_model: np.ndarray,
    wall_aabbs: list[Any],
    base_lighting: LightingSettings,
    graph: VisionGraph,
    out_dir: Path,
    num_samples: int,
    pose_range: Any,
    light_var: Any,
    noise_var: Any,
    seed: int = 123,
    roi_mode: int = 0,  # 0=Vision ROI + IoU Check, 1=Ground-Truth 3D ROI (Jitter), 2=Vision ROI (No IoU)
    gt_bw_mode: int = 1,  # 0=Grayscale, 1=Otsu BW (for GT 3D ROI mode)
    save_fp_negatives: bool = True,
    synthesize_variations: bool = True,
    include_fakes: bool = True,
    synth_class_preset_idx: int = 0,
    use_studio_1wall: bool = False,
    victim_items: dict[str, GPUDrawItem] | None = None,
    difficulty: str = "medium",
    curriculum_seed: int | None = None,
    smiley_var: Any = None,
    group_unknown: bool = False,
    append: bool = False,
    size: int = 32,
):
    """Incrementally render and export N labeled 32x32 or 64x64 samples, yielding progress tuples."""
    size = max(16, int(size))
    solid_walls = collect_solid_walls(maze)
    if not victims and not ((synthesize_variations or use_studio_1wall) and (solid_walls or use_studio_1wall)):
        raise ValueError("No victims or solid walls available to export.")

    diff_key = difficulty.lower().strip()
    preset = DIFFICULTY_CURRICULA.get(diff_key, DIFFICULTY_CURRICULA["medium"])
    eff_cur_seed = seed if curriculum_seed is None else int(curriculum_seed)
    cur_rng = random.Random(eff_cur_seed)
    eff_pose_range = copy.copy(pose_range)
    if preset.name != "off":
        eff_pose_range.yaw_max_deg = preset.yaw_max_deg

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    images: list[np.ndarray] = []
    labels: list[str] = []
    meta_lines: list[str] = []
    if append and (out_dir / "metadata.jsonl").exists():
        meta_lines = [ln for ln in (out_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    start_offset = len(meta_lines)
    gt_valid = 0
    fp_saved = 0
    missed = 0

    if 0 <= synth_class_preset_idx < len(SYNTH_CLASS_PRESETS):
        synth_pool = list(SYNTH_CLASS_PRESETS[synth_class_preset_idx][1])
    else:
        synth_pool = list(SYNTH_SMILEY_SUBTYPES) + (list(SYNTH_FAKE_SUBTYPES) if include_fakes else [])

    for idx in range(num_samples):
        for _once in (0,):
            sp = None
            v = None
            gt_box = None

            if use_studio_1wall:
                pool_has_fakes = any(s.startswith("fake") or s == "__random_unknown__" for s in synth_pool)
                if include_fakes and pool_has_fakes and preset.decoy_prob > 0.0 and cur_rng.random() < preset.decoy_prob:
                    subtype = cur_rng.choice(SYNTH_FAKE_SUBTYPES)
                else:
                    subtype = synth_pool[idx % len(synth_pool)]
                if subtype == "__random_unknown__":
                    subtype = rng.choice(SYNTH_FAKE_SUBTYPES)
                if not include_fakes and subtype.startswith("fake"):
                    gray, kind = generate_grayscale_fake_patch(32, rng)
                    lbl = "unknown" if group_unknown else f"fake_{kind}"
                    cls_dir = out_dir / lbl
                    cls_dir.mkdir(parents=True, exist_ok=True)
                    rel_file = f"{lbl}/{start_offset + idx:05d}.png"
                    cv2.imwrite(str(out_dir / rel_file), gray)
                    images.append(gray)
                    labels.append(lbl)
                    meta_lines.append(
                        json.dumps({
                            "file": rel_file,
                            "label": lbl,
                            "victim_id": f"gray_fake_{idx:05d}",
                            "type": "synthetic_gray_fake",
                            "subtype": kind,
                            "roi_mode": roi_mode,
                        })
                    )
                    gt_valid += 1
                    break
                cand_v = _build_synthetic_victim(
                    0, 0, 0, "north", subtype,
                    maze.settings.tile_size_m, maze.settings.wall_height_m, rng, smiley_var=smiley_var,
                ) if synthesize_variations else (victims[idx % len(victims)] if victims else _build_synthetic_victim(0, 0, 0, "north", subtype, maze.settings.tile_size_m, maze.settings.wall_height_m, rng, smiley_var=smiley_var))
                cfg_idx = idx % len(STUDIO_CONFIGS)
                sp, src_bgr, _cfg_name = render_studio_victim_pose(
                    renderer.ctx, cfg_idx, cand_v, maze.settings, rig, fisheye,
                    robot_model, eff_pose_range, light_var, noise_var, base_lighting, rng=rng,
                )
                v = cand_v
                lbl = victim_label(v, group_unknown=group_unknown)
                rendered_subtype = v.subtype
                gt_box = project_victim_bbox_fisheye(
                    sp.v_pos, sp.r_wall, max(0.015, v.diameter_m * 0.5),
                    sp.c_pos, sp.c_rot, fisheye, rig.out_width, rig.out_height,
                )
            else:
                # Sample in-maze victim with visibility check, then vary its appearance after visit
                for _attempt in range(12):
                    cand_v = victims[idx % len(victims)] if victims else None
                    if cand_v is None:
                        break
                    cand_sp = sample_victim_render_pose(
                        maze, cand_v, wall_aabbs, eff_pose_range, light_var, noise_var, base_lighting, rng=rng
                    )
                    cand_gt = project_victim_bbox_fisheye(
                        cand_sp.v_pos, cand_sp.r_wall, max(0.015, cand_v.diameter_m * 0.5),
                        cand_sp.c_pos, cand_sp.c_rot, fisheye, rig.out_width, rig.out_height,
                    )
                    if cand_gt is None or (cand_gt[2] - cand_gt[0]) < 10 or (cand_gt[3] - cand_gt[1]) < 10:
                        continue
                    tile = maze.tiles.get((cand_v.col, cand_v.row, cand_v.elevation_level))
                    base_y = tile.elevation_m if tile else 0.0
                    if not _is_segment_clear_of_walls(cand_sp.c_pos, cand_sp.v_pos, wall_aabbs, base_y, maze.settings.wall_height_m):
                        continue
                    v, sp, gt_box = cand_v, cand_sp, cand_gt
                    break

                if v is None or sp is None:
                    missed += 1
                    break

                renderer.render_shadow_map(robot_model, led_pos=sp.led_pos, led_dir=sp.led_dir, lighting=sp.lighting)
                rig.render_victim_pose(renderer, sp.c_pos, sp.c_rot, robot_model, sp.led_pos, sp.led_dir, sp.lighting, fisheye)
                src_bgr = read_gl_texture_bgr(rig.victim_cam.out_tex)
                src_bgr = apply_sensor_noise(
                    src_bgr,
                    grain_sigma=sp.grain_sigma,
                    jpeg_quality=sp.jpeg_quality,
                    motion_blur_k=sp.motion_blur_k,
                    vignette_strength=sp.vignette_strength,
                    chromatic_shift_px=sp.chromatic_shift_px,
                )

                lbl = victim_label(v, group_unknown=group_unknown)
                rendered_subtype = v.subtype
                # Vary this victim's appearance after it was visited so the next visit sees a fresh image
                if synthesize_variations:
                    randomize_victim_in_place(v, rng=rng, vary_subtype=True, smiley_var=smiley_var)
                    if victim_items is not None and v.id in victim_items:
                        refresh_victim_gpu_material(renderer, victim_items[v.id], v)

            src_bgr, cur_flags = apply_curriculum_artifacts(src_bgr, gt_box, preset, cur_rng)
            iou = 0.0

            if roi_mode == 1:
                if gt_box is None:
                    missed += 1
                    break
                x0, y0, x1, y1 = gt_box
                bw, bh = x1 - x0, y1 - y0
                side = int(max(bw, bh) * rng.uniform(1.06, 1.24))
                cx_b = (x0 + x1) * 0.5 + rng.uniform(-0.06, 0.06) * bw
                cy_b = (y0 + y1) * 0.5 + rng.uniform(-0.06, 0.06) * bh
                rx0 = max(0, int(cx_b - side * 0.5))
                ry0 = max(0, int(cy_b - side * 0.5))
                rx1 = min(src_bgr.shape[1], int(cx_b + side * 0.5))
                ry1 = min(src_bgr.shape[0], int(cy_b + side * 0.5))
                crop = cv2.cvtColor(src_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY)
                if crop.size == 0:
                    missed += 1
                    break
                clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
                crop = clahe.apply(crop)
                scaled = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if min(crop.shape) >= size else cv2.INTER_LINEAR)
                if gt_bw_mode == 1:
                    _, gray = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                else:
                    gray = scaled
                if int(gray.max()) - int(gray.min()) < 8:
                    missed += 1
                    break
                iou = 1.0
                gt_valid += 1
            else:
                out_bgr = graph.evaluate(src_bgr)
                gray = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2GRAY) if out_bgr.ndim == 3 else out_bgr
                if gray.shape != (size, size):
                    interp = cv2.INTER_AREA if min(gray.shape[:2]) >= size else cv2.INTER_LINEAR
                    gray = cv2.resize(gray, (size, size), interpolation=interp)
                if gt_bw_mode == 1:
                    _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

                if int(gray.max()) - int(gray.min()) < 8:
                    missed += 1
                    break

                if roi_mode == 0:
                    if graph.last_roi_count == 0 or not graph.last_rois:
                        if rendered_subtype.startswith("fake"):
                            if gt_box is not None:
                                x0, y0, x1, y1 = gt_box
                                cx_b, cy_b = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                                side = int(max(x1 - x0, y1 - y0) * rng.uniform(1.06, 1.24))
                                rx0 = max(0, int(cx_b - side * 0.5))
                                ry0 = max(0, int(cy_b - side * 0.5))
                                rx1 = min(src_bgr.shape[1], int(cx_b + side * 0.5))
                                ry1 = min(src_bgr.shape[0], int(cy_b + side * 0.5))
                                crop = cv2.cvtColor(src_bgr[ry0:ry1, rx0:rx1], cv2.COLOR_BGR2GRAY) if (rx1 > rx0 and ry1 > ry0) else None
                                if crop is not None and crop.size > 0 and (int(crop.max()) - int(crop.min()) >= 8):
                                    gray = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if min(crop.shape) >= size else cv2.INTER_LINEAR)
                                else:
                                    gray, _ = generate_grayscale_fake_patch(size, rng)
                            else:
                                gray, _ = generate_grayscale_fake_patch(size, rng)
                            if gt_bw_mode == 1:
                                _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                            gt_valid += 1
                        else:
                            missed += 1
                            break
                    else:
                        roi_box = graph.last_rois[0].get("bbox")
                        if gt_box is not None and roi_box is not None:
                            iou = bbox_iou(roi_box, gt_box)
                        if iou >= 0.30:
                            gt_valid += 1
                        elif rendered_subtype.startswith("fake"):
                            gt_valid += 1
                        elif save_fp_negatives:
                            lbl = "unknown" if group_unknown else "background_fp"
                            fp_saved += 1
                        else:
                            missed += 1
                            break
                else:
                    gt_valid += 1

            if gray.ndim == 3:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
            if gray.shape != (size, size):
                gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA if min(gray.shape[:2]) >= size else cv2.INTER_LINEAR)

            cls_dir = out_dir / lbl
            cls_dir.mkdir(parents=True, exist_ok=True)
            rel_file = f"{lbl}/{start_offset + idx:05d}.png"
            cv2.imwrite(str(out_dir / rel_file), gray)

            images.append(gray)
            labels.append(lbl)
            meta_lines.append(
                json.dumps({
                    "file": rel_file,
                    "label": lbl,
                    "victim_id": v.id,
                    "type": v.type,
                    "subtype": rendered_subtype,
                    "dist_cm": round(sp.dist_m * 100.0, 2),
                    "yaw_deg": round(sp.yaw_deg, 2),
                    "surface_noise": round(sp.lighting.surface_noise, 3),
                    "grain_sigma": round(sp.grain_sigma, 2),
                    "jpeg_quality": sp.jpeg_quality,
                    "roi_count": graph.last_roi_count if roi_mode != 1 else 1,
                    "gt_iou": round(iou, 3),
                    "difficulty": preset.name,
                    "curriculum_seed": eff_cur_seed,
                    "occluded": cur_flags["occluded"],
                    "glare": cur_flags["glare"],
                    "low_contrast": cur_flags["low_contrast"],
                })
            )
        yield (idx + 1, num_samples, gt_valid, fp_saved, missed, None)

    (out_dir / "metadata.jsonl").write_text("\n".join(meta_lines) + ("\n" if meta_lines else ""), encoding="utf-8")
    if images:
        np.savez_compressed(
            out_dir / "dataset.npz",
            images=np.stack(images, axis=0),
            labels=np.array(labels),
        )
    final_res = {
        "count": len(images),
        "out_dir": str(out_dir),
        "classes": sorted(set(labels)),
        "gt_valid": gt_valid,
        "fp_saved": fp_saved,
        "missed": missed,
    }
    yield (num_samples, num_samples, gt_valid, fp_saved, missed, final_res)


def export_32x32_dataset(
    maze: MazeData,
    victims: list[VictimSpec],
    renderer: PBRRenderer,
    rig: DualFisheyeRig,
    fisheye: FisheyeParams,
    robot_model: np.ndarray,
    wall_aabbs: list[Any],
    base_lighting: LightingSettings,
    graph: VisionGraph,
    out_dir: Path,
    num_samples: int,
    pose_range: Any,
    light_var: Any,
    noise_var: Any,
    seed: int = 123,
    roi_mode: int = 0,
    gt_bw_mode: int = 1,
    save_fp_negatives: bool = True,
    synthesize_variations: bool = True,
    include_fakes: bool = True,
    synth_class_preset_idx: int = 0,
    use_studio_1wall: bool = False,
    victim_items: dict[str, GPUDrawItem] | None = None,
    difficulty: str = "medium",
    curriculum_seed: int | None = None,
    smiley_var: Any = None,
    group_unknown: bool = False,
    append: bool = False,
) -> dict[str, Any]:
    """Render and export N labeled 32x32 samples synchronously."""
    final_res: dict[str, Any] = {}
    for _done, _tot, _gt, _fp, _miss, res in iter_export_32x32_dataset(
        maze=maze,
        victims=victims,
        renderer=renderer,
        rig=rig,
        fisheye=fisheye,
        robot_model=robot_model,
        wall_aabbs=wall_aabbs,
        base_lighting=base_lighting,
        graph=graph,
        out_dir=out_dir,
        num_samples=num_samples,
        pose_range=pose_range,
        light_var=light_var,
        noise_var=noise_var,
        seed=seed,
        roi_mode=roi_mode,
        gt_bw_mode=gt_bw_mode,
        save_fp_negatives=save_fp_negatives,
        synthesize_variations=synthesize_variations,
        include_fakes=include_fakes,
        synth_class_preset_idx=synth_class_preset_idx,
        use_studio_1wall=use_studio_1wall,
        victim_items=victim_items,
        difficulty=difficulty,
        curriculum_seed=curriculum_seed,
        smiley_var=smiley_var,
        group_unknown=group_unknown,
        append=append,
    ):
        if res is not None:
            final_res = res
    return final_res


_GRAY_FAKE_KINDS = (
    "letter_H",
    "letter_S",
    "letter_U",
    "letter_A",
    "letter_X",
    "letter_T",
    "letter_E",
    "letter_8",
    "triangle",
    "square",
    "diamond",
    "pentagon",
    "star",
    "cross",
    "rect_grid",
    "stripes",
    "double_ring",
    "empty_circle",
    "x_eyes",
    "one_eye",
    "tape_strip",
    "scribble",
    "multi_dots",
    "partial_arc",
    "edge_corner",
    "gaussian_blobs",
    "salt_pepper",
)


def generate_grayscale_fake_patch(
    size: int,
    rng: random.Random,
    white_bg_prob: float = 0.50,
    noise_max: float = 11.0,
    blur_prob: float = 0.65,
) -> tuple[np.ndarray, str]:
    """Synthesize a realistic 32x32 or 64x64 grayscale invalid-geometry/confuser patch."""
    sz = max(16, int(size))
    hi_sz = 128
    np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))

    for _attempt in range(8):
        kind = rng.choice(_GRAY_FAKE_KINDS)
        use_white_rim = rng.random() < white_bg_prob
        if use_white_rim:
            bg_val = 255
            fg_val = rng.randint(15, 115)
            canvas = np.full((hi_sz, hi_sz), 255, dtype=np.uint8)
        else:
            bg_val = rng.randint(120, 240) if rng.random() < 0.72 else rng.randint(25, 105)
            fg_val = rng.randint(15, 90) if bg_val > 115 else rng.randint(155, 245)
            if abs(bg_val - fg_val) < 45:
                fg_val = 25 if bg_val > 128 else 230

            # Subtle wall lighting gradient across the patch
            yy, xx = np.mgrid[0:hi_sz, 0:hi_sz].astype(np.float32) / float(hi_sz)
            gx = rng.uniform(-28.0, 28.0)
            gy = rng.uniform(-28.0, 28.0)
            canvas = np.clip(bg_val + gx * (xx - 0.5) + gy * (yy - 0.5), 0.0, 255.0).astype(np.uint8)

        cx = int(hi_sz * rng.uniform(0.38, 0.62))
        cy = int(hi_sz * rng.uniform(0.38, 0.62))
        rad = int(hi_sz * rng.uniform(0.22, 0.42))
        thk = max(2, int(hi_sz * rng.uniform(0.035, 0.09)))

        if kind.startswith("letter_"):
            ch = kind.split("_", 1)[1]
            scale = rng.uniform(1.8, 3.3)
            l_thk = max(3, int(rng.uniform(4, 10)))
            (tw, th_t), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, scale, l_thk)
            tx = cx - tw // 2
            ty = cy + th_t // 2
            cv2.putText(canvas, ch, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, int(fg_val), l_thk, cv2.LINE_AA)
        elif kind == "triangle":
            ang0 = rng.uniform(0.0, math.tau)
            pts = np.array(
                [[int(cx + rad * math.cos(ang0 + i * math.tau / 3.0)), int(cy + rad * math.sin(ang0 + i * math.tau / 3.0))] for i in range(3)],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts], True, int(fg_val), thk, cv2.LINE_AA)
        elif kind in ("square", "diamond", "pentagon"):
            sides = 4 if kind in ("square", "diamond") else 5
            ang0 = (math.pi / 4.0 if kind == "square" else 0.0) + rng.uniform(-0.35, 0.35)
            pts = np.array(
                [[int(cx + rad * math.cos(ang0 + i * math.tau / sides)), int(cy + rad * math.sin(ang0 + i * math.tau / sides))] for i in range(sides)],
                dtype=np.int32,
            )
            if rng.random() < 0.35:
                cv2.fillPoly(canvas, [pts], int(fg_val), cv2.LINE_AA)
            else:
                cv2.polylines(canvas, [pts], True, int(fg_val), thk, cv2.LINE_AA)
        elif kind == "star":
            ang0 = rng.uniform(0.0, math.tau)
            pts_l = []
            for i in range(10):
                r_i = rad if i % 2 == 0 else int(rad * 0.45)
                a_i = ang0 + i * math.pi / 5.0
                pts_l.append([int(cx + r_i * math.cos(a_i)), int(cy + r_i * math.sin(a_i))])
            cv2.polylines(canvas, [np.array(pts_l, dtype=np.int32)], True, int(fg_val), thk, cv2.LINE_AA)
        elif kind == "cross":
            cv2.line(canvas, (cx - rad, cy), (cx + rad, cy), int(fg_val), thk * 2, cv2.LINE_AA)
            cv2.line(canvas, (cx, cy - rad), (cx, cy + rad), int(fg_val), thk * 2, cv2.LINE_AA)
        elif kind == "rect_grid":
            step = rng.randint(18, 28)
            for g in range(12, hi_sz - 12, step):
                cv2.line(canvas, (g, 12), (g, hi_sz - 12), int(fg_val), max(2, thk // 2))
                cv2.line(canvas, (12, g), (hi_sz - 12, g), int(fg_val), max(2, thk // 2))
        elif kind == "stripes":
            step = rng.randint(16, 28)
            for s_y in range(-hi_sz, hi_sz * 2, step):
                cv2.line(canvas, (0, s_y), (hi_sz, s_y + rng.randint(-40, 40)), int(fg_val), max(3, thk))
        elif kind == "double_ring":
            cv2.circle(canvas, (cx, cy), rad, int(fg_val), thk, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), max(8, int(rad * 0.55)), int(fg_val), thk, cv2.LINE_AA)
        elif kind == "empty_circle":
            cv2.circle(canvas, (cx, cy), rad, int(fg_val), thk, cv2.LINE_AA)
        elif kind == "x_eyes":
            cv2.circle(canvas, (cx, cy), rad, int(fg_val), thk, cv2.LINE_AA)
            ex_off = int(rad * 0.36)
            ey = cy - int(rad * 0.2)
            es = max(5, int(rad * 0.16))
            for ex in (cx - ex_off, cx + ex_off):
                cv2.line(canvas, (ex - es, ey - es), (ex + es, ey + es), int(fg_val), max(2, thk - 1), cv2.LINE_AA)
                cv2.line(canvas, (ex - es, ey + es), (ex + es, ey - es), int(fg_val), max(2, thk - 1), cv2.LINE_AA)
        elif kind == "one_eye":
            cv2.circle(canvas, (cx, cy), rad, int(fg_val), thk, cv2.LINE_AA)
            cv2.circle(canvas, (cx + rng.randint(-10, 10), cy - int(rad * 0.2)), max(4, int(rad * 0.16)), int(fg_val), -1, cv2.LINE_AA)
        elif kind == "tape_strip":
            ang = rng.uniform(0.0, math.pi)
            dx = int(math.cos(ang) * rad * 1.4)
            dy = int(math.sin(ang) * rad * 1.4)
            cv2.line(canvas, (cx - dx, cy - dy), (cx + dx, cy + dy), int(fg_val), max(8, thk * 3), cv2.LINE_AA)
        elif kind == "scribble":
            pts_s = np.array([[rng.randint(14, hi_sz - 14), rng.randint(14, hi_sz - 14)] for _ in range(rng.randint(5, 9))], dtype=np.int32)
            cv2.polylines(canvas, [pts_s], False, int(fg_val), max(2, thk), cv2.LINE_AA)
        elif kind == "multi_dots":
            for _ in range(rng.randint(4, 11)):
                cv2.circle(canvas, (rng.randint(16, hi_sz - 16), rng.randint(16, hi_sz - 16)), rng.randint(4, 11), int(fg_val), -1, cv2.LINE_AA)
        elif kind == "partial_arc":
            cv2.ellipse(canvas, (cx, cy), (rad, rad), rng.uniform(0, 360), 0, rng.randint(95, 240), int(fg_val), thk, cv2.LINE_AA)
        elif kind == "edge_corner":
            split_x = rng.randint(32, hi_sz - 32)
            split_y = rng.randint(32, hi_sz - 32)
            canvas[:split_y, :split_x] = int(fg_val)
        elif kind == "gaussian_blobs":
            for _ in range(rng.randint(3, 6)):
                bx, by = rng.randint(20, hi_sz - 20), rng.randint(20, hi_sz - 20)
                cv2.circle(canvas, (bx, by), rng.randint(10, 26), int(fg_val), -1)
            canvas = cv2.GaussianBlur(canvas, (15, 15), 4.0)
        elif kind in ("cognitive_rings", "cognitive_rings_4"):
            n_rings = 4 if kind == "cognitive_rings_4" else 5
            # Realistic grayscale luminance values for RCJ cognitive ring colors (R, Y, G, B, Black)
            ring_grays = [32, 76, 128, 175, 222]
            for ri in range(n_rings):
                r_i = max(4, int(rad * (1.0 - ri * (0.22 if n_rings == 4 else 0.18))))
                col_i = rng.choice(ring_grays)
                cv2.circle(canvas, (cx, cy), r_i, int(col_i), -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), r_i, 25, 2, cv2.LINE_AA)
        else:  # salt_pepper
            mask_sp = np_rng.random((hi_sz, hi_sz))
            canvas[mask_sp < 0.08] = int(fg_val)
            canvas[mask_sp > 0.92] = int(bg_val)

        # Random rotation around patch center
        rot_deg = rng.uniform(-180.0, 180.0)
        M = cv2.getRotationMatrix2D((hi_sz * 0.5, hi_sz * 0.5), rot_deg, rng.uniform(0.85, 1.15))
        canvas = cv2.warpAffine(
            canvas, M, (hi_sz, hi_sz),
            borderMode=cv2.BORDER_CONSTANT if use_white_rim else cv2.BORDER_REPLICATE,
            borderValue=255,
        )

        # Realistic camera blur + resize + sensor noise
        if rng.random() < blur_prob:
            k = rng.choice((3, 5))
            canvas = cv2.GaussianBlur(canvas, (k, k), rng.uniform(0.5, 1.4))
        patch = cv2.resize(canvas, (sz, sz), interpolation=cv2.INTER_AREA)
        sigma = rng.uniform(0.5, max(1.0, float(noise_max)))
        noise = np_rng.normal(0.0, sigma, patch.shape).astype(np.float32)
        patch = np.clip(patch.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
        if use_white_rim:
            # Keep pure white rim outside the circular ROI region so CNN can't overfit on white borders
            yy_s, xx_s = np.mgrid[0:sz, 0:sz].astype(np.float32)
            r_s = np.sqrt((xx_s - (sz - 1) * 0.5) ** 2 + (yy_s - (sz - 1) * 0.5) ** 2)
            patch[r_s > sz * 0.47] = 255

        if int(patch.max()) - int(patch.min()) >= 10:
            return patch, kind
    return patch, kind


def generate_grayscale_fakes_into_dataset(
    out_dir: Path,
    count: int,
    size: int = 32,
    seed: int = 12345,
    label: str = "unknown",
) -> dict[str, Any]:
    """Directly generate N grayscale (32x32 or 64x64) invalid-geometry fake PNGs into a dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cls_dir = out_dir / label
    cls_dir.mkdir(parents=True, exist_ok=True)

    meta_file = out_dir / "metadata.jsonl"
    existing_lines: list[str] = []
    if meta_file.exists():
        existing_lines = [ln for ln in meta_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    start_idx = len(existing_lines)
    rng = random.Random(int(seed))
    new_lines: list[str] = []
    for i in range(int(count)):
        patch, kind = generate_grayscale_fake_patch(size, rng)
        fname = f"gray_fake_{start_idx + i:05d}.png"
        rel_file = f"{label}/{fname}"
        cv2.imwrite(str(out_dir / rel_file), patch)
        new_lines.append(
            json.dumps({
                "file": rel_file,
                "label": label,
                "victim_id": f"gray_fake_{start_idx + i:05d}",
                "type": "synthetic_gray_fake",
                "subtype": kind,
                "size": int(size),
            })
        )

    all_lines = existing_lines + new_lines
    meta_file.write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    return {
        "added": int(count),
        "total": len(all_lines),
        "size": int(size),
        "label": label,
        "out_dir": str(out_dir),
    }


def generate_synthetic_2d_smiley_patch(
    subtype: str,
    size: int,
    rng: random.Random,
    smiley_var: Any = None,
    perspective_max_deg: float = 28.0,
    noise_max: float = 10.0,
    blur_prob: float = 0.60,
    jpeg_min: int = 55,
    bw_mode: bool = False,
    white_outside: bool = True,
    rim_pad_min: float = 1.01,
    rim_pad_max: float = 1.05,
    gain_min: float = 0.78,
    gain_max: float = 1.18,
) -> np.ndarray:
    """Render a realistic 32x32/64x64 grayscale (or Otsu BW) smiley patch without 3D/ROI."""
    sz = max(16, int(size))
    hi = 128
    np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))

    for _attempt in range(8):
        v = _build_synthetic_victim(
            0, 0, 0, "north", subtype, 0.30, 0.15, rng, smiley_var=smiley_var
        )
        rgba = generate_victim_pbr(v, size=hi).albedo
        bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        gray_fg = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Hug the smiley's actual outer stroke edge so there is NO white outer ring halo
        sw_px = max(2.0, float(v.style.stroke_width) * (hi / 128.0))
        r_disc = hi * 0.38 + sw_px * 0.40
        yy_m, xx_m = np.mgrid[0:hi, 0:hi].astype(np.float32)
        dist_c = np.sqrt((xx_m - (hi * 0.5)) ** 2 + (yy_m - (hi * 0.5)) ** 2)
        alpha_circ = np.clip((r_disc + 0.8 - dist_c) / 1.6, 0.0, 1.0)
        alpha = (rgba[:, :, 3].astype(np.float32) / 255.0) * alpha_circ

        # 2D perspective tilt (warps smiley disc cleanly before ROI tight-crop)
        src_pts = np.float32([[0, 0], [hi - 1, 0], [hi - 1, hi - 1], [0, hi - 1]])
        tilt = max(0.0, min(0.22, perspective_max_deg / 130.0))
        j = hi * tilt
        pad0 = hi * 0.08
        dst_pts = np.float32([
            [pad0 + rng.uniform(-j, j), pad0 + rng.uniform(-j, j)],
            [hi - 1 - pad0 + rng.uniform(-j, j), pad0 + rng.uniform(-j, j)],
            [hi - 1 - pad0 + rng.uniform(-j, j), hi - 1 - pad0 + rng.uniform(-j, j)],
            [pad0 + rng.uniform(-j, j), hi - 1 - pad0 + rng.uniform(-j, j)],
        ])
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped_fg = cv2.warpPerspective(gray_fg, M, (hi, hi), borderMode=cv2.BORDER_CONSTANT, borderValue=245.0)
        warped_alpha = cv2.warpPerspective(alpha, M, (hi, hi), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        # Global brightness / contrast jitter on the smiley disc itself
        gain = rng.uniform(min(gain_min, gain_max), max(gain_min, gain_max))
        bias = rng.uniform(-14.0, 14.0)
        warped_fg_j = np.clip(warped_fg * gain + bias, 0.0, 255.0)
        outer_val = 255.0 if white_outside else rng.uniform(205.0, 245.0)
        comp = warped_fg_j * warped_alpha + outer_val * (1.0 - warped_alpha)

        # Scale biggest axis to the rim (matching ROI crop behavior)
        ys_nz, xs_nz = np.where(warped_alpha > 0.25)
        crop_alpha = warped_alpha
        if len(xs_nz) > 0 and len(ys_nz) > 0:
            x0, x1 = int(xs_nz.min()), int(xs_nz.max()) + 1
            y0, y1 = int(ys_nz.min()), int(ys_nz.max()) + 1
            bw, bh = x1 - x0, y1 - y0
            pad_f = rng.uniform(min(rim_pad_min, rim_pad_max), max(rim_pad_min, rim_pad_max))
            side = max(16, int(round(max(bw, bh) * pad_f)))
            cx_b, cy_b = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            rx0 = int(round(cx_b - side * 0.5))
            ry0 = int(round(cy_b - side * 0.5))
            rx1 = rx0 + side
            ry1 = ry0 + side
            pad_l = max(0, -rx0)
            pad_t = max(0, -ry0)
            pad_r = max(0, rx1 - hi)
            pad_b = max(0, ry1 - hi)
            if pad_l or pad_t or pad_r or pad_b:
                comp_p = cv2.copyMakeBorder(
                    comp.astype(np.uint8), pad_t, pad_b, pad_l, pad_r,
                    cv2.BORDER_CONSTANT, value=255,
                )
                alpha_p = cv2.copyMakeBorder(
                    warped_alpha, pad_t, pad_b, pad_l, pad_r,
                    cv2.BORDER_CONSTANT, value=0.0,
                )
                comp = comp_p[ry0 + pad_t : ry1 + pad_t, rx0 + pad_l : rx1 + pad_l].astype(np.float32)
                crop_alpha = alpha_p[ry0 + pad_t : ry1 + pad_t, rx0 + pad_l : rx1 + pad_l]
            else:
                comp = comp[ry0:ry1, rx0:rx1]
                crop_alpha = warped_alpha[ry0:ry1, rx0:rx1]

        warped = np.clip(comp, 0.0, 255.0).astype(np.uint8)

        if rng.random() < blur_prob:
            k = rng.choice((3, 5))
            warped = cv2.GaussianBlur(warped, (k, k), rng.uniform(0.4, 1.3))

        if jpeg_min < 98 and rng.random() < 0.45:
            q = rng.randint(max(30, int(jpeg_min)), 96)
            ok, enc = cv2.imencode(".jpg", warped, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
                if dec is not None:
                    warped = dec

        patch = cv2.resize(warped, (sz, sz), interpolation=cv2.INTER_AREA)
        alpha_sz = cv2.resize(crop_alpha, (sz, sz), interpolation=cv2.INTER_AREA)
        sigma = rng.uniform(0.5, max(1.0, float(noise_max)))
        patch = np.clip(patch.astype(np.float32) + np_rng.normal(0.0, sigma, patch.shape), 0.0, 255.0).astype(np.uint8)
        if white_outside:
            # Keep everything outside the smiley disc pure white (255)
            patch[alpha_sz < 0.15] = 255
        if bw_mode:
            _, patch = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        if int(patch.max()) - int(patch.min()) >= 10:
            return patch
    return patch


def generate_synthetic_2d_cognitive_patch(
    size: int,
    rng: random.Random,
    perspective_max_deg: float = 28.0,
    noise_max: float = 10.0,
    blur_prob: float = 0.60,
    jpeg_min: int = 55,
    bw_mode: bool = False,
    white_outside: bool = True,
    rim_pad_min: float = 1.01,
    rim_pad_max: float = 1.05,
    gain_min: float = 0.78,
    gain_max: float = 1.18,
    combo_idx: int | None = None,
) -> tuple[np.ndarray, int]:
    """Render a 5cm cognitive target (1-5 random B/G/Bu/Y/R rings) with white exterior & rim scaling."""
    sz = max(16, int(size))
    hi = 128
    np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))
    # RCJ 2027 5 colors: black, green, blue, yellow, red
    cog_colors_bgr = [
        (33, 33, 33),      # black #212121
        (60, 142, 56),     # green #388e3c
        (210, 118, 25),    # blue  #1976d2
        (45, 192, 251),    # yellow #fbc02d
        (47, 47, 211),     # red   #d32f2f
    ]

    for _attempt in range(8):
        if combo_idx is not None:
            # Deterministic/even coverage of 1-ring solid colors, 2-ring, 3-ring, 4-ring, and 5-ring combos
            n_rings = (combo_idx % 5) + 1
            if n_rings == 1:
                chosen_cols = [cog_colors_bgr[(combo_idx // 5) % len(cog_colors_bgr)]]
            else:
                chosen_cols = [rng.choice(cog_colors_bgr) for _ in range(n_rings)]
        else:
            n_rings = rng.randint(1, 5)
            chosen_cols = [rng.choice(cog_colors_bgr) for _ in range(n_rings)]
        bgr = np.full((hi, hi, 3), 245, dtype=np.uint8)
        cx, cy = hi // 2, hi // 2
        max_r = int(hi * 0.43)
        step = max_r / max(n_rings, 1)
        for ri, col_bgr in enumerate(chosen_cols):
            r_i = max(4, int(round(max_r - ri * step)))
            cv2.circle(bgr, (cx, cy), r_i, col_bgr, -1, cv2.LINE_AA)

        gray_fg = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        yy_m, xx_m = np.mgrid[0:hi, 0:hi].astype(np.float32)
        dist_c = np.sqrt((xx_m - (hi * 0.5)) ** 2 + (yy_m - (hi * 0.5)) ** 2)
        alpha = np.clip((max_r + 1.0 - dist_c) / 1.6, 0.0, 1.0)

        src_pts = np.float32([[0, 0], [hi - 1, 0], [hi - 1, hi - 1], [0, hi - 1]])
        tilt = max(0.0, min(0.22, perspective_max_deg / 130.0))
        j = hi * tilt
        pad0 = hi * 0.06
        dst_pts = np.float32([
            [pad0 + rng.uniform(-j, j), pad0 + rng.uniform(-j, j)],
            [hi - 1 - pad0 + rng.uniform(-j, j), pad0 + rng.uniform(-j, j)],
            [hi - 1 - pad0 + rng.uniform(-j, j), hi - 1 - pad0 + rng.uniform(-j, j)],
            [pad0 + rng.uniform(-j, j), hi - 1 - pad0 + rng.uniform(-j, j)],
        ])
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped_fg = cv2.warpPerspective(gray_fg, M, (hi, hi), borderMode=cv2.BORDER_CONSTANT, borderValue=245.0)
        warped_alpha = cv2.warpPerspective(alpha, M, (hi, hi), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        gain = rng.uniform(min(gain_min, gain_max), max(gain_min, gain_max))
        bias = rng.uniform(-14.0, 14.0)
        warped_fg_j = np.clip(warped_fg * gain + bias, 0.0, 255.0)
        outer_val = 255.0 if white_outside else rng.uniform(205.0, 245.0)
        comp = warped_fg_j * warped_alpha + outer_val * (1.0 - warped_alpha)

        ys_nz, xs_nz = np.where(warped_alpha > 0.25)
        crop_alpha = warped_alpha
        if len(xs_nz) > 0 and len(ys_nz) > 0:
            x0, x1 = int(xs_nz.min()), int(xs_nz.max()) + 1
            y0, y1 = int(ys_nz.min()), int(ys_nz.max()) + 1
            bw, bh = x1 - x0, y1 - y0
            pad_f = rng.uniform(min(rim_pad_min, rim_pad_max), max(rim_pad_min, rim_pad_max))
            side = max(16, int(round(max(bw, bh) * pad_f)))
            cx_b, cy_b = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            rx0, ry0 = int(round(cx_b - side * 0.5)), int(round(cy_b - side * 0.5))
            rx1, ry1 = rx0 + side, ry0 + side
            pad_l, pad_t = max(0, -rx0), max(0, -ry0)
            pad_r, pad_b = max(0, rx1 - hi), max(0, ry1 - hi)
            if pad_l or pad_t or pad_r or pad_b:
                comp_p = cv2.copyMakeBorder(comp.astype(np.uint8), pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=255)
                alpha_p = cv2.copyMakeBorder(warped_alpha, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0.0)
                comp = comp_p[ry0 + pad_t : ry1 + pad_t, rx0 + pad_l : rx1 + pad_l].astype(np.float32)
                crop_alpha = alpha_p[ry0 + pad_t : ry1 + pad_t, rx0 + pad_l : rx1 + pad_l]
            else:
                comp = comp[ry0:ry1, rx0:rx1]
                crop_alpha = warped_alpha[ry0:ry1, rx0:rx1]

        warped = np.clip(comp, 0.0, 255.0).astype(np.uint8)
        if rng.random() < blur_prob:
            k = rng.choice((3, 5))
            warped = cv2.GaussianBlur(warped, (k, k), rng.uniform(0.4, 1.3))
        if jpeg_min < 98 and rng.random() < 0.45:
            q = rng.randint(max(30, int(jpeg_min)), 96)
            ok, enc = cv2.imencode(".jpg", warped, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
                if dec is not None:
                    warped = dec
        patch = cv2.resize(warped, (sz, sz), interpolation=cv2.INTER_AREA)
        alpha_sz = cv2.resize(crop_alpha, (sz, sz), interpolation=cv2.INTER_AREA)
        sigma = rng.uniform(0.5, max(1.0, float(noise_max)))
        patch = np.clip(patch.astype(np.float32) + np_rng.normal(0.0, sigma, patch.shape), 0.0, 255.0).astype(np.uint8)
        if white_outside:
            patch[alpha_sz < 0.15] = 255
        if bw_mode:
            _, patch = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        if int(patch.max()) - int(patch.min()) >= 10:
            return patch, n_rings
    return patch, n_rings


def iter_generate_fast_2d_dataset(
    out_dir: Path,
    num_samples: int,
    size: int = 32,
    seed: int = 123,
    class_preset_idx: int = 0,
    smiley_var: Any = None,
    group_unknown: bool = True,
    bw_mode: bool = False,
    perspective_max_deg: float = 28.0,
    noise_max: float = 10.0,
    append: bool = False,
    white_outside: bool = True,
    fake_white_ratio: float = 0.50,
    rim_pad_min: float = 1.01,
    rim_pad_max: float = 1.05,
    blur_prob: float = 0.60,
    jpeg_min: int = 55,
    gain_min: float = 0.78,
    gain_max: float = 1.18,
):
    """Incrementally generate a Fast 2D 32x32/64x64 dataset, yielding progress tuples."""
    import shutil

    if not append and out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_file = out_dir / "metadata.jsonl"
    existing_lines: list[str] = []
    if append and meta_file.exists():
        existing_lines = [ln for ln in meta_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    if 0 <= class_preset_idx < len(SYNTH_CLASS_PRESETS):
        pool = list(SYNTH_CLASS_PRESETS[class_preset_idx][1])
    else:
        pool = ["happy", "sad", "neutral", "__random_unknown__"]

    rng = random.Random(int(seed))
    start_idx = len(existing_lines)
    new_lines: list[str] = []
    images: list[np.ndarray] = []
    labels: list[str] = []
    cog_idx = 0

    for i in range(int(num_samples)):
        sub = pool[i % len(pool)]
        if sub == "__cognitive__":
            patch, n_rings = generate_synthetic_2d_cognitive_patch(
                size=size,
                rng=rng,
                perspective_max_deg=perspective_max_deg,
                noise_max=noise_max,
                blur_prob=blur_prob,
                jpeg_min=jpeg_min,
                bw_mode=bw_mode,
                white_outside=white_outside,
                rim_pad_min=rim_pad_min,
                rim_pad_max=rim_pad_max,
                gain_min=gain_min,
                gain_max=gain_max,
                combo_idx=cog_idx,
            )
            cog_idx += 1
            lbl = "cognitive"
            kind = f"cognitive_{n_rings}rings"
            src_type = "synthetic_2d_cognitive"
        elif sub == "__random_unknown__" or sub.startswith("fake"):
            patch, kind = generate_grayscale_fake_patch(
                size, rng, white_bg_prob=fake_white_ratio, noise_max=noise_max, blur_prob=blur_prob
            )
            if bw_mode:
                _, patch = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            lbl = "unknown" if group_unknown else (kind if kind.startswith("fake_") else f"fake_{kind}")
            src_type = "synthetic_gray_fake"
        else:
            patch = generate_synthetic_2d_smiley_patch(
                sub,
                size=size,
                rng=rng,
                smiley_var=smiley_var,
                perspective_max_deg=perspective_max_deg,
                noise_max=noise_max,
                blur_prob=blur_prob,
                jpeg_min=jpeg_min,
                bw_mode=bw_mode,
                white_outside=white_outside,
                rim_pad_min=rim_pad_min,
                rim_pad_max=rim_pad_max,
                gain_min=gain_min,
                gain_max=gain_max,
            )
            lbl = sub
            kind = sub
            src_type = "synthetic_2d_smiley"

        cls_dir = out_dir / lbl
        cls_dir.mkdir(parents=True, exist_ok=True)
        rel_file = f"{lbl}/fast2d_{start_idx + i:05d}.png"
        cv2.imwrite(str(out_dir / rel_file), patch)
        images.append(patch)
        labels.append(lbl)
        new_lines.append(
            json.dumps({
                "file": rel_file,
                "label": lbl,
                "victim_id": f"fast2d_{start_idx + i:05d}",
                "type": src_type,
                "subtype": kind,
                "size": int(size),
            })
        )
        yield (i + 1, int(num_samples), i + 1, 0, 0, None)

    all_lines = existing_lines + new_lines
    meta_file.write_text("\n".join(all_lines) + "\n", encoding="utf-8")
    if images and not append:
        np.savez_compressed(
            out_dir / "dataset.npz",
            images=np.stack(images, axis=0),
            labels=np.array(labels),
        )
    final_res = {
        "added": int(num_samples),
        "total": len(all_lines),
        "size": int(size),
        "classes": sorted(set(labels)),
        "out_dir": str(out_dir),
    }
    yield (int(num_samples), int(num_samples), int(num_samples), 0, 0, final_res)


def generate_fast_2d_dataset(
    out_dir: Path,
    num_samples: int,
    size: int = 32,
    seed: int = 123,
    class_preset_idx: int = 0,
    smiley_var: Any = None,
    group_unknown: bool = True,
    bw_mode: bool = False,
    perspective_max_deg: float = 28.0,
    noise_max: float = 10.0,
    append: bool = False,
    white_outside: bool = True,
    fake_white_ratio: float = 0.50,
    rim_pad_min: float = 1.01,
    rim_pad_max: float = 1.05,
    blur_prob: float = 0.60,
    jpeg_min: int = 55,
    gain_min: float = 0.78,
    gain_max: float = 1.18,
) -> dict[str, Any]:
    """Generate a full labeled 32x32/64x64 dataset directly in 2D without 3D rendering or ROI."""
    final_res: dict[str, Any] = {}
    for _done, _tot, _gt, _fp, _miss, res in iter_generate_fast_2d_dataset(
        out_dir=out_dir,
        num_samples=num_samples,
        size=size,
        seed=seed,
        class_preset_idx=class_preset_idx,
        smiley_var=smiley_var,
        group_unknown=group_unknown,
        bw_mode=bw_mode,
        perspective_max_deg=perspective_max_deg,
        noise_max=noise_max,
        append=append,
        white_outside=white_outside,
        fake_white_ratio=fake_white_ratio,
        rim_pad_min=rim_pad_min,
        rim_pad_max=rim_pad_max,
        blur_prob=blur_prob,
        jpeg_min=jpeg_min,
        gain_min=gain_min,
        gain_max=gain_max,
    ):
        if res is not None:
            final_res = res
    return final_res
