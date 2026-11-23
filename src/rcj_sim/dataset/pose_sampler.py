"""Physically-constrained victim pose sampling and synthetic victim style generation."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
import random
from typing import Any

import numpy as np

from ..core.maze_generator import _COGNITIVE_RING_PRESETS, _random_high_contrast_pair
from ..core.maze_schema import MazeData, SmileyStyle, VictimSpec
from ..render.pbr_renderer import GPUDrawItem, LightingSettings, PBRRenderer
from ..render.textures import generate_victim_pbr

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

_DARK_COLORS = ("#0a0a0a", "#1a1a1a", "#262626", "#383838", "#4a4a4a")
_VIBRANT_COLORS = ("#0d47a1", "#b71c1c", "#1b5e20", "#e65100", "#4a148c", "#006064", "#880e4f", "#1565c0", "#c62828")
_PASTEL_COLORS = ("#6e6e6e", "#8a8a8a", "#7c98b3", "#b08a7a", "#7fa68a", "#9e8bb8")
_LIGHT_BG = ("#f5f5f5", "#ffffff", "#eceff1", "#fafafa")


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


def victim_label(v: VictimSpec, group_unknown: bool = False) -> str:
    if v.subtype.startswith("fake"):
        return "unknown" if group_unknown else v.subtype
    if v.type == "cognitive":
        return "cognitive" if group_unknown else f"cognitive_{v.subtype}"
    return v.subtype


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
