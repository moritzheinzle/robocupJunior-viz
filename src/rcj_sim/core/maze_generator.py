"""Procedural RCJMaze 2027.1 (.rcjmaze.json) generator and exporter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random

from .maze_rules import SPEED_BUMP_MAX_MM
from .maze_schema import CardinalDir, MazeData, TileSpec

_DIR_TO_CARD = {"north": "N", "east": "E", "south": "S", "west": "W"}
_DELTAS = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
_OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


def _rel_luminance(rgb: tuple[int, int, int]) -> float:
    def ch(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
    return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])


def _random_high_contrast_pair(rng: random.Random) -> tuple[str, str]:
    """Sample any two colors (stroke, background) with WCAG contrast >= 4.5."""
    for _ in range(40):
        c1 = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        c2 = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        l1, l2 = _rel_luminance(c1), _rel_luminance(c2)
        ratio = (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)
        if ratio >= 4.8:
            return f"#{c1[0]:02x}{c1[1]:02x}{c1[2]:02x}", f"#{c2[0]:02x}{c2[1]:02x}{c2[2]:02x}"
    return "#111111", "#f5f5f5"


# Valid 5-ring combinations for each Cognitive Victim state (black=-2, red=-1, yellow=0, green=+1, blue=+2)
_COGNITIVE_RING_PRESETS = {
    "harmed": [
        ["blue", "green", "yellow", "red", "yellow"],      # +2
        ["green", "green", "blue", "red", "red"],          # +2
        ["blue", "blue", "black", "green", "red"],         # +2
    ],
    "stable": [
        ["green", "yellow", "blue", "red", "red"],         # +1
        ["blue", "red", "yellow", "green", "red"],         # +1
        ["green", "green", "red", "yellow", "yellow"],     # +1
    ],
    "unharmed": [
        ["yellow", "blue", "red", "black", "green"],       # 0
        ["red", "green", "yellow", "blue", "black"],       # 0
        ["yellow", "yellow", "green", "red", "yellow"],    # 0
    ],
    "fake": [
        ["blue", "yellow", "black", "black", "black"],     # -4
        ["blue", "blue", "green", "yellow", "yellow"],     # +5
        ["red", "red", "black", "yellow", "red"],          # -5
    ],
}


@dataclass
class GeneratorConfig:
    # Grid & Physical Dimensions
    width: int = 6
    height: int = 6
    seed: int = 42
    tile_size_mm: int = 280
    wall_height_mm: int = 125
    wall_thickness_mm: int = 20
    ceiling_clearance_mm: int = 250

    # Topology & Multi-Floor (2nd Layer Overpass)
    loop_ratio: float = 0.25
    corridor_straightness: float = 0.55
    room_openness: float = 0.0
    void_cutouts: int = 0
    include_upper_floor: bool = False
    upper_floor_width: int = 3
    upper_floor_height: int = 3
    upper_floor_elevation_mm: int = 260
    upper_floor_offset_x: int = 2
    upper_floor_offset_y: int = 1
    ramp_length_tiles: int = 1
    ramp_speed_bump: bool = False
    use_stairs: bool = False

    # Special Tiles, Hazards & Obstacles
    silver_count: int = 1
    blue_count: int = 1
    black_count: int = 1
    hazard_zone_size: int = 2
    debris_count: int = 1
    speed_bump_count: int = 1
    obstacle_count: int = 1

    # Victims: Counts & Variance (uncapped)
    smiley_harmed: int = 2
    smiley_stable: int = 2
    smiley_unharmed: int = 2
    cog_harmed: int = 2
    cog_stable: int = 2
    cog_unharmed: int = 2
    fake_decoys: int = 1
    multiple_victims_per_wall: bool = True
    smiley_diameter_mm: int = 40
    cog_diameter_mm: int = 50
    smiley_stroke_width: float = 5.0
    victim_protrusion_mm: float = 1.0
    rotation_max_deg: float = 15.0
    wall_pos_x_min: float = 0.25
    wall_pos_x_max: float = 0.75
    wall_pos_y_min: float = 0.72
    wall_pos_y_max: float = 0.84
    allow_color_variance: bool = True


_MAX_RAMP_DEG = 25.0  # rulebook Sec. 4.4.4 (outside the Hazard Zone)


def _upper_layout(cfg: GeneratorConfig, w: int, h: int) -> tuple[int, int, int, int, int, int, int]:
    """Upper-floor placement ``(uw, uh, ramp_len, elevation_mm, ox, oy, from_x)``.

    The ramp is lengthened (up to 3 tiles) until its incline is at most 25 deg; if even that is too steep the
    floor elevation is lowered to the steepest allowed height.
    """
    uw = max(2, min(8, int(cfg.upper_floor_width)))
    uh = max(2, min(8, int(cfg.upper_floor_height)))
    elev_mm = max(200, min(350, int(cfg.upper_floor_elevation_mm)))
    tan_max = math.tan(math.radians(_MAX_RAMP_DEG))
    r_len = max(1, min(3, int(cfg.ramp_length_tiles)))
    need = math.ceil(elev_mm / (tan_max * cfg.tile_size_mm) - 1e-9)
    r_len = max(r_len, min(3, need))
    elev_mm = min(elev_mm, int(tan_max * r_len * cfg.tile_size_mm))
    ox = max(r_len + 1, min(max(r_len + 1, w - uw), int(cfg.upper_floor_offset_x)))
    oy = max(0, min(max(0, h - uh), int(cfg.upper_floor_offset_y)))
    from_x = min(w - 1, max(0, ox - r_len - 1))
    return uw, uh, r_len, elev_mm, ox, oy, from_x


def generate_rcjmaze_2027(cfg: GeneratorConfig) -> dict:
    """Generate a rulebook-compliant RCJMaze 2027.1.0 JSON dictionary."""
    rng = random.Random(cfg.seed)
    w = max(3, min(32, int(cfg.width)))
    h = max(3, min(32, int(cfg.height)))

    # 1. Optional void cutouts on outer corners (excluding (0, 0) start)
    void_cells: set[tuple[int, int]] = set()
    corner_pool = [(w - 1, h - 1), (w - 1, 0), (0, h - 1), (w - 2, h - 1), (w - 1, h - 2)]
    for c in corner_pool[: max(0, min(len(corner_pool), cfg.void_cutouts))]:
        if c != (0, 0) and 0 <= c[0] < w and 0 <= c[1] < h:
            void_cells.add(c)

    # 2. Carve spanning tree with corridor_straightness bias
    walls: dict[tuple[int, int], dict[str, bool]] = {
        (x, y): {"N": True, "E": True, "S": True, "W": True}
        for y in range(h)
        for x in range(w)
        if (x, y) not in void_cells
    }
    visited = {(0, 0)}
    stack: list[tuple[int, int, str | None]] = [(0, 0, None)]
    while stack:
        cx, cy, last_d = stack[-1]
        nbrs = []
        for d, (dx, dy) in _DELTAS.items():
            nx, ny = cx + dx, cy + dy
            if (nx, ny) in walls and (nx, ny) not in visited:
                nbrs.append((d, nx, ny))
        if not nbrs:
            stack.pop()
            continue

        # Straightness bias: prefer continuing in last_d if available
        straight = [n for n in nbrs if n[0] == last_d]
        if straight and rng.random() < cfg.corridor_straightness:
            d, nx, ny = straight[0]
        else:
            d, nx, ny = rng.choice(nbrs)

        walls[(cx, cy)][d] = False
        walls[(nx, ny)][_OPPOSITE[d]] = False
        visited.add((nx, ny))
        stack.append((nx, ny, d))

    # 3. Braid / remove some internal walls to create realistic loops
    if cfg.loop_ratio > 0.0:
        internal_edges: list[tuple[int, int, str]] = []
        for (x, y) in walls:
            if (x + 1, y) in walls and walls[(x, y)]["E"]:
                internal_edges.append((x, y, "E"))
            if (x, y + 1) in walls and walls[(x, y)]["S"]:
                internal_edges.append((x, y, "S"))
        rng.shuffle(internal_edges)
        to_open = int(len(internal_edges) * min(0.65, max(0.0, cfg.loop_ratio)))
        for x, y, d in internal_edges[:to_open]:
            dx, dy = _DELTAS[d]
            walls[(x, y)][d] = False
            walls[(x + dx, y + dy)][_OPPOSITE[d]] = False

    # 3b. Open 2x2 rooms / plazas if room_openness > 0
    if cfg.room_openness > 0.0 and w >= 4 and h >= 4:
        room_centers = [(x, y) for y in range(h - 1) for x in range(w - 1)]
        rng.shuffle(room_centers)
        n_rooms = int(len(room_centers) * min(0.45, cfg.room_openness) * 0.25)
        for rx, ry in room_centers[:n_rooms]:
            if all((rx + dx, ry + dy) in walls for dx in (0, 1) for dy in (0, 1)):
                walls[(rx, ry)]["E"] = False
                walls[(rx + 1, ry)]["W"] = False
                walls[(rx, ry)]["S"] = False
                walls[(rx, ry + 1)]["N"] = False
                walls[(rx + 1, ry)]["S"] = False
                walls[(rx + 1, ry + 1)]["N"] = False
                walls[(rx, ry + 1)]["E"] = False
                walls[(rx + 1, ry + 1)]["W"] = False

    # 4. Special floor tiles, Hazard Zone, Speed Bumps, Obstacles
    surfaces: dict[tuple[int, int], str] = {p: "standard" for p in walls}
    hazard: dict[tuple[int, int], bool] = {p: False for p in walls}
    debris: dict[tuple[int, int], bool] = {p: False for p in walls}
    speed_bumps: dict[tuple[int, int], dict] = {}
    obstacles_map: dict[tuple[int, int], list[dict]] = {}

    # Ground cells used by the ramp (portal + ramp footprint) keep their walls/surface: no specials, no victims.
    ramp_cells: set[tuple[int, int]] = set()
    if cfg.include_upper_floor:
        _, _, r_len0, _, _, oy0, fx0 = _upper_layout(cfg, w, h)
        ramp_cells = {(x, oy0) for x in range(fx0, fx0 + r_len0 + 1)}

    def connected_without(blocked: set[tuple[int, int]]) -> bool:
        """True when every open, non-blocked cell stays reachable from (0, 0) (void cells are not in ``walls``)."""
        seen = {(0, 0)}
        stack = [(0, 0)]
        while stack:
            cx, cy = stack.pop()
            for d, (dx, dy) in _DELTAS.items():
                nb = (cx + dx, cy + dy)
                if nb in walls and nb not in seen and nb not in blocked and not walls[(cx, cy)][d]:
                    seen.add(nb)
                    stack.append(nb)
        return len(seen) == len(walls) - len(blocked)

    candidates = [p for p in walls if p != (0, 0) and p not in ramp_cells]
    rng.shuffle(candidates)

    for _ in range(max(0, cfg.silver_count)):
        if candidates:
            surfaces[candidates.pop()] = "silver"
    for _ in range(max(0, cfg.blue_count)):
        if candidates:
            surfaces[candidates.pop()] = "blue"
    blacks: set[tuple[int, int]] = set()
    for _ in range(max(0, cfg.black_count)):
        dead_ends = [p for p in candidates if sum(1 for v in walls[p].values() if v) >= 3]
        # a black tile must never cut the maze (Sec. 4.2): only take one whose removal keeps the rest connected
        ok = [p for p in dead_ends + [q for q in candidates if q not in dead_ends] if connected_without(blacks | {p})]
        if not ok:
            break
        blk = ok[0]
        candidates.remove(blk)
        blacks.add(blk)
        surfaces[blk] = "black"

    # Enclosed Hazard Zone gated by a "red" entrance tile (Sec. 4.2.1)
    if cfg.hazard_zone_size > 0 and len(candidates) >= 2:
        hz_candidates = [p for p in candidates if surfaces[p] == "standard"]
        if hz_candidates:
            core = hz_candidates[0]
            open_nbrs = [
                (core[0] + _DELTAS[d][0], core[1] + _DELTAS[d][1])
                for d, is_w in walls[core].items()
                if not is_w
                and (core[0] + _DELTAS[d][0], core[1] + _DELTAS[d][1]) in walls
                and surfaces[(core[0] + _DELTAS[d][0], core[1] + _DELTAS[d][1])] == "standard"
                and (core[0] + _DELTAS[d][0], core[1] + _DELTAS[d][1]) not in ramp_cells
            ]
            if open_nbrs and open_nbrs[0] != (0, 0):
                gate = open_nbrs[0]
                surfaces[gate] = "red"
                hazard[gate] = True
                hazard[core] = True
                if core in candidates:
                    candidates.remove(core)
                if gate in candidates:
                    candidates.remove(gate)
                hz_tiles = [core]
                for d, (dx, dy) in _DELTAS.items():
                    if len(hz_tiles) >= cfg.hazard_zone_size:
                        break
                    nb = (core[0] + dx, core[1] + dy)
                    if nb in walls and nb != gate and nb != (0, 0) and surfaces[nb] == "standard" and nb not in ramp_cells:
                        walls[core][d] = False
                        walls[nb][_OPPOSITE[d]] = False
                        hazard[nb] = True
                        hz_tiles.append(nb)
                        if nb in candidates:
                            candidates.remove(nb)
                # every open edge between the zone and the rest of the maze passes through a red tile (Sec. 4.2.1)
                for hp in hz_tiles:
                    if any(
                        not walls[hp][d] and (hp[0] + dx, hp[1] + dy) in walls and not hazard[(hp[0] + dx, hp[1] + dy)]
                        for d, (dx, dy) in _DELTAS.items()
                    ):
                        surfaces[hp] = "red"
                for hp in [q for q in hz_tiles if surfaces[q] != "red"][: max(0, cfg.debris_count)]:
                    debris[hp] = True

    # Speed bumps & obstacles on remaining standard tiles
    std_pool = [p for p in candidates if surfaces[p] == "standard"]
    rng.shuffle(std_pool)
    for _ in range(max(0, cfg.speed_bump_count)):
        if not std_pool:
            break
        p = std_pool.pop()
        max_h = 18 if hazard[p] else 10
        speed_bumps[p] = {
            "height_mm": rng.randint(6, max_h),
            "orientation": "N-S" if not walls[p]["E"] or not walls[p]["W"] else "E-W",
        }
    for _ in range(max(0, cfg.obstacle_count)):
        if not std_pool:
            break
        p = std_pool.pop()
        shape = rng.choice(["cylinder", "box"])
        ob = {"shape": shape, "pos": {"x": 0.5, "y": 0.5}, "height_mm": 150}
        if shape == "cylinder":
            ob["radius_mm"] = rng.randint(28, 40)
        else:
            ob["width_mm"] = rng.randint(50, 70)
            ob["depth_mm"] = rng.randint(50, 70)
        obstacles_map[p] = [ob]

    # 5. Collect valid victim wall slots (Sec. 4.4.6.1: solid wall, not facing colored tile/obstacle/bump)
    valid_slots: list[tuple[int, int, str]] = []
    for (x, y) in walls:
        if (
            (x, y) in ramp_cells
            or surfaces[(x, y)] != "standard"
            or debris[(x, y)]
            or (x, y) in speed_bumps
            or (x, y) in obstacles_map
        ):
            continue
        for d, is_solid in walls[(x, y)].items():
            if is_solid:
                valid_slots.append((x, y, d))
    rng.shuffle(valid_slots)

    all_slots = list(valid_slots)
    victims_map: dict[tuple[int, int, str], list[dict]] = {}
    x_min = max(0.0, min(1.0, cfg.wall_pos_x_min))
    x_max = max(x_min, min(1.0, cfg.wall_pos_x_max))
    protr_mm = round(max(0.5, min(3.0, cfg.victim_protrusion_mm)), 2)

    def _diameter_mm(v: dict) -> float:
        return float(v["smiley"]["diameter_mm"] if "smiley" in v else v["cognitive"]["outer_diameter_mm"])

    def _stack_x(slot: tuple[int, int, str]) -> float:
        prev_x = victims_map[slot][0]["wall_pos"]["x"]
        return round(0.75 if prev_x < 0.5 else 0.25, 3)

    def _fits(slot: tuple[int, int, str], diameter_mm: float) -> bool:
        """True when a victim of ``diameter_mm`` at the stacking position does not overlap those already on the wall."""
        x = _stack_x(slot)
        return all(
            abs(x - v["wall_pos"]["x"]) * cfg.tile_size_mm >= (diameter_mm + _diameter_mm(v)) / 2 + 0.01
            for v in victims_map[slot]
        )

    def next_slot(diameter_mm: float) -> tuple[int, int, str] | None:
        if valid_slots:
            return valid_slots.pop()
        if cfg.multiple_victims_per_wall and all_slots:
            slot = rng.choice(all_slots)
            if _fits(slot, diameter_mm):
                return slot
            # the random wall is full: take the first wall with room, or place no further victim
            return next((s for s in all_slots if _fits(s, diameter_mm)), None)
        return None

    def next_wall_x(slot: tuple[int, int, str]) -> float:
        if not victims_map.get(slot):
            return round(rng.uniform(x_min, x_max), 3)
        return _stack_x(slot)

    def sample_y(diameter_mm: float) -> float:
        # Sec. 4.4.6.1: the whole victim stays >= 70 mm above the floor and below the wall top
        wh = max(1.0, float(cfg.wall_height_mm))
        legal_lo = math.ceil((70.0 + diameter_mm / 2) / wh * 1000) / 1000
        legal_hi = math.floor((wh - diameter_mm / 2) / wh * 1000) / 1000
        lo = max(legal_lo, max(0.0, min(1.0, cfg.wall_pos_y_min)))
        hi = min(legal_hi, min(1.0, cfg.wall_pos_y_max))
        if lo > hi:
            lo = hi = max(legal_lo, min(legal_hi, (lo + hi) / 2))
        return round(rng.uniform(lo, hi), 3)

    # Smileys per state
    smiley_specs = (
        [("harmed", 2)] * max(0, cfg.smiley_harmed)
        + [("stable", 1)] * max(0, cfg.smiley_stable)
        + [("unharmed", 0)] * max(0, cfg.smiley_unharmed)
    )
    rng.shuffle(smiley_specs)
    for i, (state, kit) in enumerate(smiley_specs):
        slot = next_slot(cfg.smiley_diameter_mm)
        if slot is None:
            break
        rot = rng.uniform(-cfg.rotation_max_deg, cfg.rotation_max_deg) if cfg.rotation_max_deg > 0 else 0.0
        if cfg.allow_color_variance:
            col, bg_col = _random_high_contrast_pair(rng)
            eye_sh = rng.choice(["circle", "oval", "arc", "dot"])
            sw = round(max(2.0, cfg.smiley_stroke_width + rng.uniform(-1.0, 1.0)), 1)
        else:
            col, bg_col, eye_sh, sw = "#222222", "#f7f7f7", "oval", round(cfg.smiley_stroke_width, 1)
        victims_map.setdefault(slot, []).append(
            {
                "id": f"v-smiley-{i + 1}",
                "category": "smiley",
                "state": state,
                "kit_requirement": kit,
                "wall_pos": {"x": next_wall_x(slot), "y": sample_y(cfg.smiley_diameter_mm)},
                "protrusion_mm": protr_mm,
                "smiley": {
                    "diameter_mm": int(cfg.smiley_diameter_mm),
                    "rotation_deg": round(rot % 360.0, 1),
                    "color": col,
                    "eye_shape": eye_sh,
                    "bg_color": bg_col,
                    "stroke_width": sw,
                },
            }
        )

    # Cognitive 5-ring victims per state
    cog_specs = (
        [("harmed", 2)] * max(0, cfg.cog_harmed)
        + [("stable", 1)] * max(0, cfg.cog_stable)
        + [("unharmed", 0)] * max(0, cfg.cog_unharmed)
    )
    rng.shuffle(cog_specs)
    for i, (state, kit) in enumerate(cog_specs):
        slot = next_slot(cfg.cog_diameter_mm)
        if slot is None:
            break
        rings = (
            list(rng.choice(_COGNITIVE_RING_PRESETS[state]))
            if cfg.allow_color_variance
            else list(_COGNITIVE_RING_PRESETS[state][0])
        )
        victims_map.setdefault(slot, []).append(
            {
                "id": f"v-cog-{i + 1}",
                "category": "cognitive",
                "state": state,
                "kit_requirement": kit,
                "wall_pos": {"x": next_wall_x(slot), "y": sample_y(cfg.cog_diameter_mm)},
                "protrusion_mm": protr_mm,
                "cognitive": {
                    "outer_diameter_mm": int(cfg.cog_diameter_mm),
                    "rings": rings,
                },
            }
        )

    # Improved Fake decoy targets (cognitive invalid sums, 4-ring, letters H/S/U, shapes & distractors)
    fake_kinds = [
        "cog_invalid", "cog_4ring",
        "fake_letter_H", "fake_letter_S", "fake_letter_U",
        "fake_triangle", "fake_square", "fake_diamond",
        "fake_empty", "fake_x_eyes", "fake_tape", "fake_scribble",
    ]
    for i in range(max(0, cfg.fake_decoys)):
        slot = next_slot(max(cfg.smiley_diameter_mm, cfg.cog_diameter_mm))
        if slot is None:
            break
        kind = rng.choice(fake_kinds)
        if kind in ("cog_invalid", "cog_4ring"):
            cg_obj: dict = {
                "outer_diameter_mm": int(cfg.cog_diameter_mm),
                "rings": list(rng.choice(_COGNITIVE_RING_PRESETS["fake"])),
            }
            if kind == "cog_4ring":
                cg_obj["fake_style"] = "fake_4ring"
            victims_map.setdefault(slot, []).append(
                {
                    "id": f"decoy-{i + 1}",
                    "category": "cognitive",
                    "state": "fake",
                    "kit_requirement": 0,
                    "wall_pos": {"x": next_wall_x(slot), "y": sample_y(cfg.cog_diameter_mm)},
                    "protrusion_mm": protr_mm,
                    "cognitive": cg_obj,
                }
            )
        else:
            f_col, f_bg = _random_high_contrast_pair(rng) if cfg.allow_color_variance else ("#111111", "#f7f7f7")
            victims_map.setdefault(slot, []).append(
                {
                    "id": f"decoy-{i + 1}",
                    "category": "smiley",
                    "state": "fake",
                    "kit_requirement": 0,
                    "wall_pos": {"x": next_wall_x(slot), "y": sample_y(cfg.smiley_diameter_mm)},
                    "protrusion_mm": protr_mm,
                    "smiley": {
                        "diameter_mm": int(cfg.smiley_diameter_mm),
                        "rotation_deg": round(rng.uniform(-25.0, 25.0) % 360.0, 1),
                        "color": f_col,
                        "bg_color": f_bg,
                        "stroke_width": round(rng.uniform(2.5, 5.2), 1),
                        "fake_style": kind,
                    },
                }
            )

    # 6. Build cells array
    cells = []
    for y in range(h):
        for x in range(w):
            if (x, y) in void_cells:
                cells.append({"x": x, "y": y, "type": "void"})
                continue
            cell_walls = {}
            for d in ("N", "E", "S", "W"):
                if walls[(x, y)][d]:
                    w_obj: dict = {"type": "solid"}
                    if (x, y, d) in victims_map:
                        w_obj["victims"] = victims_map[(x, y, d)]
                    cell_walls[d] = w_obj
                elif cfg.include_upper_floor and x == w - 1 and y == 0 and d == "E":
                    cell_walls[d] = {"type": "open"}
            c_obj: dict = {
                "x": x,
                "y": y,
                "type": "start" if (x, y) == (0, 0) else "normal",
                "surface": surfaces[(x, y)],
                "walls": cell_walls,
            }
            if hazard[(x, y)]:
                c_obj["hazard_zone"] = True
            if debris[(x, y)]:
                c_obj["debris"] = True
            if (x, y) in speed_bumps:
                c_obj["speed_bump"] = speed_bumps[(x, y)]
            if (x, y) in obstacles_map:
                c_obj["obstacles"] = obstacles_map[(x, y)]
            cells.append(c_obj)

    floors = [
        {
            "level": 0,
            "name": "Ground Floor",
            "elevation_mm": 0,
            "dimensions": {"width": w, "height": h},
            "cells": cells,
        }
    ]
    connections = []

    if cfg.include_upper_floor:
        uw, uh, r_len, elev_mm, ox, oy, from_x = _upper_layout(cfg, w, h)

        # Carve a connected maze on Floor 1 (uw x uh)
        u_walls: dict[tuple[int, int], dict[str, bool]] = {
            (ux, uy): {"N": True, "E": True, "S": True, "W": True}
            for uy in range(uh)
            for ux in range(uw)
        }
        u_vis = {(0, 0)}
        u_stk = [(0, 0)]
        while u_stk:
            ux, uy = u_stk[-1]
            unbrs = []
            for d, (dx, dy) in _DELTAS.items():
                nx, ny = ux + dx, uy + dy
                if (nx, ny) in u_walls and (nx, ny) not in u_vis:
                    unbrs.append((d, nx, ny))
            if not unbrs:
                u_stk.pop()
                continue
            d, nx, ny = rng.choice(unbrs)
            u_walls[(ux, uy)][d] = False
            u_walls[(nx, ny)][_OPPOSITE[d]] = False
            u_vis.add((nx, ny))
            u_stk.append((nx, ny))

        u_cells = []
        for uy in range(uh):
            for ux in range(uw):
                cw = {}
                for d in ("N", "E", "S", "W"):
                    if ux == 0 and uy == 0 and d == "W":
                        cw[d] = {"type": "open"}
                    elif u_walls[(ux, uy)][d]:
                        cw[d] = {"type": "solid"}
                u_cells.append({
                    "x": ux,
                    "y": uy,
                    "type": "normal",
                    "surface": "silver" if (ux == uw - 1 and uy == uh - 1) else "standard",
                    "walls": cw,
                })

        # Open Ground Floor portal cell at (ox - r_len - 1, oy) facing East toward ramp
        for c in cells:
            if c["x"] == from_x and c["y"] == oy:
                c.setdefault("walls", {})["E"] = {"type": "open"}

        incline = round(math.degrees(math.atan2(elev_mm, r_len * cfg.tile_size_mm)), 1)
        floors.append(
            {
                "level": 1,
                "name": "Upper Layer (Overpass)",
                "elevation_mm": elev_mm,
                "grid_offset": {"x": ox, "y": oy},
                "dimensions": {"width": uw, "height": uh},
                "cells": u_cells,
            }
        )
        conn_obj: dict = {
            "id": "conn-1",
            "type": "stairs" if cfg.use_stairs else "ramp",
            "incline_deg": incline,
            "hazard_zone": False,
            "surface": "standard",
            "from": {"floor": 0, "x": from_x, "y": oy, "exit_dir": "E"},
            "to": {"floor": 1, "x": 0, "y": 0, "entry_dir": "W"},
            "length_tiles": r_len,
        }
        if cfg.use_stairs:
            conn_obj["stairs_spec"] = {"step_count": 8, "step_height_mm": 18, "is_peak": False}
        if cfg.ramp_speed_bump and not cfg.use_stairs:
            conn_obj["speed_bump"] = {"height_mm": SPEED_BUMP_MAX_MM, "orientation": "N-S"}
        connections.append(conn_obj)

    orient = "E" if not walls[(0, 0)]["E"] else "S"
    return {
        "$schema": "https://robocupjunior.org/schemas/rcjmaze-2027-v1.json",
        "format_version": "2027.1.0",
        "metadata": {
            "id": f"rcj-2027-gen-{cfg.seed}",
            "name": f"Generated 2027 Maze ({w}x{h}, seed {cfg.seed})",
            "author": "RCJ Sim Generator",
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "rules_edition": "2027",
            "tile_size_mm": int(cfg.tile_size_mm),
            "wall_height_mm": int(cfg.wall_height_mm),
            "wall_thickness_mm": int(cfg.wall_thickness_mm),
            "ceiling_clearance_mm": int(cfg.ceiling_clearance_mm),
        },
        "environment": {
            "start_tile": {"floor": 0, "x": 0, "y": 0, "orientation": orient},
            "floors": floors,
            "connections": connections,
        },
    }


def _export_ramp_connections(
    ramp_tiles: list[TileSpec],
    floor_offsets: dict[int, tuple[int, int]],
    floor_elevations: dict[int, float],
    tile_size_m: float,
) -> list[dict]:
    """Reconstruct RCJMaze 2027 connection dicts from in-memory ramp TileSpecs."""
    if not ramp_tiles:
        return []
    dir_delta_long = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}
    by_coord: dict[tuple[int, int, int, str], TileSpec] = {
        (t.col, t.row, t.elevation_level, t.ramp_direction): t
        for t in ramp_tiles
        if t.ramp_direction is not None
    }
    visited: set[tuple[int, int, int, str]] = set()
    connections: list[dict] = []
    conn_idx = 0

    for key in sorted(by_coord.keys()):
        if key in visited:
            continue
        tile = by_coord[key]
        d_long = tile.ramp_direction
        assert d_long is not None
        dx, dy = dir_delta_long[d_long]

        # Walk backward to find the start of this contiguous ramp chain
        cur_c, cur_r, f_lvl = tile.col, tile.row, tile.elevation_level
        while (cur_c - dx, cur_r - dy, f_lvl, d_long) in by_coord:
            cur_c -= dx
            cur_r -= dy

        # Walk forward collecting all tiles in this ramp chain
        chain: list[TileSpec] = []
        while (cur_c, cur_r, f_lvl, d_long) in by_coord:
            k = (cur_c, cur_r, f_lvl, d_long)
            visited.add(k)
            chain.append(by_coord[k])
            cur_c += dx
            cur_r += dy

        if not chain:
            continue
        start_tile = chain[0]
        end_tile = chain[-1]
        from_col = start_tile.col - dx
        from_row = start_tile.row - dy
        to_col = end_tile.col + dx
        to_row = end_tile.row + dy

        # Match target floor level by elevation_m closest to ramp_end_elevation_m
        target_elev = end_tile.ramp_end_elevation_m
        t_lvl = f_lvl
        if floor_elevations:
            other_lvls = [lv for lv in floor_elevations if lv != f_lvl]
            cand_lvls = other_lvls if other_lvls else list(floor_elevations.keys())
            t_lvl = min(cand_lvls, key=lambda lv: abs(floor_elevations[lv] - target_elev))

        fox, foy = floor_offsets.get(f_lvl, (0, 0))
        tox, toy = floor_offsets.get(t_lvl, (0, 0))
        exit_card = _DIR_TO_CARD[d_long]
        entry_card = _OPPOSITE[exit_card]
        length = len(chain)
        elev_diff_m = abs(end_tile.ramp_end_elevation_m - start_tile.elevation_m)
        incline = round(math.degrees(math.atan2(elev_diff_m, max(length * tile_size_m, 1e-4))), 1)

        conn_idx += 1
        conn_obj: dict = {
            "id": f"conn-{conn_idx}",
            "type": "ramp",
            "incline_deg": incline,
            "hazard_zone": any(t.hazard_zone for t in chain),
            "surface": "standard",
            "from": {"floor": f_lvl, "x": from_col - fox, "y": from_row - foy, "exit_dir": exit_card},
            "to": {"floor": t_lvl, "x": to_col - tox, "y": to_row - toy, "entry_dir": entry_card},
            "length_tiles": length,
        }
        if start_tile.speed_bump is not None:
            conn_obj["speed_bump"] = {
                "height_mm": round(start_tile.speed_bump.height_m * 1000.0, 1),
                "orientation": start_tile.speed_bump.orientation,
            }
        connections.append(conn_obj)
    return connections


def maze_data_to_rcjmaze_2027(maze: MazeData) -> dict:
    """Export an in-memory MazeData (including 2D editor changes) to RCJMaze 2027.1 JSON."""
    s_mm = round(maze.settings.tile_size_m * 1000.0)
    h_mm = round(maze.settings.wall_height_m * 1000.0)
    t_mm = round(maze.settings.wall_thickness_m * 1000.0)
    s_m = maze.settings.tile_size_m
    h_m = maze.settings.wall_height_m

    victims_by_cell_wall: dict[tuple[int, int, int, CardinalDir], list[dict]] = {}
    for v in maze.victims:
        wx = max(0.05, min(0.95, 0.5 + v.offset_xy[0] / max(s_m, 1e-4)))
        wy = max(0.1, min(0.95, (v.mount_y_m if v.mount_y_m is not None else 0.085) / max(h_m, 1e-4)))
        if v.type == "smiley":
            is_fake = v.subtype.startswith("fake_")
            state = "fake" if is_fake else {"sad": "harmed", "neutral": "stable", "happy": "unharmed"}.get(
                v.subtype, "unharmed"
            )
            kit = {"harmed": 2, "stable": 1}.get(state, 0)
            sm_dict: dict = {
                "diameter_mm": round(v.diameter_m * 1000.0, 1),
                "rotation_deg": round(v.rotation_deg % 360.0, 1),
                "color": v.style.stroke_color,
                "bg_color": v.style.bg_color,
                "eye_shape": v.style.eye_shape,
                "stroke_width": round(float(v.style.stroke_width), 2),
            }
            if is_fake:
                sm_dict["fake_style"] = v.subtype
            v_dict = {
                "id": v.id,
                "category": "smiley",
                "state": state,
                "kit_requirement": kit,
                "wall_pos": {"x": round(wx, 3), "y": round(wy, 3)},
                "protrusion_mm": round(v.protrusion_m * 1000.0, 2),
                "smiley": sm_dict,
            }
        else:
            is_fake = v.subtype.startswith("fake_")
            state = "fake" if is_fake else (
                v.subtype if v.subtype in ("harmed", "stable", "unharmed", "fake") else "stable"
            )
            kit = {"harmed": 2, "stable": 1}.get(state, 0)
            hex_to_name = {
                "#1e1e1e": "black", "#212121": "black",
                "#d32f2f": "red", "#fbc02d": "yellow",
                "#388e3c": "green", "#1976d2": "blue",
            }
            rings = [hex_to_name.get(r.lower(), r) for r in v.rings[:5]]
            cg_dict: dict = {
                "outer_diameter_mm": round(v.diameter_m * 1000.0, 1),
                "rings": rings,
            }
            if is_fake:
                cg_dict["fake_style"] = v.subtype
            v_dict = {
                "id": v.id,
                "category": "cognitive",
                "state": state,
                "kit_requirement": kit,
                "wall_pos": {"x": round(wx, 3), "y": round(wy, 3)},
                "protrusion_mm": round(v.protrusion_m * 1000.0, 2),
                "cognitive": cg_dict,
            }
        victims_by_cell_wall.setdefault((v.col, v.row, v.elevation_level, v.wall_side), []).append(v_dict)

    surf_inv = {"white": "standard", "silver": "silver", "blue": "blue", "black": "black", "red": "red"}
    tiles_by_level: dict[int, list[TileSpec]] = {}
    ramp_tiles: list[TileSpec] = []
    for tile in sorted(maze.tiles.values(), key=lambda t: (t.elevation_level, t.row, t.col)):
        if tile.floor == "ramp":
            ramp_tiles.append(tile)
        else:
            tiles_by_level.setdefault(tile.elevation_level, []).append(tile)

    if not tiles_by_level:
        tiles_by_level[0] = []

    floors: list[dict] = []
    floor_offsets: dict[int, tuple[int, int]] = {}
    floor_elevations: dict[int, float] = {}

    for lvl in sorted(tiles_by_level.keys()):
        lvl_tiles = tiles_by_level[lvl]
        if lvl == 0:
            ox, oy = 0, 0
            fw = max((t.col for t in lvl_tiles), default=maze.cols - 1) + 1
            fh = max((t.row for t in lvl_tiles), default=maze.rows - 1) + 1
        else:
            ox = min(t.col for t in lvl_tiles)
            oy = min(t.row for t in lvl_tiles)
            fw = max(t.col for t in lvl_tiles) - ox + 1
            fh = max(t.row for t in lvl_tiles) - oy + 1
        elev_m = lvl_tiles[0].elevation_m if lvl_tiles else 0.0
        floor_offsets[lvl] = (ox, oy)
        floor_elevations[lvl] = elev_m

        cells: list[dict] = []
        for tile in lvl_tiles:
            col, row = tile.col, tile.row
            c_walls: dict[str, dict] = {}
            for d_long, is_solid in tile.walls.items():
                d_short = _DIR_TO_CARD[d_long]
                if is_solid:
                    w_obj: dict = {"type": "solid"}
                    v_list = victims_by_cell_wall.get((col, row, lvl, d_long))
                    if v_list:
                        w_obj["victims"] = v_list
                    c_walls[d_short] = w_obj

            is_start = (lvl == 0 and col == maze.spawn.col and row == maze.spawn.row)
            c_obj: dict = {
                "x": col - ox,
                "y": row - oy,
                "type": "start" if is_start else "normal",
                "surface": surf_inv.get(tile.floor, "standard"),
                "hazard_zone": tile.hazard_zone,
                "debris": tile.debris,
                "walls": c_walls,
            }
            if tile.speed_bump is not None:
                c_obj["speed_bump"] = {
                    "height_mm": round(tile.speed_bump.height_m * 1000.0, 1),
                    "orientation": tile.speed_bump.orientation,
                }
            if tile.obstacles:
                obs_list = []
                for ob in tile.obstacles:
                    ob_dict: dict = {
                        "shape": ob.shape,
                        "pos": {"x": round(ob.pos_xy[0], 3), "y": round(ob.pos_xy[1], 3)},
                        "height_mm": round(ob.height_m * 1000.0, 1),
                    }
                    if ob.shape == "cylinder":
                        ob_dict["radius_mm"] = round(ob.radius_m * 1000.0, 1)
                    else:
                        ob_dict["width_mm"] = round(ob.width_m * 1000.0, 1)
                        ob_dict["depth_mm"] = round(ob.depth_m * 1000.0, 1)
                    obs_list.append(ob_dict)
                c_obj["obstacles"] = obs_list
            cells.append(c_obj)

        # Grid positions without a tile are holes: export them as void, otherwise the loader fills them with
        # normal tiles.
        occupied = {(t.col, t.row) for t in lvl_tiles}
        for row in range(oy, oy + fh):
            for col in range(ox, ox + fw):
                if (col, row) not in occupied:
                    cells.append({"x": col - ox, "y": row - oy, "type": "void"})

        floor_obj: dict = {
            "level": lvl,
            "name": "Ground Floor" if lvl == 0 else f"Upper Layer {lvl}",
            "elevation_mm": round(elev_m * 1000.0),
            "dimensions": {"width": fw, "height": fh},
            "cells": cells,
        }
        if lvl != 0:
            floor_obj["grid_offset"] = {"x": ox, "y": oy}
        floors.append(floor_obj)

    connections = _export_ramp_connections(ramp_tiles, floor_offsets, floor_elevations, s_m)

    hdg = round(maze.spawn.heading_deg) % 360
    orient = {0: "S", 90: "E", 180: "N", 270: "W"}.get(hdg, "E")
    return {
        "$schema": "https://robocupjunior.org/schemas/rcjmaze-2027-v1.json",
        "format_version": "2027.1.0",
        "metadata": {
            "id": "rcj-2027-edited",
            "name": maze.name,
            "author": "RCJ Sim 2D Editor",
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "rules_edition": "2027",
            "tile_size_mm": s_mm,
            "wall_height_mm": h_mm,
            "wall_thickness_mm": t_mm,
            "ceiling_clearance_mm": round(maze.settings.ceiling_clearance_mm),
        },
        "environment": {
            "start_tile": {
                "floor": 0,
                "x": maze.spawn.col,
                "y": maze.spawn.row,
                "orientation": orient,
            },
            "floors": floors,
            "connections": connections,
        },
    }


def save_rcjmaze_json(data: dict, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out
