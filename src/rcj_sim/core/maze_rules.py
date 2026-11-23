"""RCJ Rescue Maze 2027 rules validator (headless, pure Python).

``validate_maze(maze)`` returns a list of :class:`Issue` (``code``, ``severity`` = ``error`` | ``warning``,
``message``, ``level``, ``col``, ``row``, optional ``side``); errors sort before warnings. ``level`` is the tile's
``elevation_level``. ``side`` is ``N``/``E``/``S``/``W`` where an issue belongs to one tile edge. "Spec" below is
``RCJMAZE_2027_SPEC.md``; "Sec." numbers are the rulebook sections quoted there.

Rule codes
----------
Maze / start (Spec 2.2, Sec. 4.2.2)
  ``maze.empty``            error    no tiles at all.
  ``start.missing``         error    the start tile does not exist on the ground floor.
  ``start.not_white``       error    start tile is not a white (standard) tile (Sec. 4.2.2).
  ``start.hazard``          error    start tile lies in the Hazard Zone (Spec 2.2: ``hazard_zone: false``).
  ``start.on_ramp``         error    start tile is a ramp tile.

Walls / topology (Spec 3.1, Sec. 4.1)
  ``perimeter.open``        error    a tile side without a wall leads nowhere (outer wall closed, Spec 3.1).
  ``wall.mismatch``         warning  a wall exists on one side of an edge but not on the other.
  ``maze.unreachable``      error    a non-black tile cannot be reached from the start tile.
  ``black.blocks_path``     error    a black tile is the only way to reach other tiles (Sec. 4.2).

Floor surfaces (Spec 2.3, Sec. 4.2)
  ``silver.none``           warning  no silver checkpoint tile (silver = checkpoint, +10 pts).
  ``feature.on_special``    warning  debris / speed bump / obstacle on a coloured tile.
  ``red.orphan``            warning  a red tile that is neither in nor next to a Hazard Zone (Sec. 4.2.1).
  ``hazard.gate_missing``   error    an open edge between a Hazard Zone tile and a normal tile where neither tile
                                     is red (Spec 2.3 ``hazard_zone``, Sec. 4.2.1). Edges at ramps are exempt.
  ``debris.outside_hazard`` error    debris outside the Hazard Zone (Sec. 4.4.3).

Speed bumps / obstacles (Spec 2.3, Sec. 4.4.2-4.4.3)
  ``speed_bump.height``     error    > 10 mm outside / > 20 mm inside the Hazard Zone.
  ``obstacle.height``       error    obstacle lower than 150 mm (Sec. 4.4.2).
  ``obstacle.outside_tile`` error    obstacle position or footprint leaves its tile.
  ``obstacle.blocks``       error    obstacle leaves no passage on any open axis of the tile.
  ``obstacle.narrow``       warning  the remaining gap is below ``NARROW_GAP_MM`` (an assumption, not a rule).

Ramps / levels (Spec 2.2, Sec. 4.4.4-4.4.5)
  ``ramp.direction``        error    ramp tile without a direction.
  ``ramp.incline``          error    incline > 25 deg outside / > 30 deg inside the Hazard Zone.
  ``ramp.disconnected``     error    the low or high end of a ramp does not meet a tile at the matching height.
  ``ramp.side_open``        warning  a ramp's lateral side has no wall.
  ``overpass.clearance``    error    free height under an upper floor tile is below ``ceiling_clearance_mm``.

Victims (Spec 2.4, Sec. 4.4.6)
  ``victim.no_wall``        error    the victim's wall does not exist (or its tile is missing).
  ``victim.on_black``       error    victim on a wall of a black tile.
  ``victim.on_colored``     error    victim on a wall facing a silver / blue / red tile.
  ``victim.on_feature``     error    victim facing an obstacle, speed bump or ramp.
  ``victim.height``         error    victim closer than 70 mm to the floor or above the wall top.
  ``victim.per_wall``       warning  more than ``MAX_VICTIMS_PER_WALL`` victims on one wall.
  ``victim.overlap``        error    two victims on one wall overlap.
  ``victim.duplicate_id``   error    two victims share an id.
  ``victim.rings``          error    cognitive victim (not a fake decoy) without five rings.
  ``victim.ring_state``     error    cognitive ring sum does not match harmed / stable / unharmed (Spec 2.4).

Dimensions (Spec 2.1)
  ``dim.tile_size``         error    tile size outside 260..320 mm.
  ``dim.wall_height``       error    wall height < 112.5 mm (error), < 125 mm (warning).
  ``dim.wall_thickness``    warning  wall thickness < 20 mm (flush with the 20x20 posts, Spec 3.2).
  ``dim.ceiling``           error    ceiling clearance < 250 mm.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

from .maze_schema import CardinalDir, MazeData, TileSpec, VictimSpec

Severity = Literal["error", "warning"]
TileKey = tuple[int, int, int]

TILE_MIN_MM, TILE_MAX_MM = 260.0, 320.0
WALL_H_MIN_MM, WALL_H_NOMINAL_MM = 112.5, 125.0
WALL_T_MIN_MM = 20.0
CEILING_MIN_MM = 250.0
SPEED_BUMP_MAX_MM, SPEED_BUMP_MAX_HAZARD_MM = 10.0, 20.0
RAMP_MAX_DEG, RAMP_MAX_DEG_HAZARD = 25.0, 30.0
OBSTACLE_MIN_H_MM = 150.0
VICTIM_MIN_FLOOR_MM = 70.0
MAX_VICTIMS_PER_WALL = 2
NARROW_GAP_MM = 100.0  # assumption (not in the rulebook): warn below this free width around an obstacle
BLOCKED_GAP_MM = 30.0
ELEV_TOL_M = 0.006

_SHORT = {"north": "N", "east": "E", "south": "S", "west": "W"}
_OPP: dict[CardinalDir, CardinalDir] = {"north": "south", "south": "north", "east": "west", "west": "east"}
_DELTA: dict[CardinalDir, tuple[int, int]] = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}
_RING_SCORE = {"#1e1e1e": -2, "#212121": -2, "#d32f2f": -1, "#fbc02d": 0, "#388e3c": 1, "#1976d2": 2}
_STATE_SUM = {"harmed": 2, "stable": 1, "unharmed": 0}


@dataclass(frozen=True)
class Issue:
    code: str
    severity: Severity
    message: str
    level: int = 0
    col: int = 0
    row: int = 0
    side: str | None = None


class _Ctx:
    def __init__(self, maze: MazeData) -> None:
        self.maze = maze
        self.issues: list[Issue] = []

    def add(self, code: str, sev: Severity, msg: str, t: TileSpec | None = None, side: CardinalDir | None = None,
            *, level: int | None = None, col: int | None = None, row: int | None = None) -> None:
        self.issues.append(
            Issue(
                code, sev, msg,
                level=level if level is not None else (t.elevation_level if t else 0),
                col=col if col is not None else (t.col if t else 0),
                row=row if row is not None else (t.row if t else 0),
                side=_SHORT[side] if side else None,
            )
        )

    def err(self, code: str, msg: str, t: TileSpec | None = None, side: CardinalDir | None = None, **kw: int) -> None:
        self.add(code, "error", msg, t, side, **kw)

    def warn(self, code: str, msg: str, t: TileSpec | None = None, side: CardinalDir | None = None, **kw: int) -> None:
        self.add(code, "warning", msg, t, side, **kw)


# -- geometry helpers --------------------------------------------------------------------------------------------


def edge_elevation(t: TileSpec, side: CardinalDir) -> float | None:
    """Floor height (m) at the middle of ``side`` of ``t``; ``None`` for a ramp's lateral sides."""
    if t.floor != "ramp" or t.ramp_direction is None:
        return t.elevation_m
    if side == t.ramp_direction:
        return t.ramp_end_elevation_m
    if side == _OPP[t.ramp_direction]:
        return t.elevation_m
    return None


def neighbors(maze: MazeData, key: TileKey, *, ignore_walls: bool = False) -> list[TileKey]:
    """Tiles a robot can step to from ``key`` (open on both sides and matching floor height)."""
    t = maze.tiles[key]
    out: list[TileKey] = []
    for side, (dx, dy) in _DELTA.items():
        if not ignore_walls and t.walls.get(side):
            continue
        te = edge_elevation(t, side)
        if te is None:
            continue
        nc, nr = t.col + dx, t.row + dy
        for nk in maze.tile_keys_at_xz(nc, nr):
            n = maze.tiles[nk]
            if not ignore_walls and n.walls.get(_OPP[side]):
                continue
            ne = edge_elevation(n, _OPP[side])
            if ne is not None and abs(te - ne) <= ELEV_TOL_M:
                out.append(nk)
    return out


def _start_key(maze: MazeData) -> TileKey | None:
    for k in maze.tile_keys_at_xz(maze.spawn.col, maze.spawn.row):
        t = maze.tiles[k]
        if t.floor != "ramp" and t.elevation_level == 0:
            return k
    return None


def _reachable(maze: MazeData, start: TileKey, blocked: set[TileKey]) -> set[TileKey]:
    seen = {start}
    q = deque([start])
    while q:
        k = q.popleft()
        for n in neighbors(maze, k):
            if n not in seen and n not in blocked:
                seen.add(n)
                q.append(n)
    return seen


# -- rule groups -------------------------------------------------------------------------------------------------


def _check_dimensions(c: _Ctx) -> None:
    s = c.maze.settings
    tile_mm, h_mm, t_mm = s.tile_size_m * 1000, s.wall_height_m * 1000, s.wall_thickness_m * 1000
    if not TILE_MIN_MM - 1e-6 <= tile_mm <= TILE_MAX_MM + 1e-6:
        c.err("dim.tile_size", f"Tile size {tile_mm:.0f} mm is outside {TILE_MIN_MM:.0f}..{TILE_MAX_MM:.0f} mm.")
    if h_mm < WALL_H_MIN_MM - 1e-6:
        c.err("dim.wall_height", f"Wall height {h_mm:.1f} mm is below {WALL_H_MIN_MM} mm (125 mm - 10 %).")
    elif h_mm < WALL_H_NOMINAL_MM - 1e-6:
        c.warn("dim.wall_height", f"Wall height {h_mm:.1f} mm is below the nominal {WALL_H_NOMINAL_MM:.0f} mm.")
    if t_mm < WALL_T_MIN_MM - 1e-6:
        c.warn("dim.wall_thickness", f"Wall thickness {t_mm:.1f} mm is below {WALL_T_MIN_MM:.0f} mm (posts).")
    if s.ceiling_clearance_mm < CEILING_MIN_MM - 1e-6:
        c.err("dim.ceiling", f"Ceiling clearance {s.ceiling_clearance_mm:.0f} mm is below {CEILING_MIN_MM:.0f} mm.")


def _check_start(c: _Ctx) -> TileKey | None:
    m = c.maze
    sc, sr = m.spawn.col, m.spawn.row
    key = _start_key(m)
    if key is None:
        c.err("start.missing", f"No start tile at ({sc}, {sr}) on the ground floor.", col=sc, row=sr, level=0)
        return None
    t = m.tiles[key]
    if t.floor != "white":
        c.err("start.not_white", f"The start tile must be a white tile, not {t.floor}.", t)
    if t.hazard_zone:
        c.err("start.hazard", "The start tile must not be inside the Hazard Zone.", t)
    for k in m.tile_keys_at_xz(sc, sr):
        if m.tiles[k].floor == "ramp":
            c.err("start.on_ramp", "The start tile lies on a ramp.", m.tiles[k])
    return key


def _check_walls_and_reach(c: _Ctx, start: TileKey | None) -> None:
    m = c.maze
    for key, t in m.tiles.items():
        for side, (dx, dy) in _DELTA.items():
            has_wall = bool(t.walls.get(side))
            if not has_wall and t.floor != "ramp" and not neighbors_one(m, key, side):
                c.err("perimeter.open", f"Open side {_SHORT[side]} leads nowhere: the outer wall is missing.", t, side)
            if has_wall:
                # compare with the neighbour on the same floor (a different layer is a different floor)
                for nk in m.tile_keys_at_xz(t.col + dx, t.row + dy):
                    n = m.tiles[nk]
                    if n.floor != "ramp" and t.floor != "ramp" and abs(n.elevation_m - t.elevation_m) <= ELEV_TOL_M \
                            and not n.walls.get(_OPP[side]):
                        c.warn("wall.mismatch", f"Wall {_SHORT[side]} has no counterpart on the neighbouring tile.", t, side)
        if t.floor == "ramp" and t.ramp_direction is not None:
            for side in _DELTA:
                if side not in (t.ramp_direction, _OPP[t.ramp_direction]) and not t.walls.get(side):
                    c.warn("ramp.side_open", f"Ramp side {_SHORT[side]} has no wall.", t, side)

    if start is None:
        return
    blocked_all = {k for k, t in m.tiles.items() if t.floor == "black"}
    topo = _reachable(m, start, set())
    for key, t in m.tiles.items():
        if t.floor != "black" and key not in topo:
            c.err("maze.unreachable", "This tile cannot be reached from the start tile.", t)
    # tiles cut off only because black tiles are impassable
    for b in blocked_all:
        if b == start:
            continue
        r = _reachable(m, start, {b})
        cut = [k for k in topo if k not in r and k != b and m.tiles[k].floor != "black"]
        if cut:
            c.err("black.blocks_path", f"This black tile cuts off {len(cut)} tile(s) from the start.", m.tiles[b])


def neighbors_one(m: MazeData, key: TileKey, side: CardinalDir) -> bool:
    """True when ``side`` of ``key`` meets some tile at a matching floor height (ignoring walls)."""
    t = m.tiles[key]
    te = edge_elevation(t, side)
    if te is None:
        return True
    dx, dy = _DELTA[side]
    for nk in m.tile_keys_at_xz(t.col + dx, t.row + dy):
        ne = edge_elevation(m.tiles[nk], _OPP[side])
        if ne is not None and abs(te - ne) <= ELEV_TOL_M:
            return True
    return False


def _check_surfaces(c: _Ctx) -> None:
    m = c.maze
    flat = [t for t in m.tiles.values() if t.floor != "ramp"]
    if not any(t.floor == "silver" for t in flat):
        c.warn("silver.none", "The maze has no silver checkpoint tile.", level=0, col=m.spawn.col, row=m.spawn.row)
    for key, t in m.tiles.items():
        if t.floor in ("silver", "blue", "black", "red") and (t.debris or t.speed_bump or t.obstacles):
            c.warn("feature.on_special", f"Debris, speed bump or obstacle on a {t.floor} tile.", t)
        if t.debris and not t.hazard_zone:
            c.err("debris.outside_hazard", "Debris is only allowed inside the Hazard Zone.", t)
        if t.floor == "red":
            near = t.hazard_zone or any(
                m.tiles[n].hazard_zone for n in neighbors(m, key, ignore_walls=True)
            )
            if not near:
                c.warn("red.orphan", "A red tile must mark the entrance of a Hazard Zone.", t)
        if t.floor == "ramp":
            continue
        for n in neighbors(m, key):
            nt = m.tiles[n]
            if nt.floor == "ramp" or key > n or t.hazard_zone == nt.hazard_zone or "red" in (t.floor, nt.floor):
                continue
            side = next(s for s, (dx, dy) in _DELTA.items() if (t.col + dx, t.row + dy) == (nt.col, nt.row))
            c.err("hazard.gate_missing", "Open edge into the Hazard Zone must pass through a red tile.", t, side)


def _check_features(c: _Ctx) -> None:
    m = c.maze
    tile_mm = m.settings.tile_size_m * 1000
    for t in m.tiles.values():
        sb = t.speed_bump
        if sb is not None:
            lim = SPEED_BUMP_MAX_HAZARD_MM if t.hazard_zone else SPEED_BUMP_MAX_MM
            if sb.height_m * 1000 > lim + 1e-6:
                c.err("speed_bump.height", f"Speed bump {sb.height_m * 1000:.1f} mm is higher than {lim:.0f} mm.", t)
        for ob in t.obstacles:
            if ob.height_m * 1000 < OBSTACLE_MIN_H_MM - 1e-6:
                c.err("obstacle.height", f"Obstacle height {ob.height_m * 1000:.0f} mm is below {OBSTACLE_MIN_H_MM:.0f} mm.", t)
            px, py = ob.pos_xy[0] * tile_mm, ob.pos_xy[1] * tile_mm
            hx, hy = (ob.radius_m, ob.radius_m) if ob.shape == "cylinder" else (ob.width_m / 2, ob.depth_m / 2)
            hx, hy = hx * 1000, hy * 1000
            x0, x1, y0, y1 = px - hx, px + hx, py - hy, py + hy
            if min(x0, y0) < -1e-6 or x1 > tile_mm + 1e-6 or y1 > tile_mm + 1e-6:
                c.err("obstacle.outside_tile", "The obstacle footprint leaves its tile.", t)
                continue
            gap_x = max(x0, tile_mm - x1)  # free width for a north-south passage
            gap_y = max(y0, tile_mm - y1)  # free width for an east-west passage
            gaps = []
            if not t.walls.get("north") or not t.walls.get("south"):
                gaps.append(gap_x)
            if not t.walls.get("east") or not t.walls.get("west"):
                gaps.append(gap_y)
            if gaps and max(gaps) < BLOCKED_GAP_MM:
                c.err("obstacle.blocks", "The obstacle leaves no passage through the tile.", t)
            elif gaps and max(gaps) < NARROW_GAP_MM:
                c.warn("obstacle.narrow", f"Only {max(gaps):.0f} mm free next to the obstacle.", t)


def _check_ramps(c: _Ctx) -> None:
    m = c.maze
    tile_m = m.settings.tile_size_m
    for key, t in m.tiles.items():
        if t.floor != "ramp":
            continue
        if t.ramp_direction is None:
            c.err("ramp.direction", "Ramp tile without a direction.", t)
            continue
        rise = t.ramp_end_elevation_m - t.elevation_m
        deg = math.degrees(math.atan2(abs(rise), tile_m))
        lim = RAMP_MAX_DEG_HAZARD if t.hazard_zone else RAMP_MAX_DEG
        if deg > lim + 0.05:
            c.err("ramp.incline", f"Ramp incline {deg:.1f} deg exceeds {lim:.0f} deg.", t)
        for end in (_OPP[t.ramp_direction], t.ramp_direction):
            if not neighbors_one(m, key, end):
                c.err("ramp.disconnected", f"The {_SHORT[end]} end of the ramp meets no tile at its height.", t, end)
    clearance = m.settings.ceiling_clearance_mm / 1000.0
    for (col, row), keys in m.get_index().tile_keys_by_xz.items():
        flats = sorted((m.tiles[k] for k in keys if m.tiles[k].floor != "ramp"), key=lambda x: x.elevation_m)
        for lo, hi in zip(flats, flats[1:], strict=False):
            if hi.elevation_m - lo.elevation_m < clearance - 1e-6:
                c.err(
                    "overpass.clearance",
                    f"Only {(hi.elevation_m - lo.elevation_m) * 1000:.0f} mm free under the upper floor "
                    f"(needs {clearance * 1000:.0f} mm).",
                    lo,
                )


def _ring_sum(v: VictimSpec) -> int | None:
    try:
        return sum(_RING_SCORE[r.lower()] for r in v.rings[:5])
    except KeyError:
        return None


def _check_victims(c: _Ctx) -> None:
    m = c.maze
    h_mm = m.settings.wall_height_m * 1000
    seen_ids: set[str] = set()
    by_wall: dict[tuple[int, int, int, str], list[VictimSpec]] = {}
    for v in m.victims:
        loc = dict(level=v.elevation_level, col=v.col, row=v.row)
        if v.id in seen_ids:
            c.err("victim.duplicate_id", f"Duplicate victim id {v.id!r}.", None, v.wall_side, **loc)
        seen_ids.add(v.id)
        cands = [
            m.tiles[k] for k in m.tile_keys_at_xz(v.col, v.row)
            if m.tiles[k].floor != "ramp" and m.tiles[k].elevation_level == v.elevation_level
        ]
        t = cands[0] if cands else None
        if t is None or not t.walls.get(v.wall_side):
            c.err("victim.no_wall", f"Victim {v.id} sits on a wall ({_SHORT[v.wall_side]}) that does not exist.",
                  None, v.wall_side, **loc)
            continue
        by_wall.setdefault((v.col, v.row, v.elevation_level, v.wall_side), []).append(v)
        if t.floor == "black":
            c.err("victim.on_black", f"Victim {v.id} is on a black tile.", t, v.wall_side)
        elif t.floor != "white":
            c.err("victim.on_colored", f"Victim {v.id} faces a {t.floor} tile.", t, v.wall_side)
        if t.obstacles or t.speed_bump is not None or t.floor == "ramp":
            c.err("victim.on_feature", f"Victim {v.id} faces an obstacle or speed bump.", t, v.wall_side)
        if v.mount_y_m is not None:
            lo = VICTIM_MIN_FLOOR_MM + v.diameter_m * 500
            hi = h_mm - v.diameter_m * 500
            y_mm = v.mount_y_m * 1000
            if y_mm < lo - 0.5 or y_mm > hi + 0.5:
                c.err("victim.height", f"Victim {v.id} centre at {y_mm:.0f} mm is outside {lo:.0f}..{hi:.0f} mm "
                      "(7 cm clear of the floor, below the wall top).", t, v.wall_side)
        if v.type == "cognitive" and not v.subtype.startswith("fake"):
            n_exp = 5
            if len(v.rings) != n_exp:
                c.err("victim.rings", f"Cognitive victim {v.id} needs {n_exp} rings, has {len(v.rings)}.", t, v.wall_side)
            elif v.subtype in _STATE_SUM:
                s = _ring_sum(v)
                if s is not None and s != _STATE_SUM[v.subtype]:
                    c.err("victim.ring_state", f"Rings of {v.id} sum to {s}, but a {v.subtype} victim needs "
                          f"{_STATE_SUM[v.subtype]}.", t, v.wall_side)
    for (col, row, lvl, side), vs in by_wall.items():
        loc = dict(level=lvl, col=col, row=row)
        if len(vs) > MAX_VICTIMS_PER_WALL:
            c.warn("victim.per_wall", f"{len(vs)} victims on one wall (max {MAX_VICTIMS_PER_WALL}).", None,
                   side, **loc)  # type: ignore[arg-type]
        for i, a in enumerate(vs):
            for b in vs[i + 1:]:
                d = abs((a.offset_xy[0] - b.offset_xy[0]) * 1000)
                if d < (a.diameter_m + b.diameter_m) * 500:
                    c.err("victim.overlap", f"Victims {a.id} and {b.id} overlap.", None, side, **loc)  # type: ignore[arg-type]


def validate_maze(maze: MazeData) -> list[Issue]:
    """Check ``maze`` against the RCJ Rescue Maze 2027 rules (see the module docstring for all codes)."""
    c = _Ctx(maze)
    _check_dimensions(c)
    if not maze.tiles:
        c.err("maze.empty", "The maze has no tiles.")
        return c.issues
    start = _check_start(c)
    _check_walls_and_reach(c, start)
    _check_surfaces(c)
    _check_features(c)
    _check_ramps(c)
    _check_victims(c)
    c.issues.sort(key=lambda i: (i.severity != "error", i.level, i.row, i.col, i.code))
    return c.issues
