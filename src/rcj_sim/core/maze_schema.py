"""Canonical RCJ Rescue Maze JSON schema & RCJMaze 2027.1 (.rcjmaze.json) importer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Literal

FloorType = Literal["white", "black", "silver", "blue", "red", "ramp"]
CardinalDir = Literal["north", "east", "south", "west"]
VictimType = Literal["smiley", "cognitive"]
EyeShape = Literal["circle", "oval", "arc", "dot"]

_RING_COLOR_MAP = {
    "black": "#1e1e1e",
    "red": "#d32f2f",
    "yellow": "#fbc02d",
    "green": "#388e3c",
    "blue": "#1976d2",
}

_STROKE_COLOR_MAP = {
    "black": "#111111",
    "blue": "#1565c0",
    "red": "#c62828",
    "green": "#2e7d32",
}

_DIR_MAP: dict[str, CardinalDir] = {
    "N": "north",
    "E": "east",
    "S": "south",
    "W": "west",
}

_DIR_DELTA: dict[CardinalDir, tuple[int, int]] = {
    "north": (0, -1),
    "east": (1, 0),
    "south": (0, 1),
    "west": (-1, 0),
}

_OPPOSITE_DIR: dict[CardinalDir, CardinalDir] = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}

# Heading in degrees for our Y-up world (+Z = South = 0 deg, +X = East = 90 deg, -Z = North = 180 deg)
_ORIENT_HEADING_DEG = {
    "S": 0.0,
    "E": 90.0,
    "N": 180.0,
    "W": -90.0,
}


@dataclass
class MazeSettings:
    tile_size_m: float = 0.30
    wall_height_m: float = 0.15
    wall_thickness_m: float = 0.02
    ramp_elevation_m: float = 0.08
    ceiling_clearance_mm: float = 250.0  # free height under overpasses (rulebook: >= 250 mm)


@dataclass
class SpeedBumpSpec:
    height_m: float = 0.015
    orientation: str = "E-W"  # "N-S" or "E-W"


@dataclass
class ObstacleSpec:
    shape: str = "cylinder"  # "cylinder" | "box"
    pos_xy: tuple[float, float] = (0.5, 0.5)
    radius_m: float = 0.035
    width_m: float = 0.06
    depth_m: float = 0.06
    height_m: float = 0.15


@dataclass
class TileSpec:
    col: int
    row: int
    floor: FloorType = "white"
    elevation_level: int = 0
    elevation_m: float = 0.0
    ramp_end_elevation_m: float = 0.08
    ramp_direction: CardinalDir | None = None
    hazard_zone: bool = False
    debris: bool = False
    speed_bump: SpeedBumpSpec | None = None
    obstacles: list[ObstacleSpec] = field(default_factory=list)
    walls: dict[CardinalDir, bool] = field(
        default_factory=lambda: {"north": False, "east": False, "south": False, "west": False}
    )


@dataclass
class SmileyStyle:
    stroke_color: str = "#222222"
    stroke_width: float = 5.0
    bg_color: str = "#f5f5f5"
    eye_shape: EyeShape = "oval"


@dataclass
class VictimSpec:
    id: str
    col: int
    row: int
    wall_side: CardinalDir
    type: VictimType
    subtype: str
    elevation_level: int = 0
    offset_xy: tuple[float, float] = (0.0, 0.0)
    rotation_deg: float = 0.0
    scale: float = 1.0
    diameter_m: float = 0.055
    mount_y_m: float | None = None
    protrusion_m: float = 0.0012
    style: SmileyStyle = field(default_factory=SmileyStyle)
    rings: list[str] = field(
        default_factory=lambda: ["#d32f2f", "#fbc02d", "#388e3c", "#1976d2", "#212121"]
    )


@dataclass
class SpawnSpec:
    col: int = 0
    row: int = 0
    heading_deg: float = 0.0


@dataclass
class MazeIndex:
    """Cached O(1) spatial lookup index over a MazeData's tiles."""

    tiles_by_xz: dict[tuple[int, int], list[TileSpec]]
    tile_keys_by_xz: dict[tuple[int, int], list[tuple[int, int, int]]]
    tile_count: int
    revision: int


@dataclass
class MazeData:
    schema_version: str
    name: str
    settings: MazeSettings
    cols: int
    rows: int
    tiles: dict[tuple[int, int, int], TileSpec]
    victims: list[VictimSpec]
    spawn: SpawnSpec
    max_level: int = 0
    _index: MazeIndex | None = field(default=None, init=False, repr=False, compare=False)
    _index_revision: int = field(default=0, init=False, repr=False, compare=False)

    def invalidate_index(self) -> None:
        """Invalidate the cached spatial lookup index after in-place tile mutations."""
        self._index_revision += 1
        self._index = None

    def get_index(self) -> MazeIndex:
        """Return an up-to-date O(1) spatial index, rebuilding lazily when stale."""
        idx = self._index
        n_tiles = len(self.tiles)
        if idx is None or idx.tile_count != n_tiles or idx.revision != self._index_revision:
            by_xz: dict[tuple[int, int], list[TileSpec]] = {}
            keys_by_xz: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
            for key, tile in self.tiles.items():
                xz = (key[0], key[1])
                by_xz.setdefault(xz, []).append(tile)
                keys_by_xz.setdefault(xz, []).append(key)
            idx = MazeIndex(
                tiles_by_xz=by_xz,
                tile_keys_by_xz=keys_by_xz,
                tile_count=n_tiles,
                revision=self._index_revision,
            )
            self._index = idx
        return idx

    def tiles_at_xz(self, col: int, row: int) -> list[TileSpec]:
        """Return all TileSpecs at grid coordinate (col, row) in O(1)."""
        return self.get_index().tiles_by_xz.get((col, row), [])

    def tile_keys_at_xz(self, col: int, row: int) -> list[tuple[int, int, int]]:
        """Return all tile dictionary keys at grid coordinate (col, row) in O(1)."""
        return self.get_index().tile_keys_by_xz.get((col, row), [])

    def tile_center_xz(self, col: int, row: int) -> tuple[float, float]:
        """World (x, z) center of tile (col, row). +X is East, +Z is South."""
        s = self.settings.tile_size_m
        return ((col + 0.5) * s, (row + 0.5) * s)

    def elevation_at(self, x: float, z: float, ref_y: float | None = None) -> float:
        """Compute floor height Y at world (x, z) in O(1), supporting multi-layer floors & ramps."""
        s = self.settings.tile_size_m
        col = max(0, min(self.cols - 1, int(x // s)))
        row = max(0, min(self.rows - 1, int(z // s)))
        candidates = self.get_index().tiles_by_xz.get((col, row))
        if not candidates:
            return 0.0

        def eval_tile(tile: TileSpec) -> float:
            base_y = tile.elevation_m
            if tile.floor != "ramp" or tile.ramp_direction is None:
                return base_y
            u = max(0.0, min(1.0, (x - col * s) / s))
            v = max(0.0, min(1.0, (z - row * s) / s))
            rd = tile.ramp_direction
            if rd == "north":
                t = 1.0 - v
            elif rd == "south":
                t = v
            elif rd == "east":
                t = u
            else:
                t = 1.0 - u
            return base_y + t * (tile.ramp_end_elevation_m - base_y)

        if ref_y is None or len(candidates) == 1:
            return eval_tile(candidates[0])
        # Prefer ramp when ref_y is within 4.5 cm of ramp surface (climbs onto ramp from entry)
        for cand in candidates:
            if cand.floor == "ramp":
                cy = eval_tile(cand)
                if abs(cy - ref_y) < 0.045:
                    return cy
        best_y = eval_tile(candidates[0])
        best_dist = abs(best_y - ref_y)
        for cand in candidates[1:]:
            cy = eval_tile(cand)
            d = abs(cy - ref_y)
            if d < best_dist:
                best_dist = d
                best_y = cy
        return best_y


def _load_rcjmaze_2027(data: dict) -> MazeData:
    """Import RCJMaze File Format Specification (2027.1.0, .rcjmaze.json)."""
    meta = data["metadata"]
    env = data["environment"]
    s_m = float(meta.get("tile_size_mm", 280)) * 0.001
    h_m = float(meta.get("wall_height_mm", 125)) * 0.001
    t_m = max(0.02, float(meta.get("wall_thickness_mm", 20)) * 0.001)
    settings = MazeSettings(
        tile_size_m=s_m,
        wall_height_m=h_m,
        wall_thickness_m=t_m,
        ramp_elevation_m=0.08,
        ceiling_clearance_mm=float(meta.get("ceiling_clearance_mm", 250)),
    )

    floors_by_level = {int(fl["level"]): fl for fl in env.get("floors", [])}
    connections = env.get("connections", [])
    start_info = env["start_tile"]
    start_floor = int(start_info.get("floor", 0))

    # Resolve 2D world grid offsets for multi-floor levels (explicit grid_offset or via connections)
    floor_offsets: dict[int, tuple[int, int]] = {}
    for lvl, fl in floors_by_level.items():
        if "grid_offset" in fl:
            go = fl["grid_offset"]
            floor_offsets[lvl] = (int(go["x"]), int(go["y"]))
    if start_floor not in floor_offsets:
        floor_offsets[start_floor] = (0, 0)

    q = deque([start_floor])
    while q:
        lvl = q.popleft()
        ox, oy = floor_offsets[lvl]
        for conn in connections:
            fr = conn["from"]
            to = conn["to"]
            f_lvl, t_lvl = int(fr["floor"]), int(to["floor"])
            length = max(1, int(conn.get("length_tiles", 1)))
            if f_lvl == lvl and t_lvl not in floor_offsets:
                d_str = fr.get("exit_dir") or _OPPOSITE_DIR.get(
                    _DIR_MAP.get(to.get("entry_dir", "W"), "west"), "east"
                )
                d_card = _DIR_MAP.get(d_str, "east") if len(str(d_str)) == 1 else d_str
                dx, dy = _DIR_DELTA[d_card]
                tx = ox + int(fr["x"]) + dx * (length + 1) - int(to["x"])
                ty = oy + int(fr["y"]) + dy * (length + 1) - int(to["y"])
                floor_offsets[t_lvl] = (tx, ty)
                q.append(t_lvl)
            elif t_lvl == lvl and f_lvl not in floor_offsets:
                d_str = to.get("entry_dir", "W")
                d_card = _DIR_MAP.get(d_str, "west")
                dx, dy = _DIR_DELTA[_OPPOSITE_DIR[d_card]]
                fx = ox + int(to["x"]) + dx * (length + 1) - int(fr["x"])
                fy = oy + int(to["y"]) + dy * (length + 1) - int(fr["y"])
                floor_offsets[f_lvl] = (fx, fy)
                q.append(f_lvl)

    # Place any disconnected floors to the east
    max_x_so_far = 0
    for lvl, fl in floors_by_level.items():
        if lvl in floor_offsets:
            ox, _ = floor_offsets[lvl]
            max_x_so_far = max(max_x_so_far, ox + int(fl["dimensions"]["width"]))
    for lvl, fl in floors_by_level.items():
        if lvl not in floor_offsets:
            floor_offsets[lvl] = (max_x_so_far + 1, 0)
            max_x_so_far += int(fl["dimensions"]["width"]) + 1

    raw_tiles: dict[tuple[int, int, int], TileSpec] = {}
    victims: list[VictimSpec] = []
    surface_map = {
        "standard": "white",
        "silver": "silver",
        "black": "black",
        "blue": "blue",
        "red": "red",
    }

    for lvl, fl in floors_by_level.items():
        ox, oy = floor_offsets[lvl]
        elev_m = float(fl.get("elevation_mm", 0.0)) * 0.001
        w = int(fl["dimensions"]["width"])
        h = int(fl["dimensions"]["height"])
        cell_lookup = {(int(c["x"]), int(c["y"])): c for c in fl.get("cells", [])}

        for ly in range(h):
            for lx in range(w):
                c = cell_lookup.get((lx, ly), {})
                if c.get("type", "normal") == "void":
                    continue
                gx, gy = ox + lx, oy + ly
                surf = surface_map.get(c.get("surface", "standard"), "white")

                sb = None
                if c.get("speed_bump"):
                    sb_raw = c["speed_bump"]
                    sb = SpeedBumpSpec(
                        height_m=float(sb_raw.get("height_mm", 15)) * 0.001,
                        orientation=str(sb_raw.get("orientation", "E-W")),
                    )

                obstacles = []
                for ob in c.get("obstacles", []):
                    pos = ob.get("pos", {"x": 0.5, "y": 0.5})
                    obstacles.append(
                        ObstacleSpec(
                            shape=str(ob.get("shape", "cylinder")),
                            pos_xy=(float(pos["x"]), float(pos["y"])),
                            radius_m=float(ob.get("radius_mm", 35)) * 0.001,
                            width_m=float(ob.get("width_mm", 60)) * 0.001,
                            depth_m=float(ob.get("depth_mm", 60)) * 0.001,
                            height_m=float(ob.get("height_mm", 150)) * 0.001,
                        )
                    )

                walls_dict: dict[CardinalDir, bool] = {
                    "north": False, "east": False, "south": False, "west": False
                }
                raw_walls = c.get("walls", {})
                for k_card, w_obj in raw_walls.items():
                    c_dir = _DIR_MAP.get(k_card)
                    if c_dir is None:
                        continue
                    is_solid = w_obj.get("type", "open") == "solid"
                    walls_dict[c_dir] = is_solid

                    for v_idx, v_obj in enumerate(w_obj.get("victims", [])):
                        v_cat = v_obj["category"]
                        v_state = v_obj.get("state", "unharmed")
                        wpos = v_obj.get("wall_pos", {"x": 0.5, "y": 0.64})
                        along_m = (float(wpos["x"]) - 0.5) * s_m
                        mount_y_m = float(wpos["y"]) * h_m
                        protr_m = max(0.0008, float(v_obj.get("protrusion_mm", 1.0)) * 0.001)
                        v_id = str(v_obj.get("id", f"v_{gx}_{gy}_{c_dir}_{v_idx}"))

                        if v_cat == "smiley":
                            sm = v_obj.get("smiley", {})
                            diam_m = float(sm.get("diameter_mm", 40)) * 0.001
                            rot_deg = float(sm.get("rotation_deg", 0.0))
                            col_str = str(sm.get("color", "black")).lower()
                            stroke_hex = (
                                col_str if col_str.startswith("#")
                                else _STROKE_COLOR_MAP.get(col_str, "#111111")
                            )
                            subtype = sm.get("fake_style") or {
                                "unharmed": "happy",
                                "stable": "neutral",
                                "harmed": "sad",
                                "fake": "fake_empty",
                            }.get(v_state, "happy")
                            victims.append(
                                VictimSpec(
                                    id=v_id,
                                    col=gx,
                                    row=gy,
                                    wall_side=c_dir,
                                    type="smiley",
                                    subtype=subtype,
                                    elevation_level=lvl,
                                    offset_xy=(along_m, 0.0),
                                    rotation_deg=rot_deg,
                                    scale=1.0,
                                    diameter_m=diam_m,
                                    mount_y_m=mount_y_m,
                                    protrusion_m=protr_m,
                                    style=SmileyStyle(
                                        stroke_color=stroke_hex,
                                        stroke_width=float(sm.get("stroke_width", 5.0)),
                                        bg_color=str(sm.get("bg_color", "#f7f7f7")),
                                        eye_shape=sm.get("eye_shape", "oval"),
                                    ),
                                )
                            )
                        else:
                            cg = v_obj.get("cognitive", {})
                            diam_m = float(cg.get("outer_diameter_mm", 50)) * 0.001
                            rings_raw = cg.get("rings", ["red", "yellow", "green", "blue", "black"])
                            rings_hex = [
                                r if str(r).startswith("#") else _RING_COLOR_MAP.get(str(r).lower(), "#212121")
                                for r in rings_raw
                            ]
                            c_sub = cg.get("fake_style") or v_state
                            victims.append(
                                VictimSpec(
                                    id=v_id,
                                    col=gx,
                                    row=gy,
                                    wall_side=c_dir,
                                    type="cognitive",
                                    subtype=c_sub,
                                    elevation_level=lvl,
                                    offset_xy=(along_m, 0.0),
                                    rotation_deg=0.0,
                                    scale=1.0,
                                    diameter_m=diam_m,
                                    mount_y_m=mount_y_m,
                                    protrusion_m=protr_m,
                                    rings=rings_hex,
                                )
                            )

                raw_tiles[(gx, gy, lvl)] = TileSpec(
                    col=gx,
                    row=gy,
                    floor=surf,
                    elevation_level=lvl,
                    elevation_m=elev_m,
                    ramp_end_elevation_m=elev_m,
                    hazard_zone=bool(c.get("hazard_zone", False)),
                    debris=bool(c.get("debris", False)),
                    speed_bump=sb,
                    obstacles=obstacles,
                    walls=walls_dict,
                )

    # Mirror solid walls onto adjacent cells on the same floor level (without duplicating victims)
    for (gx, gy, lvl), tile in list(raw_tiles.items()):
        for d, has_w in tile.walls.items():
            if not has_w:
                continue
            dx, dy = _DIR_DELTA[d]
            nb = raw_tiles.get((gx + dx, gy + dy, lvl))
            if nb is not None:
                nb.walls[_OPPOSITE_DIR[d]] = True

    # Add ramp / stairs connection tiles and record open portal edges
    portal_edges: set[tuple[int, int, int, CardinalDir]] = set()
    for conn in connections:
        fr = conn["from"]
        to = conn["to"]
        f_lvl, t_lvl = int(fr["floor"]), int(to["floor"])
        if f_lvl not in floor_offsets or t_lvl not in floor_offsets:
            continue
        fox, foy = floor_offsets[f_lvl]
        tox, toy = floor_offsets[t_lvl]
        f_dir = _DIR_MAP.get(fr.get("exit_dir", "E"), "east")
        t_dir = _DIR_MAP.get(to.get("entry_dir", "W"), "west")
        portal_edges.add((fox + int(fr["x"]), foy + int(fr["y"]), f_lvl, f_dir))
        portal_edges.add((tox + int(to["x"]), toy + int(to["y"]), t_lvl, t_dir))
        f_elev = float(floors_by_level[f_lvl].get("elevation_mm", 0.0)) * 0.001
        t_elev = float(floors_by_level[t_lvl].get("elevation_mm", 0.0)) * 0.001
        length = max(1, int(conn.get("length_tiles", 1)))
        d_card = f_dir
        dx, dy = _DIR_DELTA[d_card]
        sb = None
        if conn.get("speed_bump"):
            sb = SpeedBumpSpec(
                height_m=float(conn["speed_bump"].get("height_mm", 15)) * 0.001,
                orientation=str(conn["speed_bump"].get("orientation", "N-S")),
            )

        # Ensure portal entrance/exit walls are open
        fr_tile = raw_tiles.get((fox + int(fr["x"]), foy + int(fr["y"]), f_lvl))
        if fr_tile is not None:
            fr_tile.walls[f_dir] = False
        to_tile = raw_tiles.get((tox + int(to["x"]), toy + int(to["y"]), t_lvl))
        if to_tile is not None:
            to_tile.walls[t_dir] = False

        for step in range(1, length + 1):
            rx = fox + int(fr["x"]) + dx * step
            ry = foy + int(fr["y"]) + dy * step
            # Keep normal Ground Floor tile under ramp, just open its entry face at step 1
            if step == 1:
                under = raw_tiles.get((rx, ry, f_lvl))
                if under is not None:
                    under.walls[_OPPOSITE_DIR[f_dir]] = False
            t0 = (step - 1) / length
            t1 = step / length
            e0 = f_elev + (t_elev - f_elev) * t0
            e1 = f_elev + (t_elev - f_elev) * t1
            side_walls: dict[CardinalDir, bool] = {
                "north": d_card in ("east", "west"),
                "south": d_card in ("east", "west"),
                "east": d_card in ("north", "south"),
                "west": d_card in ("north", "south"),
            }
            raw_tiles[(rx, ry, 100 + f_lvl)] = TileSpec(
                col=rx,
                row=ry,
                floor="ramp",
                elevation_level=f_lvl,
                elevation_m=e0,
                ramp_end_elevation_m=e1,
                ramp_direction=d_card,
                hazard_zone=bool(conn.get("hazard_zone", False)),
                speed_bump=sb if step == 1 else None,
                walls=side_walls,
            )

    # Enforce solid outer perimeter walls (Sec. 4.1) on each floor level (except portal edges)
    for (gx, gy, lvl), tile in raw_tiles.items():
        if tile.floor == "ramp":
            continue
        for d, (dx, dy) in _DIR_DELTA.items():
            if (gx, gy, lvl, d) in portal_edges:
                continue
            nb = raw_tiles.get((gx + dx, gy + dy, lvl))
            if nb is None:
                tile.walls[d] = True

    # Normalize grid to non-negative (0..cols-1, 0..rows-1)
    min_c = min(c for c, _, _ in raw_tiles) if raw_tiles else 0
    min_r = min(r for _, r, _ in raw_tiles) if raw_tiles else 0
    tiles: dict[tuple[int, int, int], TileSpec] = {}
    max_c, max_r, max_lvl = 0, 0, 0
    for (c, r, lvl_key), t in raw_tiles.items():
        nc, nr = c - min_c, r - min_r
        t.col, t.row = nc, nr
        tiles[(nc, nr, lvl_key)] = t
        max_c = max(max_c, nc)
        max_r = max(max_r, nr)
        if t.floor != "ramp":
            max_lvl = max(max_lvl, t.elevation_level)
    for v in victims:
        v.col -= min_c
        v.row -= min_r

    sox, soy = floor_offsets[start_floor]
    spawn = SpawnSpec(
        col=sox + int(start_info["x"]) - min_c,
        row=soy + int(start_info["y"]) - min_r,
        heading_deg=_ORIENT_HEADING_DEG.get(start_info.get("orientation", "E"), 90.0),
    )

    return MazeData(
        schema_version=str(data.get("format_version", "2027.1.0")),
        name=str(meta.get("name", "RCJMaze 2027")),
        settings=settings,
        cols=max_c + 1,
        rows=max_r + 1,
        tiles=tiles,
        victims=victims,
        spawn=spawn,
        max_level=max_lvl,
    )


def load_maze(path: str | Path) -> MazeData:
    """Load either canonical RCJ JSON (v1.0) or RCJMaze 2027.1 (.rcjmaze.json)."""
    return maze_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def maze_format(data: dict) -> str:
    """``"2027"`` for RCJMaze 2027.1 documents, ``"v1"`` for the canonical v1.0 JSON."""
    return "2027" if "format_version" in data and "environment" in data else "v1"


def maze_from_dict(data: dict) -> MazeData:
    """Parse an already decoded maze document (either format)."""
    if maze_format(data) == "2027":
        return _load_rcjmaze_2027(data)

    raw_settings = data.get("settings", {})
    settings = MazeSettings(
        tile_size_m=float(raw_settings.get("tile_size_m", 0.30)),
        wall_height_m=float(raw_settings.get("wall_height_m", 0.15)),
        wall_thickness_m=float(raw_settings.get("wall_thickness_m", 0.02)),
        ramp_elevation_m=float(raw_settings.get("ramp_elevation_m", 0.08)),
    )

    cols = int(data["grid"]["cols"])
    rows = int(data["grid"]["rows"])

    tiles: dict[tuple[int, int, int], TileSpec] = {}
    for t in data.get("tiles", []):
        col = int(t["col"])
        row = int(t["row"])
        elev_lvl = int(t.get("elevation_level", 0))
        elev_m = float(t["elevation_m"]) if "elevation_m" in t else elev_lvl * settings.ramp_elevation_m
        w = t.get("walls", {})
        sb_raw = t.get("speed_bump")
        tiles[(col, row, int(t.get("layer", elev_lvl)))] = TileSpec(
            col=col,
            row=row,
            floor=t.get("floor", "white"),
            elevation_level=elev_lvl,
            elevation_m=elev_m,
            ramp_end_elevation_m=float(t.get("ramp_end_elevation_m", elev_m + settings.ramp_elevation_m)),
            ramp_direction=t.get("ramp_direction"),
            hazard_zone=bool(t.get("hazard_zone", False)),
            debris=bool(t.get("debris", False)),
            speed_bump=(
                SpeedBumpSpec(
                    height_m=float(sb_raw.get("height_m", 0.015)), orientation=str(sb_raw.get("orientation", "E-W"))
                )
                if sb_raw
                else None
            ),
            obstacles=[
                ObstacleSpec(
                    shape=str(o.get("shape", "cylinder")),
                    pos_xy=(float(o.get("pos_xy", (0.5, 0.5))[0]), float(o.get("pos_xy", (0.5, 0.5))[1])),
                    radius_m=float(o.get("radius_m", 0.035)),
                    width_m=float(o.get("width_m", 0.06)),
                    depth_m=float(o.get("depth_m", 0.06)),
                    height_m=float(o.get("height_m", 0.15)),
                )
                for o in t.get("obstacles", [])
            ],
            walls={
                "north": bool(w.get("north", False)),
                "east": bool(w.get("east", False)),
                "south": bool(w.get("south", False)),
                "west": bool(w.get("west", False)),
            },
        )

    victims: list[VictimSpec] = []
    for v in data.get("victims", []):
        st = v.get("style", {})
        style = SmileyStyle(
            stroke_color=str(st.get("stroke_color", "#222222")),
            stroke_width=float(st.get("stroke_width", 5.0)),
            bg_color=str(st.get("bg_color", "#f5f5f5")),
            eye_shape=st.get("eye_shape", "oval"),
        )
        off = v.get("offset_xy", [0.0, 0.0])
        victims.append(
            VictimSpec(
                id=str(v["id"]),
                col=int(v["col"]),
                row=int(v["row"]),
                wall_side=v["wall_side"],
                type=v["type"],
                subtype=str(v.get("subtype", "happy")),
                elevation_level=int(v.get("elevation_level", 0)),
                offset_xy=(float(off[0]), float(off[1])),
                rotation_deg=float(v.get("rotation_deg", 0.0)),
                scale=float(v.get("scale", 1.0)),
                diameter_m=float(v.get("diameter_m", 0.055)),
                mount_y_m=(float(v["mount_y_m"]) if v.get("mount_y_m") is not None else None),
                protrusion_m=float(v.get("protrusion_m", 0.0012)),
                style=style,
                rings=list(
                    v.get("rings", ["#d32f2f", "#fbc02d", "#388e3c", "#1976d2", "#212121"])
                ),
            )
        )

    sp = data.get("spawn", {})
    spawn = SpawnSpec(
        col=int(sp.get("col", 0)),
        row=int(sp.get("row", 0)),
        heading_deg=float(sp.get("heading_deg", 0.0)),
    )

    return MazeData(
        schema_version=str(data.get("schema_version", "1.0")),
        name=str(data.get("name", "RCJ Maze")),
        settings=settings,
        cols=cols,
        rows=rows,
        tiles=tiles,
        victims=victims,
        spawn=spawn,
        max_level=max((t.elevation_level for t in tiles.values() if t.floor != "ramp"), default=0),
    )


def maze_data_to_v1_dict(maze: MazeData) -> dict:
    """Serialise ``maze`` as canonical v1.0 JSON (the inverse of :func:`load_maze` for v1.0 files).

    Besides the original v1.0 keys it writes optional extension keys (tile ``layer``/``elevation_m``/
    ``ramp_end_elevation_m``/``hazard_zone``/``debris``/``speed_bump``/``obstacles``, victim ``elevation_level``/
    ``diameter_m``/``mount_y_m``/``protrusion_m``, ``settings.ceiling_clearance_mm``) that older readers ignore,
    so every :class:`MazeData` survives a save/load round trip.
    """
    st = maze.settings
    tiles = []
    for (_, _, layer), t in sorted(maze.tiles.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
        d: dict = {
            "col": t.col,
            "row": t.row,
            "floor": t.floor,
            "elevation_level": t.elevation_level,
            "elevation_m": t.elevation_m,
            "ramp_end_elevation_m": t.ramp_end_elevation_m,
            "walls": dict(t.walls),
        }
        if layer != t.elevation_level:
            d["layer"] = layer
        if t.ramp_direction:
            d["ramp_direction"] = t.ramp_direction
        if t.hazard_zone:
            d["hazard_zone"] = True
        if t.debris:
            d["debris"] = True
        if t.speed_bump is not None:
            d["speed_bump"] = {"height_m": t.speed_bump.height_m, "orientation": t.speed_bump.orientation}
        if t.obstacles:
            d["obstacles"] = [
                {
                    "shape": o.shape, "pos_xy": list(o.pos_xy), "radius_m": o.radius_m, "width_m": o.width_m,
                    "depth_m": o.depth_m, "height_m": o.height_m,
                }
                for o in t.obstacles
            ]
        tiles.append(d)
    victims = []
    for v in maze.victims:
        victims.append(
            {
                "id": v.id, "col": v.col, "row": v.row, "wall_side": v.wall_side, "type": v.type,
                "subtype": v.subtype, "elevation_level": v.elevation_level, "offset_xy": list(v.offset_xy),
                "rotation_deg": v.rotation_deg, "scale": v.scale, "diameter_m": v.diameter_m,
                "mount_y_m": v.mount_y_m, "protrusion_m": v.protrusion_m,
                "style": {
                    "stroke_color": v.style.stroke_color, "stroke_width": v.style.stroke_width,
                    "bg_color": v.style.bg_color, "eye_shape": v.style.eye_shape,
                },
                "rings": list(v.rings),
            }
        )
    return {
        "schema_version": "1.0",
        "name": maze.name,
        "settings": {
            "tile_size_m": st.tile_size_m, "wall_height_m": st.wall_height_m,
            "wall_thickness_m": st.wall_thickness_m, "ramp_elevation_m": st.ramp_elevation_m,
            "ceiling_clearance_mm": st.ceiling_clearance_mm,
        },
        "grid": {"cols": maze.cols, "rows": maze.rows},
        "tiles": tiles,
        "victims": victims,
        "spawn": {"col": maze.spawn.col, "row": maze.spawn.row, "heading_deg": maze.spawn.heading_deg},
    }
