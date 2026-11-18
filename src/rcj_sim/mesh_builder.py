"""3D geometry builders for the RCJ maze, victims, and compact CM5 robot."""

from __future__ import annotations
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import numpy as np
from .maze_schema import CardinalDir, MazeData, TileSpec, VictimSpec


@dataclass
class MeshData:
    """Interleaved float32 vertex buffer: pos(3), normal(3), uv(2), tangent(3)."""

    vertices: np.ndarray  # (N, 11) float32
    indices: np.ndarray   # (M,) uint32


@dataclass
class WallAABB:
    min_x: float
    min_z: float
    max_x: float
    max_z: float
    elevation_y: float


def _append_quad(
    verts: list[list[float]],
    inds: list[int],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    normal: tuple[float, float, float],
    tangent: tuple[float, float, float],
    uv0: tuple[float, float] = (0.0, 0.0),
    uv1: tuple[float, float] = (1.0, 0.0),
    uv2: tuple[float, float] = (1.0, 1.0),
    uv3: tuple[float, float] = (0.0, 1.0),
) -> None:
    """Append a CCW quad (p0->p1->p2->p3) to vertex/index lists."""
    base = len(verts)
    verts.append([*p0, *normal, *uv0, *tangent])
    verts.append([*p1, *normal, *uv1, *tangent])
    verts.append([*p2, *normal, *uv2, *tangent])
    verts.append([*p3, *normal, *uv3, *tangent])
    inds.extend([base, base + 1, base + 2, base, base + 2, base + 3])


def _append_box(
    verts: list[list[float]],
    inds: list[int],
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
    uv_scale: tuple[float, float] = (1.0, 1.0),
    uv_offset: tuple[float, float] = (0.0, 0.0),
) -> None:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz
    u, v = uv_scale
    ou, ov = uv_offset

    # +Z (South)
    _append_quad(verts, inds, (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
                 (0, 0, 1), (1, 0, 0), (ou, ov), (ou + u, ov), (ou + u, ov + v), (ou, ov + v))
    # -Z (North)
    _append_quad(verts, inds, (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0),
                 (0, 0, -1), (-1, 0, 0), (ou, ov), (ou + u, ov), (ou + u, ov + v), (ou, ov + v))
    # +X (East)
    _append_quad(verts, inds, (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1),
                 (1, 0, 0), (0, 0, -1), (ou, ov), (ou + u, ov), (ou + u, ov + v), (ou, ov + v))
    # -X (West)
    _append_quad(verts, inds, (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0),
                 (-1, 0, 0), (0, 0, 1), (ou, ov), (ou + u, ov), (ou + u, ov + v), (ou, ov + v))
    # +Y (Top)
    _append_quad(verts, inds, (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0),
                 (0, 1, 0), (1, 0, 0), (ou, ov), (ou + u, ov), (ou + u, ov + v), (ou, ov + v))
    # -Y (Bottom)
    _append_quad(verts, inds, (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1),
                 (0, -1, 0), (1, 0, 0), (ou, ov), (ou + u, ov), (ou + u, ov + v), (ou, ov + v))


def _finalize_mesh(verts: list[list[float]], inds: list[int]) -> MeshData:
    if not verts:
        return MeshData(
            vertices=np.zeros((0, 11), dtype=np.float32),
            indices=np.zeros((0,), dtype=np.uint32),
        )
    return MeshData(
        vertices=np.asarray(verts, dtype=np.float32),
        indices=np.asarray(inds, dtype=np.uint32),
    )


def build_floor_meshes(maze: MazeData) -> dict[str, MeshData]:
    """Build floor tile meshes grouped by floor type (including ramps, red hazard tiles, & bumps)."""
    s = maze.settings.tile_size_m
    grouped: dict[str, tuple[list[list[float]], list[int]]] = {
        k: ([], []) for k in ("white", "silver", "blue", "red", "black", "ramp")
    }

    for tile in maze.tiles.values():
        col, row = tile.col, tile.row
        verts, inds = grouped.get(tile.floor, grouped["white"])
        x0, x1 = col * s, (col + 1) * s
        z0, z1 = row * s, (row + 1) * s
        base_y = tile.elevation_m

        if tile.floor == "ramp" and tile.ramp_direction is not None:
            ramp_dh = tile.ramp_end_elevation_m - base_y
            y_nw = y_ne = y_se = y_sw = base_y
            if tile.ramp_direction == "east":
                y_ne += ramp_dh
                y_se += ramp_dh
                n = (-ramp_dh, s, 0.0)
                t = (s, ramp_dh, 0.0)
            elif tile.ramp_direction == "west":
                y_nw += ramp_dh
                y_sw += ramp_dh
                n = (ramp_dh, s, 0.0)
                t = (s, -ramp_dh, 0.0)
            elif tile.ramp_direction == "south":
                y_sw += ramp_dh
                y_se += ramp_dh
                n = (0.0, s, -ramp_dh)
                t = (1.0, 0.0, 0.0)
            else:  # north
                y_nw += ramp_dh
                y_ne += ramp_dh
                n = (0.0, s, ramp_dh)
                t = (1.0, 0.0, 0.0)

            n_len = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
            n_unit = (n[0] / n_len, n[1] / n_len, n[2] / n_len)
            t_len = math.sqrt(t[0] ** 2 + t[1] ** 2 + t[2] ** 2)
            t_unit = (t[0] / t_len, t[1] / t_len, t[2] / t_len)

            _append_quad(
                verts, inds,
                (x0, y_sw, z1), (x1, y_se, z1), (x1, y_ne, z0), (x0, y_nw, z0),
                n_unit, t_unit,
            )
            # Thin 12 mm sloped ramp plank (no deep triangular skirt)
            plank = 0.012
            _append_quad(
                verts, inds,
                (x0, y_nw - plank, z0), (x1, y_ne - plank, z0), (x1, y_se - plank, z1), (x0, y_sw - plank, z1),
                (-n_unit[0], -n_unit[1], -n_unit[2]), t_unit,
            )
            _append_quad(verts, inds, (x0, y_sw - plank, z1), (x1, y_se - plank, z1), (x1, y_se, z1), (x0, y_sw, z1), (0, 0, 1), (1, 0, 0))
            _append_quad(verts, inds, (x1, y_ne - plank, z0), (x0, y_nw - plank, z0), (x0, y_nw, z0), (x1, y_ne, z0), (0, 0, -1), (-1, 0, 0))
            _append_quad(verts, inds, (x1, y_se - plank, z1), (x1, y_ne - plank, z0), (x1, y_ne, z0), (x1, y_se, z1), (1, 0, 0), (0, 0, -1))
            _append_quad(verts, inds, (x0, y_nw - plank, z0), (x0, y_sw - plank, z1), (x0, y_sw, z1), (x0, y_nw, z0), (-1, 0, 0), (0, 0, 1))
        else:
            _append_quad(
                verts, inds,
                (x0, base_y, z1), (x1, base_y, z1), (x1, base_y, z0), (x0, base_y, z0),
                (0.0, 1.0, 0.0), (1.0, 0.0, 0.0),
            )
            if base_y > 0.001:
                # Thin 12 mm elevated platform slab (supported by 20x20 alu extrusion legs below)
                y_bot = base_y - 0.012
                _append_quad(verts, inds, (x0, y_bot, z1), (x1, y_bot, z1), (x1, base_y, z1), (x0, base_y, z1), (0, 0, 1), (1, 0, 0))
                _append_quad(verts, inds, (x1, y_bot, z0), (x0, y_bot, z0), (x0, base_y, z0), (x1, base_y, z0), (0, 0, -1), (-1, 0, 0))
                _append_quad(verts, inds, (x1, y_bot, z1), (x1, y_bot, z0), (x1, base_y, z0), (x1, base_y, z1), (1, 0, 0), (0, 0, -1))
                _append_quad(verts, inds, (x0, y_bot, z0), (x0, y_bot, z1), (x0, base_y, z1), (x0, base_y, z0), (-1, 0, 0), (0, 0, 1))
                _append_quad(verts, inds, (x0, y_bot, z0), (x1, y_bot, z0), (x1, y_bot, z1), (x0, y_bot, z1), (0, -1, 0), (1, 0, 0))

        # Speed bump strip on tile
        if tile.speed_bump is not None:
            sb_h = tile.speed_bump.height_m
            cx, cz = (x0 + x1) * 0.5, (z0 + z1) * 0.5
            bump_y = base_y + (tile.ramp_end_elevation_m - base_y) * 0.5 + sb_h * 0.5
            if tile.speed_bump.orientation == "N-S":
                _append_box(verts, inds, cx, bump_y, cz, 0.025, sb_h, s * 0.85)
            else:
                _append_box(verts, inds, cx, bump_y, cz, s * 0.85, sb_h, 0.025)

    return {k: _finalize_mesh(v, i) for k, (v, i) in grouped.items()}


def _append_sloped_wall(
    verts: list[list[float]],
    inds: list[int],
    x0: float,
    x1: float,
    z0: float,
    z1: float,
    y_start: float,
    y_end: float,
    h: float,
    along_x: bool,
    thickness: float,
) -> None:
    """Append a sloped wall box whose bottom follows y_start..y_end and top is +h."""
    ht = thickness * 0.5
    if along_x:
        # Side faces (+Z, -Z), ends (+X, -X), top (+Y), bottom (-Y)
        za, zb = z0 - ht, z0 + ht
        _append_quad(verts, inds, (x0, y_start, zb), (x1, y_end, zb), (x1, y_end + h, zb), (x0, y_start + h, zb), (0, 0, 1), (1, 0, 0), (0, 0), (0.45, 0), (0.45, 0.45), (0, 0.45))
        _append_quad(verts, inds, (x1, y_end, za), (x0, y_start, za), (x0, y_start + h, za), (x1, y_end + h, za), (0, 0, -1), (-1, 0, 0), (0, 0), (0.45, 0), (0.45, 0.45), (0, 0.45))
        _append_quad(verts, inds, (x0, y_start + h, zb), (x1, y_end + h, zb), (x1, y_end + h, za), (x0, y_start + h, za), (0, 1, 0), (1, 0, 0), (0, 0), (0.45, 0), (0.45, 0.1), (0, 0.1))
        _append_quad(verts, inds, (x1, y_end, zb), (x1, y_end, za), (x1, y_end + h, za), (x1, y_end + h, zb), (1, 0, 0), (0, 0, -1))
        _append_quad(verts, inds, (x0, y_start, za), (x0, y_start, zb), (x0, y_start + h, zb), (x0, y_start + h, za), (-1, 0, 0), (0, 0, 1))
    else:
        xa, xb = x0 - ht, x0 + ht
        _append_quad(verts, inds, (xb, y_start, z1), (xb, y_end, z0), (xb, y_end + h, z0), (xb, y_start + h, z1), (1, 0, 0), (0, 0, -1), (0, 0), (0.45, 0), (0.45, 0.45), (0, 0.45))
        _append_quad(verts, inds, (xa, y_end, z0), (xa, y_start, z1), (xa, y_start + h, z1), (xa, y_end + h, z0), (-1, 0, 0), (0, 0, 1), (0, 0), (0.45, 0), (0.45, 0.45), (0, 0.45))
        _append_quad(verts, inds, (xa, y_start + h, z1), (xb, y_start + h, z1), (xb, y_end + h, z0), (xa, y_end + h, z0), (0, 1, 0), (1, 0, 0), (0, 0), (0.1, 0), (0.1, 0.45), (0, 0.45))
        _append_quad(verts, inds, (xa, y_start, z1), (xb, y_start, z1), (xb, y_start + h, z1), (xa, y_start + h, z1), (0, 0, 1), (1, 0, 0))
        _append_quad(verts, inds, (xb, y_end, z0), (xa, y_end, z0), (xa, y_end + h, z0), (xb, y_end + h, z0), (0, 0, -1), (-1, 0, 0))


def build_walls_mesh(maze: MazeData) -> tuple[MeshData, list[WallAABB]]:
    """Build deduplicated wall panels (and tile obstacles) spanning between 2x2 cm corner posts."""
    s = maze.settings.tile_size_m
    h = maze.settings.wall_height_m
    t = maze.settings.wall_thickness_m
    post_size = 0.02

    verts: list[list[float]] = []
    inds: list[int] = []
    aabbs: list[WallAABB] = []
    seen_edges: set[tuple[str, int, int, int]] = set()

    def add_wall(orient: str, grid_a: int, grid_b: int, elev_mm: int) -> None:
        key = (orient, grid_a, grid_b, elev_mm)
        if key in seen_edges:
            return
        seen_edges.add(key)
        base_y = elev_mm * 0.001
        cy = base_y + h * 0.5
        span = max(0.02, s - post_size)
        u_off = ((grid_a * 0.37 + grid_b * 0.61 + (0.19 if orient == "v" else 0.0)) % 1.0, 0.0)
        if orient == "h":
            cx = (grid_a + 0.5) * s
            cz = grid_b * s
            sx = span
            sz = t
            _append_box(verts, inds, cx, cy, cz, sx, h, sz, uv_scale=(0.45, 0.45), uv_offset=u_off)
            aabbs.append(WallAABB(cx - sx * 0.5, cz - sz * 0.5, cx + sx * 0.5, cz + sz * 0.5, base_y))
        else:
            cx = grid_a * s
            cz = (grid_b + 0.5) * s
            sx = t
            sz = span
            _append_box(verts, inds, cx, cy, cz, sx, h, sz, uv_scale=(0.45, 0.45), uv_offset=u_off)
            aabbs.append(WallAABB(cx - sx * 0.5, cz - sz * 0.5, cx + sx * 0.5, cz + sz * 0.5, base_y))

    for tile in maze.tiles.values():
        col, row = tile.col, tile.row
        if tile.floor == "ramp":
            if tile.ramp_direction is not None:
                e0, e1 = tile.elevation_m, tile.ramp_end_elevation_m
                mid_y = (e0 + e1) * 0.5
                x0 = col * s + post_size * 0.5
                x1 = (col + 1) * s - post_size * 0.5
                z0 = row * s + post_size * 0.5
                z1 = (row + 1) * s - post_size * 0.5
                if tile.ramp_direction in ("east", "west"):
                    ys, ye = (e0, e1) if tile.ramp_direction == "east" else (e1, e0)
                    for ez in (row * s, (row + 1) * s):
                        _append_sloped_wall(verts, inds, x0, x1, ez, ez, ys, ye, h, True, t)
                        aabbs.append(WallAABB(x0, ez - t * 0.5, x1, ez + t * 0.5, mid_y))
                else:
                    ys, ye = (e0, e1) if tile.ramp_direction == "north" else (e1, e0)
                    for ex in (col * s, (col + 1) * s):
                        _append_sloped_wall(verts, inds, ex, ex, z0, z1, ys, ye, h, False, t)
                        aabbs.append(WallAABB(ex - t * 0.5, z0, ex + t * 0.5, z1, mid_y))
            continue
        elev_mm = int(round(tile.elevation_m * 1000.0))
        if tile.walls.get("north"):
            add_wall("h", col, row, elev_mm)
        if tile.walls.get("south"):
            add_wall("h", col, row + 1, elev_mm)
        if tile.walls.get("west"):
            add_wall("v", col, row, elev_mm)
        if tile.walls.get("east"):
            add_wall("v", col + 1, row, elev_mm)

        for ob in tile.obstacles:
            ox = (col + ob.pos_xy[0]) * s
            oz = (row + ob.pos_xy[1]) * s
            oy = tile.elevation_m + ob.height_m * 0.5
            sx = ob.radius_m * 2.0 if ob.shape == "cylinder" else ob.width_m
            sz = ob.radius_m * 2.0 if ob.shape == "cylinder" else ob.depth_m
            _append_box(verts, inds, ox, oy, oz, sx, ob.height_m, sz)
            aabbs.append(WallAABB(ox - sx * 0.5, oz - sz * 0.5, ox + sx * 0.5, oz + sz * 0.5, tile.elevation_m))

    return _finalize_mesh(verts, inds), aabbs


def _load_glb_profile(glb_path: Path, target_height_m: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Load a 20x20 extrusion GLB (meters or mm, Z-extrusion) and convert to meters Y-up."""
    if not glb_path.exists():
        return None
    with open(glb_path, "rb") as f:
        magic, _, _ = struct.unpack("<III", f.read(12))
        if magic != 0x46546C67:
            return None
        json_len, json_type = struct.unpack("<II", f.read(8))
        gltf = json.loads(f.read(json_len))
        bin_len, _ = struct.unpack("<II", f.read(8))
        bin_data = f.read(bin_len)

    prim = gltf["meshes"][0]["primitives"][0]

    def read_acc(acc_idx: int) -> np.ndarray:
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        comp = acc["componentType"]
        atype = acc["type"]
        dtype = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[comp]
        n_comp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
        stride = bv.get("byteStride", 0)
        if stride and stride != np.dtype(dtype).itemsize * n_comp:
            arr = np.empty((count, n_comp), dtype=dtype)
            for i in range(count):
                start = offset + i * stride
                arr[i] = np.frombuffer(bin_data, dtype=dtype, count=n_comp, offset=start)
            return arr
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * n_comp, offset=offset)
        return arr.reshape((count, n_comp)) if n_comp > 1 else arr

    pos_raw = read_acc(prim["attributes"]["POSITION"]).astype(np.float32)
    nrm_raw = read_acc(prim["attributes"]["NORMAL"]).astype(np.float32)
    indices = read_acc(prim["indices"]).astype(np.uint32).ravel()

    # Auto-detect meters vs millimeters from XY footprint (~0.02 m vs ~20 mm)
    xy_span = float(pos_raw[:, 0].max() - pos_raw[:, 0].min())
    xy_scale = 1.0 if xy_span < 0.1 else 0.001

    z_min, z_max = float(pos_raw[:, 2].min()), float(pos_raw[:, 2].max())
    raw_len = max(z_max - z_min, 1e-4)
    pos = np.empty_like(pos_raw)
    pos[:, 0] = pos_raw[:, 0] * xy_scale
    pos[:, 1] = (-pos_raw[:, 2]) * (target_height_m / raw_len)
    pos[:, 1] -= float(pos[:, 1].min())
    pos[:, 2] = pos_raw[:, 1] * xy_scale

    nrm = np.empty_like(nrm_raw)
    nrm[:, 0] = nrm_raw[:, 0]
    nrm[:, 1] = -nrm_raw[:, 2]
    nrm[:, 2] = nrm_raw[:, 1]
    n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(n_len, 1e-6)

    # UVs & tangents for 4K PBR normal/roughness maps
    uv = np.empty((len(pos), 2), dtype=np.float32)
    uv[:, 0] = (pos[:, 0] + pos[:, 2]) * 25.0 + 0.5
    uv[:, 1] = pos[:, 1] / max(target_height_m, 1e-4)

    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    tan = np.cross(nrm, up)
    t_len = np.linalg.norm(tan, axis=1, keepdims=True)
    fallback = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    tan = np.where(t_len > 1e-4, tan / np.maximum(t_len, 1e-6), fallback)

    verts = np.hstack([pos, nrm, uv, tan]).astype(np.float32)
    return verts, indices


def _load_step_profile(root_dir: Path, target_height_m: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Tessellate assets/models/PROFILE_20_20.STEP via cascadio (cached in .cache/)."""
    models_dir = root_dir / "assets" / "models"
    step_path = models_dir / "PROFILE_20_20.STEP"
    if step_path.exists():
        cache_dir = root_dir / ".cache"
        cache_dir.mkdir(exist_ok=True)
        cached_glb = cache_dir / "profile_20_20_opt.glb"
        if not cached_glb.exists() or step_path.stat().st_mtime > cached_glb.stat().st_mtime:
            import cascadio
            cascadio.step_to_glb(str(step_path), str(cached_glb), tol_linear=0.01, tol_angular=0.5)
        res = _load_glb_profile(cached_glb, target_height_m)
        if res is not None:
            return res
    return _load_glb_profile(models_dir / "aluminium_profile_2020.glb", target_height_m)


def build_alu_posts_mesh(maze: MazeData) -> tuple[MeshData, list[WallAABB]]:
    """Build 2cm x 2cm (2020) aluminum extrusion posts at all 4 corners of every tile."""
    s = maze.settings.tile_size_m
    h = maze.settings.wall_height_m
    ramp_h = maze.settings.ramp_elevation_m
    post_size = 0.02
    half_p = post_size * 0.5

    root_dir = Path(__file__).resolve().parents[2]
    glb_template = _load_step_profile(root_dir, h)

    if glb_template is not None:
        tpl_v, tpl_i = glb_template
        all_v: list[np.ndarray] = []
        all_i: list[np.ndarray] = []
        aabbs: list[WallAABB] = []
        seen_corners: set[tuple[int, int, int]] = set()
        v_offset = 0

        seen_legs: set[tuple[int, int, int]] = set()
        for tile in maze.tiles.values():
            col, row = tile.col, tile.row
            if tile.floor == "ramp" and tile.ramp_direction is not None:
                e0, e1 = tile.elevation_m, tile.ramp_end_elevation_m
                for dc in (0, 1):
                    for dr in (0, 1):
                        if tile.ramp_direction == "east":
                            cy_top = e1 if dc == 1 else e0
                        elif tile.ramp_direction == "west":
                            cy_top = e0 if dc == 1 else e1
                        elif tile.ramp_direction == "south":
                            cy_top = e1 if dr == 1 else e0
                        else:
                            cy_top = e0 if dr == 1 else e1
                        top_mm = int(round(cy_top * 1000.0))
                        cx, cz = (col + dc) * s, (row + dr) * s
                        if (col + dc, row + dr, top_mm) not in seen_corners:
                            seen_corners.add((col + dc, row + dr, top_mm))
                            post_v = tpl_v.copy()
                            post_v[:, 0] += cx
                            post_v[:, 1] += cy_top
                            post_v[:, 2] += cz
                            all_v.append(post_v)
                            all_i.append(tpl_i + v_offset)
                            v_offset += len(tpl_v)
                        if cy_top > 0.015 and (col + dc, row + dr, top_mm) not in seen_legs:
                            seen_legs.add((col + dc, row + dr, top_mm))
                            leg_v = tpl_v.copy()
                            leg_v[:, 0] += cx
                            leg_v[:, 1] *= cy_top / max(h, 1e-4)
                            leg_v[:, 2] += cz
                            all_v.append(leg_v)
                            all_i.append(tpl_i + v_offset)
                            v_offset += len(tpl_v)
                continue
            elev_mm = int(round(tile.elevation_m * 1000.0))
            base_y = tile.elevation_m
            for dc in (0, 1):
                for dr in (0, 1):
                    key = (col + dc, row + dr, elev_mm)
                    if key in seen_corners:
                        continue
                    seen_corners.add(key)
                    cx = (col + dc) * s
                    cz = (row + dr) * s
                    inst_v = tpl_v.copy()
                    inst_v[:, 0] += cx
                    inst_v[:, 1] += base_y
                    inst_v[:, 2] += cz
                    all_v.append(inst_v)
                    all_i.append(tpl_i + v_offset)
                    v_offset += len(tpl_v)
                    aabbs.append(WallAABB(cx - half_p, cz - half_p, cx + half_p, cz + half_p, base_y))

                    # Support extrusion leg from ground (y=0) up to elevated platform
                    if base_y > 0.001 and (col + dc, row + dr, elev_mm) not in seen_legs:
                        seen_legs.add((col + dc, row + dr, elev_mm))
                        leg_v = tpl_v.copy()
                        leg_v[:, 0] += cx
                        leg_v[:, 1] *= base_y / max(h, 1e-4)
                        leg_v[:, 2] += cz
                        all_v.append(leg_v)
                        all_i.append(tpl_i + v_offset)
                        v_offset += len(tpl_v)

        if not all_v:
            return _finalize_mesh([], []), aabbs
        return MeshData(vertices=np.vstack(all_v), indices=np.concatenate(all_i)), aabbs

    verts: list[list[float]] = []
    inds: list[int] = []
    aabbs = []
    seen_corners = set()

    for tile in maze.tiles.values():
        col, row = tile.col, tile.row
        if tile.floor == "ramp":
            if tile.ramp_direction is not None:
                e0, e1 = tile.elevation_m, tile.ramp_end_elevation_m
                mid_y = (e0 + e1) * 0.5
                x0 = col * s + post_size * 0.5
                x1 = (col + 1) * s - post_size * 0.5
                z0 = row * s + post_size * 0.5
                z1 = (row + 1) * s - post_size * 0.5
                if tile.ramp_direction in ("east", "west"):
                    ys, ye = (e0, e1) if tile.ramp_direction == "east" else (e1, e0)
                    for ez in (row * s, (row + 1) * s):
                        _append_sloped_wall(verts, inds, x0, x1, ez, ez, ys, ye, h, True, t)
                        aabbs.append(WallAABB(x0, ez - t * 0.5, x1, ez + t * 0.5, mid_y))
                else:
                    ys, ye = (e0, e1) if tile.ramp_direction == "north" else (e1, e0)
                    for ex in (col * s, (col + 1) * s):
                        _append_sloped_wall(verts, inds, ex, ex, z0, z1, ys, ye, h, False, t)
                        aabbs.append(WallAABB(ex - t * 0.5, z0, ex + t * 0.5, z1, mid_y))
            continue
        elev_mm = int(round(tile.elevation_m * 1000.0))
        base_y = tile.elevation_m
        cy = base_y + h * 0.5
        for dc in (0, 1):
            for dr in (0, 1):
                key = (col + dc, row + dr, elev_mm)
                if key in seen_corners:
                    continue
                seen_corners.add(key)
                cx = (col + dc) * s
                cz = (row + dr) * s
                _append_box(verts, inds, cx, cy, cz, post_size, h, post_size, uv_scale=(1.0, 1.0))
                aabbs.append(WallAABB(cx - half_p, cz - half_p, cx + half_p, cz + half_p, base_y))

    return _finalize_mesh(verts, inds), aabbs


def build_victim_mesh(maze: MazeData, victim: VictimSpec) -> MeshData:
    """Build a wall-mounted victim card quad (proud by 1.2 mm of the wall inner face)."""
    s = maze.settings.tile_size_m
    half_t = maze.settings.wall_thickness_m * 0.5
    tile: TileSpec | None = maze.tiles.get((victim.col, victim.row, victim.elevation_level))
    if tile is None:
        tile = next((t for t in maze.tiles.values() if t.col == victim.col and t.row == victim.row), None)
    base_y = tile.elevation_m if tile else 0.0

    card_half = (victim.diameter_m * 0.5) * victim.scale
    mount_y = base_y + (victim.mount_y_m if victim.mount_y_m is not None else 0.070) + victim.offset_xy[1]
    along_off = victim.offset_xy[0]
    eps = half_t + max(0.0008, victim.protrusion_m)

    cx_tile = (victim.col + 0.5) * s
    cz_tile = (victim.row + 0.5) * s

    # Determine card center, normal, right (u) axis, and up (v) axis in world space
    side: CardinalDir = victim.wall_side
    if side == "north":
        center = np.array([cx_tile + along_off, mount_y, victim.row * s + eps], dtype=np.float32)
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    elif side == "south":
        center = np.array([cx_tile - along_off, mount_y, (victim.row + 1) * s - eps], dtype=np.float32)
        normal = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        right = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    elif side == "west":
        center = np.array([victim.col * s + eps, mount_y, cz_tile - along_off], dtype=np.float32)
        normal = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        right = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    else:  # east
        center = np.array([(victim.col + 1) * s - eps, mount_y, cz_tile + along_off], dtype=np.float32)
        normal = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        right = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    rad = math.radians(victim.rotation_deg)
    c, sn = math.cos(rad), math.sin(rad)
    r_rot = right * c + up * sn
    u_rot = -right * sn + up * c

    p0 = tuple((center - r_rot * card_half - u_rot * card_half).tolist())
    p1 = tuple((center + r_rot * card_half - u_rot * card_half).tolist())
    p2 = tuple((center + r_rot * card_half + u_rot * card_half).tolist())
    p3 = tuple((center - r_rot * card_half + u_rot * card_half).tolist())

    verts: list[list[float]] = []
    inds: list[int] = []
    _append_quad(
        verts, inds,
        p0, p1, p2, p3,
        tuple(normal.tolist()),
        tuple(r_rot.tolist()),
        uv0=(0.0, 1.0), uv1=(1.0, 1.0), uv2=(1.0, 0.0), uv3=(0.0, 0.0),
    )
    return _finalize_mesh(verts, inds)


def _load_step_robot(root_dir: Path) -> list[tuple[MeshData, tuple[int, int, int], float]] | None:
    """Tessellate assets/models/robot.step via cascadio and group primitives by CAD material."""
    step_path = root_dir / "assets" / "models" / "robot.step"
    if not step_path.exists():
        return None
    cache_dir = root_dir / ".cache"
    cache_dir.mkdir(exist_ok=True)
    cached_glb = cache_dir / "robot_step.glb"
    if not cached_glb.exists() or step_path.stat().st_mtime > cached_glb.stat().st_mtime:
        import cascadio
        cascadio.step_to_glb(str(step_path), str(cached_glb), tol_linear=0.01, tol_angular=0.5)

    with open(cached_glb, "rb") as f:
        magic, _, _ = struct.unpack("<III", f.read(12))
        if magic != 0x46546C67:
            return None
        json_len, _ = struct.unpack("<II", f.read(8))
        gltf = json.loads(f.read(json_len))
        _, _ = struct.unpack("<II", f.read(8))
        bin_data = f.read()

    def read_acc(acc_idx: int) -> np.ndarray:
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        comp = acc["componentType"]
        atype = acc["type"]
        dtype = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[comp]
        n_comp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
        stride = bv.get("byteStride", 0)
        if stride and stride != np.dtype(dtype).itemsize * n_comp:
            arr = np.empty((count, n_comp), dtype=dtype)
            for i in range(count):
                arr[i] = np.frombuffer(bin_data, dtype=dtype, count=n_comp, offset=offset + i * stride)
            return arr
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * n_comp, offset=offset)
        return arr.reshape((count, n_comp)) if n_comp > 1 else arr

    # First pass: collect all positions to find global min_z (wheel bottom) and center Y_step
    grouped_v: dict[int, list[np.ndarray]] = {}
    grouped_i: dict[int, list[np.ndarray]] = {}
    grouped_off: dict[int, int] = {}
    all_mins: list[np.ndarray] = []
    all_maxs: list[np.ndarray] = []

    raw_prims: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_raw = read_acc(prim["attributes"]["POSITION"]).astype(np.float32)
            nrm_raw = read_acc(prim["attributes"]["NORMAL"]).astype(np.float32)
            inds = read_acc(prim["indices"]).astype(np.uint32).ravel()
            mat_idx = int(prim.get("material", 0))
            all_mins.append(pos_raw.min(axis=0))
            all_maxs.append(pos_raw.max(axis=0))
            raw_prims.append((mat_idx, pos_raw, nrm_raw, inds))

    if not raw_prims:
        return None

    g_min = np.min(all_mins, axis=0)
    g_max = np.max(all_maxs, axis=0)
    cx_step = float((g_min[0] + g_max[0]) * 0.5)
    cy_step = float((g_min[1] + g_max[1]) * 0.5)
    min_z_step = float(g_min[2])

    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    fallback = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    for mat_idx, pos_raw, nrm_raw, inds in raw_prims:
        # STEP (+X left when facing -Y, -Y forward, +Z up) -> Robot Y-up (+X left, +Y up, +Z forward)
        # Determinant = +1 (proper rotation, preserves CCW outward triangle winding).
        pos = np.empty_like(pos_raw)
        pos[:, 0] = pos_raw[:, 0] - cx_step
        pos[:, 1] = pos_raw[:, 2] - min_z_step
        pos[:, 2] = -(pos_raw[:, 1] - cy_step)

        nrm = np.empty_like(nrm_raw)
        nrm[:, 0] = nrm_raw[:, 0]
        nrm[:, 1] = nrm_raw[:, 2]
        nrm[:, 2] = -nrm_raw[:, 1]
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)

        uv = np.zeros((len(pos), 2), dtype=np.float32)
        tan = np.cross(nrm, up)
        t_len = np.linalg.norm(tan, axis=1, keepdims=True)
        tan = np.where(t_len > 1e-4, tan / np.maximum(t_len, 1e-6), fallback)
        verts = np.hstack([pos, nrm, uv, tan]).astype(np.float32)

        off = grouped_off.get(mat_idx, 0)
        grouped_v.setdefault(mat_idx, []).append(verts)
        grouped_i.setdefault(mat_idx, []).append(inds + off)
        grouped_off[mat_idx] = off + len(verts)

    mats = gltf.get("materials", [])
    out: list[tuple[MeshData, tuple[int, int, int], float]] = []
    # Material overrides for STEP CAD export: military green chassis + black rubber wheels
    mat_overrides: dict[int, tuple[tuple[int, int, int], float]] = {
        5: ((74, 90, 56), 0.55),   # Main chassis / bumper -> military green
        7: ((56, 70, 42), 0.55),   # Structural mounts / holders -> dark military green
        8: ((24, 26, 28), 0.85),   # Wheels (Part 60..63) -> matte black rubber
    }
    for mat_idx, v_list in grouped_v.items():
        if mat_idx in mat_overrides:
            rgb, rough = mat_overrides[mat_idx]
        else:
            base_col = [0.6, 0.6, 0.6, 1.0]
            if 0 <= mat_idx < len(mats):
                base_col = mats[mat_idx].get("pbrMetallicRoughness", {}).get("baseColorFactor", base_col)
            # Convert linear GLTF baseColorFactor -> sRGB uint8
            rgb = tuple(int(round((max(0.0, min(1.0, c)) ** (1.0 / 2.2)) * 255.0)) for c in base_col[:3])
            rough = 0.42 if max(rgb) > 90 else 0.72
        mesh_data = MeshData(vertices=np.vstack(v_list), indices=np.concatenate(grouped_i[mat_idx]))
        out.append((mesh_data, rgb, rough))
    return out


def build_robot_meshes() -> list[tuple[MeshData, tuple[int, int, int], float]]:
    """Build robot meshes from assets/models/robot.step (fallback to compact box chassis)."""
    root_dir = Path(__file__).resolve().parents[2]
    step_parts = _load_step_robot(root_dir)
    if step_parts is not None:
        return step_parts

    chassis_v: list[list[float]] = []
    chassis_i: list[int] = []
    _append_box(chassis_v, chassis_i, 0.0, 0.055, 0.0, 0.155, 0.072, 0.155)
    _append_box(chassis_v, chassis_i, 0.0, 0.095, -0.01, 0.10, 0.010, 0.09)

    dark_v: list[list[float]] = []
    dark_i: list[int] = []
    for wx in (-0.082, 0.082):
        for wz in (-0.048, 0.048):
            _append_box(dark_v, dark_i, wx, 0.026, wz, 0.016, 0.052, 0.052)
    _append_box(dark_v, dark_i, -0.078, 0.070, 0.0, 0.014, 0.022, 0.024)
    _append_box(dark_v, dark_i, 0.078, 0.070, 0.0, 0.014, 0.022, 0.024)

    accent_v: list[list[float]] = []
    accent_i: list[int] = []
    _append_box(accent_v, accent_i, 0.0, 0.093, 0.062, 0.09, 0.008, 0.016)
    _append_box(accent_v, accent_i, -0.080, 0.052, 0.0, 0.006, 0.008, 0.045)
    _append_box(accent_v, accent_i, 0.080, 0.052, 0.0, 0.006, 0.008, 0.045)

    return [
        (_finalize_mesh(chassis_v, chassis_i), (45, 118, 210), 0.38),
        (_finalize_mesh(dark_v, dark_i), (28, 30, 34), 0.72),
        (_finalize_mesh(accent_v, accent_i), (245, 248, 255), 0.20),
    ]
