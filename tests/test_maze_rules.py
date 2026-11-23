"""RCJ 2027 rules validator (``core/maze_rules.py``): a clean base maze passes, each rule has a negative case."""

from __future__ import annotations

import copy
from collections.abc import Callable

import pytest

from rcj_sim.core.maze_generator import GeneratorConfig, generate_rcjmaze_2027
from rcj_sim.core.maze_rules import Issue, validate_maze
from rcj_sim.core.maze_schema import (
    MazeData,
    MazeSettings,
    ObstacleSpec,
    SpawnSpec,
    SpeedBumpSpec,
    TileSpec,
    VictimSpec,
    maze_from_dict,
)

N, E, S, W = "north", "east", "south", "west"
SIZE = 3


def base_maze() -> MazeData:
    """3x3 open room, outer walls closed, start (0,0) white, one silver tile, no victims: zero issues."""
    tiles: dict[tuple[int, int, int], TileSpec] = {}
    for r in range(SIZE):
        for c in range(SIZE):
            walls = {N: r == 0, S: r == SIZE - 1, W: c == 0, E: c == SIZE - 1}
            tiles[(c, r, 0)] = TileSpec(
                col=c, row=r, floor="silver" if (c, r) == (2, 2) else "white", walls=walls,
                ramp_end_elevation_m=0.0,
            )
    return MazeData(
        schema_version="2027.1.0", name="base",
        settings=MazeSettings(tile_size_m=0.28, wall_height_m=0.125, wall_thickness_m=0.02),
        cols=SIZE, rows=SIZE, tiles=tiles, victims=[], spawn=SpawnSpec(0, 0, 90.0),
    )


def victim(**kw) -> VictimSpec:
    d = dict(
        id="v1", col=1, row=0, wall_side=N, type="smiley", subtype="happy", offset_xy=(0.0, 0.0),
        diameter_m=0.04, mount_y_m=0.0975, protrusion_m=0.001,
    )
    d.update(kw)
    return VictimSpec(**d)


def codes(m: MazeData) -> set[str]:
    return {i.code for i in validate_maze(m)}


def severity(m: MazeData, code: str) -> str:
    return next(i.severity for i in validate_maze(m) if i.code == code)


def test_base_maze_is_clean() -> None:
    assert validate_maze(base_maze()) == []


# -- one mutator per rule: (code, mutate(maze)) ------------------------------------------------------------------


def m_empty(m: MazeData) -> None:
    m.tiles.clear()


def m_start_missing(m: MazeData) -> None:
    m.spawn = SpawnSpec(9, 9, 0.0)


def m_start_not_white(m: MazeData) -> None:
    m.tiles[(0, 0, 0)].floor = "blue"


def m_start_hazard(m: MazeData) -> None:
    m.tiles[(0, 0, 0)].hazard_zone = True


def m_start_on_ramp(m: MazeData) -> None:
    m.tiles[(0, 0, 100)] = TileSpec(0, 0, floor="ramp", ramp_direction=E, ramp_end_elevation_m=0.1)


def m_perimeter_open(m: MazeData) -> None:
    m.tiles[(0, 0, 0)].walls[N] = False


def m_wall_mismatch(m: MazeData) -> None:
    m.tiles[(1, 1, 0)].walls[E] = True


def m_unreachable(m: MazeData) -> None:
    for t in (m.tiles[(2, 0, 0)], m.tiles[(2, 1, 0)]):
        t.walls[W] = True
    m.tiles[(1, 0, 0)].walls[E] = True
    m.tiles[(1, 1, 0)].walls[E] = True
    m.tiles[(2, 0, 0)].walls[S] = True
    m.tiles[(2, 1, 0)].walls[N] = True
    m.tiles[(2, 1, 0)].walls[S] = True
    m.tiles[(2, 2, 0)].walls[N] = True
    m.tiles[(1, 2, 0)].walls[E] = True
    m.tiles[(2, 2, 0)].walls[W] = True


def m_black_blocks(m: MazeData) -> None:
    # a corridor 1 tile wide with a black tile in the middle: (1,*) closed on both sides
    for r in range(SIZE):
        m.tiles[(0, r, 0)].walls[E] = True
        m.tiles[(1, r, 0)].walls[W] = True
        m.tiles[(1, r, 0)].walls[E] = True
        m.tiles[(2, r, 0)].walls[W] = True
    # columns 0 and 2 are joined only through the black tile (1,1):
    m.tiles[(0, 1, 0)].walls[E] = False
    m.tiles[(1, 1, 0)].walls[W] = False
    m.tiles[(1, 1, 0)].walls[E] = False
    m.tiles[(2, 1, 0)].walls[W] = False
    m.tiles[(1, 1, 0)].floor = "black"
    m.tiles[(1, 0, 0)].walls[S] = True
    m.tiles[(1, 1, 0)].walls[N] = True
    m.tiles[(1, 1, 0)].walls[S] = True
    m.tiles[(1, 2, 0)].walls[N] = True


def m_no_silver(m: MazeData) -> None:
    m.tiles[(2, 2, 0)].floor = "white"


def m_feature_on_special(m: MazeData) -> None:
    m.tiles[(2, 2, 0)].speed_bump = SpeedBumpSpec(height_m=0.005)


def m_red_orphan(m: MazeData) -> None:
    m.tiles[(1, 1, 0)].floor = "red"


def m_gate_missing(m: MazeData) -> None:
    m.tiles[(1, 1, 0)].hazard_zone = True


def m_debris(m: MazeData) -> None:
    m.tiles[(1, 1, 0)].debris = True


def m_bump_height(m: MazeData) -> None:
    m.tiles[(1, 1, 0)].speed_bump = SpeedBumpSpec(height_m=0.015)


def m_obstacle_height(m: MazeData) -> None:
    m.tiles[(1, 1, 0)].obstacles = [ObstacleSpec(height_m=0.10)]


def m_obstacle_outside(m: MazeData) -> None:
    m.tiles[(1, 1, 0)].obstacles = [ObstacleSpec(pos_xy=(0.95, 0.5), radius_m=0.05)]


def m_obstacle_blocks(m: MazeData) -> None:
    m.tiles[(1, 1, 0)].obstacles = [ObstacleSpec(shape="box", pos_xy=(0.5, 0.5), width_m=0.27, depth_m=0.27)]


def m_obstacle_narrow(m: MazeData) -> None:
    m.tiles[(1, 1, 0)].obstacles = [ObstacleSpec(shape="cylinder", pos_xy=(0.5, 0.5), radius_m=0.06)]


def _with_ramp(m: MazeData, rise: float, hazard: bool = False, *, connect: bool = True) -> None:
    """Replace the east column by a 1-tile ramp at row 1 going up from (1,1) to a 2nd level tile at (2,1)."""
    m.tiles[(2, 1, 0)].walls[W] = False
    m.tiles[(1, 1, 0)].walls[E] = False
    ramp = TileSpec(
        2, 1, floor="ramp", elevation_level=0, elevation_m=0.0, ramp_end_elevation_m=rise, ramp_direction=E,
        hazard_zone=hazard, walls={N: True, S: True, E: False, W: False},
    )
    m.tiles[(2, 1, 100)] = ramp
    if connect:
        m.cols = 4
        up = TileSpec(3, 1, elevation_level=1, elevation_m=rise, ramp_end_elevation_m=rise,
                      walls={N: True, S: True, E: True, W: False})
        m.tiles[(3, 1, 1)] = up
    m.max_level = 1 if connect else 0


def m_ramp_direction(m: MazeData) -> None:
    _with_ramp(m, 0.1)
    m.tiles[(2, 1, 100)].ramp_direction = None


def m_ramp_incline(m: MazeData) -> None:
    _with_ramp(m, 0.2)  # 0.2 / 0.28 = 35.5 deg


def m_ramp_disconnected(m: MazeData) -> None:
    _with_ramp(m, 0.1, connect=False)


def m_ramp_side_open(m: MazeData) -> None:
    _with_ramp(m, 0.1)
    m.tiles[(2, 1, 100)].walls[N] = False


def m_overpass(m: MazeData) -> None:
    _with_ramp(m, 0.1)
    m.tiles[(3, 1, 0)] = TileSpec(3, 1, walls={N: True, S: True, E: True, W: True}, ramp_end_elevation_m=0.0)  # under it


def m_v_no_wall(m: MazeData) -> None:
    m.victims = [victim(wall_side=S)]


def m_v_black(m: MazeData) -> None:
    m.tiles[(1, 0, 0)].floor = "black"
    m.victims = [victim()]


def m_v_colored(m: MazeData) -> None:
    m.tiles[(1, 0, 0)].floor = "blue"
    m.victims = [victim()]


def m_v_feature(m: MazeData) -> None:
    m.tiles[(1, 0, 0)].obstacles = [ObstacleSpec()]
    m.victims = [victim()]


def m_v_height(m: MazeData) -> None:
    m.victims = [victim(mount_y_m=0.05)]


def m_v_per_wall(m: MazeData) -> None:
    m.victims = [victim(id=f"v{i}", offset_xy=(-0.1 + i * 0.1, 0.0)) for i in range(3)]


def m_v_overlap(m: MazeData) -> None:
    m.victims = [victim(id="a"), victim(id="b", offset_xy=(0.01, 0.0))]


def m_v_dup(m: MazeData) -> None:
    m.victims = [victim(offset_xy=(-0.08, 0.0)), victim(offset_xy=(0.08, 0.0))]


def m_v_rings(m: MazeData) -> None:
    m.victims = [victim(type="cognitive", subtype="stable", rings=["#d32f2f"] * 3)]


def m_v_ring_state(m: MazeData) -> None:
    # sum 2 (blue, blue, red, yellow, yellow) is "harmed", labelled "stable"
    m.victims = [victim(type="cognitive", subtype="stable", diameter_m=0.05, mount_y_m=0.1,
                        rings=["#1976d2", "#1976d2", "#d32f2f", "#fbc02d", "#fbc02d"])]


def m_dim_tile(m: MazeData) -> None:
    m.settings.tile_size_m = 0.33


def m_dim_wall_h(m: MazeData) -> None:
    m.settings.wall_height_m = 0.1


def m_dim_wall_t(m: MazeData) -> None:
    m.settings.wall_thickness_m = 0.012


def m_dim_ceiling(m: MazeData) -> None:
    m.settings.ceiling_clearance_mm = 200.0


CASES: list[tuple[str, Callable[[MazeData], None]]] = [
    ("maze.empty", m_empty),
    ("start.missing", m_start_missing),
    ("start.not_white", m_start_not_white),
    ("start.hazard", m_start_hazard),
    ("start.on_ramp", m_start_on_ramp),
    ("perimeter.open", m_perimeter_open),
    ("wall.mismatch", m_wall_mismatch),
    ("maze.unreachable", m_unreachable),
    ("black.blocks_path", m_black_blocks),
    ("silver.none", m_no_silver),
    ("feature.on_special", m_feature_on_special),
    ("red.orphan", m_red_orphan),
    ("hazard.gate_missing", m_gate_missing),
    ("debris.outside_hazard", m_debris),
    ("speed_bump.height", m_bump_height),
    ("obstacle.height", m_obstacle_height),
    ("obstacle.outside_tile", m_obstacle_outside),
    ("obstacle.blocks", m_obstacle_blocks),
    ("obstacle.narrow", m_obstacle_narrow),
    ("ramp.direction", m_ramp_direction),
    ("ramp.incline", m_ramp_incline),
    ("ramp.disconnected", m_ramp_disconnected),
    ("ramp.side_open", m_ramp_side_open),
    ("overpass.clearance", m_overpass),
    ("victim.no_wall", m_v_no_wall),
    ("victim.on_black", m_v_black),
    ("victim.on_colored", m_v_colored),
    ("victim.on_feature", m_v_feature),
    ("victim.height", m_v_height),
    ("victim.per_wall", m_v_per_wall),
    ("victim.overlap", m_v_overlap),
    ("victim.duplicate_id", m_v_dup),
    ("victim.rings", m_v_rings),
    ("victim.ring_state", m_v_ring_state),
    ("dim.tile_size", m_dim_tile),
    ("dim.wall_height", m_dim_wall_h),
    ("dim.wall_thickness", m_dim_wall_t),
    ("dim.ceiling", m_dim_ceiling),
]


@pytest.mark.parametrize("code,mutate", CASES, ids=[c for c, _ in CASES])
def test_rule_negative(code: str, mutate: Callable[[MazeData], None]) -> None:
    m = base_maze()
    mutate(m)
    got = validate_maze(m)
    assert code in {i.code for i in got}, [i.code for i in got]
    hit = next(i for i in got if i.code == code)
    assert hit.severity in ("error", "warning") and hit.message


def test_at_least_ten_rules_documented() -> None:
    import rcj_sim.core.maze_rules as mr

    assert len(CASES) >= 10
    for code, _ in CASES:
        assert f"``{code}``" in (mr.__doc__ or ""), f"{code} missing from the module docstring"


# -- positives: the compliant variant of a rule does not fire ----------------------------------------------------


def test_positive_start_and_surfaces() -> None:
    m = base_maze()
    m.tiles[(1, 1, 0)].floor = "blue"
    m.tiles[(2, 1, 0)].floor = "black"  # black next to the silver tile, still connected around it
    assert codes(m) == set()


def test_positive_hazard_zone_with_red_gate() -> None:
    m = base_maze()
    m.tiles[(1, 1, 0)].hazard_zone = True
    m.tiles[(1, 1, 0)].floor = "red"
    m.tiles[(1, 1, 0)].debris = True  # red + debris warns; debris itself is allowed in the zone
    got = codes(m)
    assert "hazard.gate_missing" not in got and "debris.outside_hazard" not in got and "red.orphan" not in got


def test_positive_features() -> None:
    m = base_maze()
    m.tiles[(1, 1, 0)].speed_bump = SpeedBumpSpec(height_m=0.010)
    m.tiles[(1, 0, 0)].obstacles = [ObstacleSpec(pos_xy=(0.5, 0.5), radius_m=0.03, height_m=0.15)]
    assert codes(m) == set()
    m.tiles[(1, 1, 0)].hazard_zone = True
    m.tiles[(1, 1, 0)].floor = "red"
    m.tiles[(1, 1, 0)].speed_bump = SpeedBumpSpec(height_m=0.020)  # up to 20 mm inside the zone
    assert "speed_bump.height" not in codes(m)


def test_positive_victims() -> None:
    m = base_maze()
    m.victims = [
        victim(id="a", offset_xy=(-0.07, 0.0)),
        victim(id="b", offset_xy=(0.07, 0.0), type="cognitive", subtype="stable", diameter_m=0.05, mount_y_m=0.1,
               rings=["#388e3c", "#fbc02d", "#1976d2", "#d32f2f", "#d32f2f"]),
    ]
    assert codes(m) == set()
    # a fake 4-ring decoy may have any ring count
    m.victims.append(victim(id="c", wall_side=W, col=0, row=1, type="cognitive", subtype="fake_4ring",
                            rings=["#d32f2f"] * 4, diameter_m=0.05, mount_y_m=0.1))
    assert "victim.rings" not in codes(m)


def test_positive_ramp() -> None:
    m = base_maze()
    _with_ramp(m, 0.1)
    assert codes(m) == set()
    m2 = base_maze()
    _with_ramp(m2, 0.15, hazard=True)  # 28 deg: allowed only inside the Hazard Zone
    assert "ramp.incline" not in codes(m2)


def test_severities_and_ordering() -> None:
    m = base_maze()
    m.tiles[(2, 2, 0)].floor = "white"  # warning
    m.tiles[(0, 0, 0)].floor = "blue"  # error
    got = validate_maze(m)
    assert [i.severity for i in got] == sorted((i.severity for i in got), key=lambda s: s != "error")
    assert severity(m, "silver.none") == "warning" and severity(m, "start.not_white") == "error"
    assert all(isinstance(i, Issue) for i in got)
    assert got[0].side is None or got[0].side in "NESW"


def test_issue_location_and_side() -> None:
    m = base_maze()
    m.tiles[(1, 0, 0)].walls[N] = False
    i = next(i for i in validate_maze(m) if i.code == "perimeter.open")
    assert (i.col, i.row, i.level, i.side) == (1, 0, 0, "N")


# -- the generator only produces rule-compliant mazes ------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("upper", [False, True])
def test_generator_output_has_no_errors(seed: int, upper: bool) -> None:
    cfg = GeneratorConfig(seed=seed, include_upper_floor=upper)
    issues = validate_maze(maze_from_dict(generate_rcjmaze_2027(cfg)))
    assert [i for i in issues if i.severity == "error"] == []


def test_generator_busy_config_has_no_errors() -> None:
    cfg = GeneratorConfig(
        seed=5, width=10, height=8, black_count=3, silver_count=3, blue_count=3, hazard_zone_size=4,
        void_cutouts=2, include_upper_floor=True, upper_floor_elevation_mm=300, loop_ratio=0.4,
        room_openness=0.3, smiley_harmed=4, cog_stable=4, fake_decoys=3, speed_bump_count=3, obstacle_count=3,
    )
    issues = validate_maze(maze_from_dict(generate_rcjmaze_2027(cfg)))
    assert [i for i in issues if i.severity == "error"] == []


def test_validate_does_not_mutate() -> None:
    m = base_maze()
    before = copy.deepcopy(m)
    validate_maze(m)
    assert m == before
