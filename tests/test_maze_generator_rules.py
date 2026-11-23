"""Regression tests: generated mazes satisfy the rulebook validator and survive the export round trip."""
from __future__ import annotations

import pytest

from rcj_sim.core.maze_generator import GeneratorConfig, generate_rcjmaze_2027
from rcj_sim.core.maze_rules import validate_maze
from rcj_sim.core.maze_schema import maze_from_dict


def _errors(doc: dict) -> list[str]:
    return [f"{i.code}@{i.col},{i.row}" for i in validate_maze(maze_from_dict(doc)) if i.severity == "error"]


@pytest.mark.parametrize("seed", range(4))
def test_ramp_speed_bump_respects_rule_limit(seed: int) -> None:
    """#139: the ramp bump is not higher than the 10 mm allowed outside a hazard zone."""
    doc = generate_rcjmaze_2027(
        GeneratorConfig(seed=seed, include_upper_floor=True, ramp_speed_bump=True)
    )
    assert doc["environment"]["connections"][0]["speed_bump"]["height_mm"] <= 10
    assert _errors(doc) == []


@pytest.mark.parametrize("seed", range(40))
def test_small_grid_victims_do_not_overlap(seed: int) -> None:
    """#140: on 3x4 the walls run out; the generator places fewer victims instead of stacking overlapping ones."""
    doc = generate_rcjmaze_2027(GeneratorConfig(seed=seed, width=3, height=4))
    assert _errors(doc) == []


def test_void_cutouts_survive_export_round_trip() -> None:
    """#141: void cells were exported as missing cells, which the loader turned into normal tiles."""
    from rcj_sim.core.maze_generator import maze_data_to_rcjmaze_2027

    doc = generate_rcjmaze_2027(GeneratorConfig(seed=885440, width=9, height=9, void_cutouts=3))
    m = maze_from_dict(doc)
    m2 = maze_from_dict(maze_data_to_rcjmaze_2027(m))
    assert len(m.tiles) == 78
    assert set(m2.tiles) == set(m.tiles)
    for key, t in m.tiles.items():
        t2 = m2.tiles[key]
        assert (t2.floor, t2.walls, t2.hazard_zone, t2.debris) == (t.floor, t.walls, t.hazard_zone, t.debris)
        assert len(t2.obstacles) == len(t.obstacles)
    assert len(m2.victims) == len(m.victims)


def _fuzz_configs(n: int):
    import random

    r = random.Random(1)
    for _ in range(n):
        yield GeneratorConfig(
            seed=r.randrange(10**6), width=r.randint(3, 12), height=r.randint(3, 12),
            loop_ratio=r.random() * 0.65, room_openness=r.random() * 0.5, corridor_straightness=r.random(),
            include_upper_floor=r.random() < 0.4, use_stairs=r.random() < 0.4, void_cutouts=r.randint(0, 3),
            obstacle_count=r.randint(0, 4), debris_count=r.randint(0, 3), speed_bump_count=r.randint(0, 4),
            black_count=r.randint(0, 3), blue_count=r.randint(0, 3), silver_count=r.randint(0, 3),
            fake_decoys=r.randint(0, 4), ramp_speed_bump=r.random() < 0.5,
            multiple_victims_per_wall=r.random() < 0.7,
        )


@pytest.mark.parametrize("cfg", list(_fuzz_configs(60)), ids=lambda c: f"s{c.seed}-{c.width}x{c.height}")
def test_generated_maze_is_valid_and_round_trips(cfg: GeneratorConfig) -> None:
    """Deterministic slice of the generator fuzz: no validator errors, stable tile set after export + reload."""
    from rcj_sim.core.maze_generator import maze_data_to_rcjmaze_2027

    doc = generate_rcjmaze_2027(cfg)
    assert _errors(doc) == []
    m = maze_from_dict(doc)
    assert set(maze_from_dict(maze_data_to_rcjmaze_2027(m)).tiles) == set(m.tiles)
