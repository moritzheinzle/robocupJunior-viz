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
