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
