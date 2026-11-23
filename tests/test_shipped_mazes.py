"""The shipped example mazes must pass the 2027 rules validator and survive an export/import round trip."""

from __future__ import annotations

from pathlib import Path

import pytest

from rcj_sim.core.maze_generator import maze_data_to_rcjmaze_2027
from rcj_sim.core.maze_rules import validate_maze
from rcj_sim.core.maze_schema import load_maze, maze_from_dict

ASSETS = Path(__file__).resolve().parent.parent / "assets"
SHIPPED = ["sample_maze.json", "practice-2027.rcjmaze.json"]


@pytest.mark.parametrize("name", SHIPPED)
def test_shipped_maze_validates(name: str) -> None:
    issues = validate_maze(load_maze(ASSETS / name))
    assert not issues, [f"{i.code} L{i.level} ({i.col},{i.row}) {i.side}" for i in issues]


@pytest.mark.parametrize("name", SHIPPED)
def test_shipped_maze_round_trips_through_rcjmaze(name: str) -> None:
    a = load_maze(ASSETS / name)
    b = maze_from_dict(maze_data_to_rcjmaze_2027(a))
    assert (b.cols, b.rows, b.max_level) == (a.cols, a.rows, a.max_level)
    # the export may add padding tiles under upper floors, but must keep every original tile's walls
    for k, t in a.tiles.items():
        if t.floor != "ramp":
            assert b.tiles[k].walls == t.walls, k
    assert sorted((v.id, v.elevation_level, v.wall_side) for v in b.victims) == sorted(
        (v.id, v.elevation_level, v.wall_side) for v in a.victims
    )
    if name.endswith(".rcjmaze.json"):  # v1 -> 2027 export normalises the wall height, so only 2027 mazes stay valid
        assert not validate_maze(b)
