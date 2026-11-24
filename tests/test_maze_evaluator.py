"""Tests for fast headless maze evaluation, ToF mapping, and multi-combination scoring."""

from __future__ import annotations

from pathlib import Path

import moderngl
import pytest

from rcj_sim.core.maze_evaluator import EvalCombo, build_eval_scene, evaluate_combinations, start_eval_session, step_eval_session
from rcj_sim.vision.presets import build_preset_graph
from rcj_sim.vision.graph import save_vision_graph
from rcj_sim.core.maze_evaluator import _expected_sub_label
from rcj_sim.core.maze_schema import VictimSpec, load_maze
from rcj_sim.render.mesh_builder import build_alu_posts_mesh, build_walls_mesh
from rcj_sim.core.robot_controller import RobotController


def test_robot_tof_mapping_and_stats() -> None:
    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    _, w_aabbs = build_walls_mesh(maze)
    _, p_aabbs = build_alu_posts_mesh(maze)
    robot = RobotController(maze, w_aabbs + p_aabbs)
    robot.auto_explore = True
    robot.mapping_enabled = True
    robot.pid.sensor_noise_mm = 0.0

    for _ in range(120):
        robot.update(0.025, 0.0, 0.0)

    stats = robot.map_stats()
    assert stats["visited_tiles"] >= 2
    assert stats["coverage_pct"] > 0.0
    assert stats["wall_accuracy_pct"] >= 85.0


def test_evaluate_combinations_headless_mapping_and_victims(gl_ctx: moderngl.Context) -> None:
    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    renderer, rig, w_aabbs = build_eval_scene(gl_ctx, maze)
    combos = [
        EvalCombo(name="P7-12rays", preset_idx=7, num_rays=12),
        EvalCombo(name="P8-16rays-ungated", preset_idx=8, num_rays=16, only_when_cognitive=False),
    ]
    results = evaluate_combinations(
        maze,
        combos,
        max_sim_s=15.0,
        cam_hz=10.0,
        renderer=renderer,
        rig=rig,
        wall_aabbs=w_aabbs,
    )
    assert len(results) == 2
    for r in results:
        assert r.sim_time_s > 5.0
        assert r.speedup > 1.5
        assert r.tiles_visited >= 4
        assert r.wall_accuracy_pct >= 85.0
        assert r.avg_vision_ms > 0.0
        assert len(r.victim_matches) >= len(maze.victims)


def test_incremental_nonblocking_eval_and_file_combo(tmp_path: Path, gl_ctx: moderngl.Context) -> None:
    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    renderer, rig, w_aabbs = build_eval_scene(gl_ctx, maze)

    pipe_file = tmp_path / "my_vision.json"
    save_vision_graph(build_preset_graph(7), pipe_file)

    combos = [EvalCombo(name="File: my_vision", preset_idx=-1, file_path=str(pipe_file))]
    sess = start_eval_session(
        maze=maze,
        combos=combos,
        renderer=renderer,
        rig=rig,
        wall_aabbs=w_aabbs,
        max_sim_s=5.0,
        cam_hz=10.0,
    )
    steps = 0
    while not sess.done and steps < 200:
        step_eval_session(sess, budget_ms=12.0)
        steps += 1
    assert sess.done
    assert len(sess.results) == 1
    assert sess.results[0].combo_name == "File: my_vision"
    assert sess.results[0].tiles_visited >= 2

    # Verify 3D SLAM debug lines are generated without error
    robot = sess.active_robot
    assert robot is not None
    assert len(robot.debug_map_lines()) > 0


def test_frontier_explorer_visits_all_and_returns_to_start() -> None:
    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    _, w_aabbs = build_walls_mesh(maze)
    _, p_aabbs = build_alu_posts_mesh(maze)
    robot = RobotController(maze, w_aabbs + p_aabbs)
    robot.auto_explore = True
    robot.explore_mode = "frontier"
    robot.pid.target_speed = 0.28
    robot.pid.sensor_noise_mm = 0.0

    for _ in range(4500):
        robot.update(0.025, 0.0, 0.0)
        if robot.run_finished:
            break

    assert robot.run_finished, f"Did not finish: visited={len(robot.visited_tiles)}/{len(maze.tiles)}, state={robot.nav_state}"
    expected_xy = {(c, r) for (c, r, _) in maze.tiles.keys()}
    visited_xy = {(c, r) for (c, r, _) in robot.visited_tiles}
    assert expected_xy.issubset(visited_xy)
    assert robot.current_tile()[:2] == (maze.spawn.col, maze.spawn.row)


def test_score_victims_matches_smiley_subtypes_and_cognitive() -> None:
    from rcj_sim.core.maze_evaluator import _score_victims
    from rcj_sim.core.maze_schema import VictimSpec

    gts = [
        VictimSpec(id="v1", col=1, row=0, wall_side="north", type="smiley", subtype="happy"),
        VictimSpec(id="v2", col=0, row=1, wall_side="west", type="smiley", subtype="sad"),
        VictimSpec(id="v3", col=2, row=2, wall_side="north", type="smiley", subtype="neutral"),
        VictimSpec(id="v4", col=3, row=0, wall_side="east", type="cognitive", subtype="unharmed", rings=["#fbc02d"] * 5),
    ]
    mapped = [
        {"col": 1, "row": 0, "wall_side": "north", "label": "happy", "sub_label": "", "conf": 0.95},
        {"col": 0, "row": 1, "wall_side": "west", "label": "sad", "sub_label": "", "conf": 0.92},
        {"col": 2, "row": 2, "wall_side": "north", "label": "neutral", "sub_label": "", "conf": 0.90},
        {"col": 3, "row": 0, "wall_side": "east", "label": "cognitive", "sub_label": "UNHARMED (0) [YYYYY]", "conf": 0.98},
    ]
    tp, fp, fn, sub_ok, sub_tot, matches = _score_victims(gts, mapped)
    assert tp == 4 and fp == 0 and fn == 0
    assert sub_ok == 1 and sub_tot == 1
    assert all(m["status"] == "MATCH" for m in matches)


def _victim(rings: list[str]) -> VictimSpec:
    return VictimSpec(id="v", col=0, row=0, wall_side="north", type="cognitive", subtype="x", rings=rings)


@pytest.mark.parametrize(
    ("rings", "expected"),
    [
        (["#fbc02d", "#1976d2", "#d32f2f", "#212121", "#388e3c"], "UNHARMED (0)"),
        # the RCJMaze 2027.1 loader writes black as #1e1e1e: it must score -2, not 0 (the practice maze victims)
        (["#fbc02d", "#1976d2", "#d32f2f", "#1e1e1e", "#388e3c"], "UNHARMED (0)"),
        (["#1976d2", "#fbc02d", "#1e1e1e", "#1e1e1e", "#1e1e1e"], "SUM=-4"),
        (["#1976d2", "#388e3c", "#fbc02d", "#d32f2f", "#f5f5f5"], "HARMED (2)"),  # a card-white ring scores 0
    ],
)
def test_expected_sub_label_scores_both_black_shades(rings: list[str], expected: str) -> None:
    assert _expected_sub_label(_victim(rings)) == expected


@pytest.mark.parametrize("seed", [105, 106])
def test_frontier_explore_recovers_from_post_stall_on_8x8(seed: int) -> None:
    """Stalling on a mid-tile post must mark the blocked edge and reroute instead of hanging (#170)."""
    from rcj_sim.core.maze_generator import GeneratorConfig, generate_rcjmaze_2027
    from rcj_sim.core.maze_schema import maze_from_dict

    maze = maze_from_dict(generate_rcjmaze_2027(GeneratorConfig(width=8, height=8, seed=seed)))
    _, w_aabbs = build_walls_mesh(maze)
    _, p_aabbs = build_alu_posts_mesh(maze)
    robot = RobotController(maze, w_aabbs + p_aabbs)
    robot.auto_explore = True
    robot.mapping_enabled = True
    robot.pid.target_speed = 0.28

    dt = 1.0 / 60.0
    for _ in range(int(120.0 / dt)):
        robot.update(dt, 0.0, 0.0)

    assert robot.map_stats()["coverage_pct"] >= 80.0
