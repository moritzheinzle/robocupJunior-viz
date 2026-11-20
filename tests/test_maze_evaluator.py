"""Tests for fast headless maze evaluation, ToF mapping, and multi-combination scoring."""

from __future__ import annotations

from pathlib import Path

import moderngl

from rcj_sim.maze_evaluator import EvalCombo, build_eval_scene, evaluate_combinations
from rcj_sim.maze_schema import load_maze
from rcj_sim.mesh_builder import build_alu_posts_mesh, build_walls_mesh
from rcj_sim.robot_controller import RobotController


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
