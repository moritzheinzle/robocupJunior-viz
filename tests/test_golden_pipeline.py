"""Golden vision pipeline must detect the practice-maze victims end to end in the simulator (issue #137)."""

from __future__ import annotations

from pathlib import Path

import moderngl
import pytest

from rcj_sim.core.maze_evaluator import EvalCombo, build_eval_scene, run_single_combo_eval
from rcj_sim.core.maze_schema import load_maze

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_sim_tuned_cognitive_pipeline_finds_practice_victims(gl_ctx: moderngl.Context) -> None:
    maze = load_maze(ROOT / "assets/practice-2027.rcjmaze.json")
    renderer, rig, aabbs = build_eval_scene(gl_ctx, maze)
    combo = EvalCombo(
        name="sim",
        preset_idx=-1,
        file_path=str(ROOT / "assets/vision_pipelines/smiley_cognitive_sim.json"),
        keep_params=True,
    )
    res = run_single_combo_eval(maze, combo, aabbs, renderer, rig, max_sim_s=70)
    assert res.tp >= 3, f"detected only {res.tp}/{res.expected} victims"
    assert res.fp <= 2
