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
    assert res.tp >= 3, f"detected only {res.tp}/{res.victims_expected} victims"
    assert res.fp <= 2
    # the stable target decodes exactly (the other cognitive target shares tile and wall with a decoy, so one record
    # holds whichever of the two was read last)
    stable = next(m for m in res.victim_matches if m["gt"].endswith("cognitive STABLE (1)"))
    assert "STABLE (1) [GYGRY]" in stable["detected"], stable["detected"]


@pytest.mark.slow
def test_sim_tuned_cognitive_pipeline_decodes_sample_maze_sub_states(gl_ctx: moderngl.Context) -> None:
    """Every matched cognitive victim of the sample maze must get its sub-state right (ring decoding, issue #146)."""
    maze = load_maze(ROOT / "assets/sample_maze.json")
    renderer, rig, aabbs = build_eval_scene(gl_ctx, maze)
    combo = EvalCombo(
        name="sim",
        preset_idx=-1,
        file_path=str(ROOT / "assets/vision_pipelines/smiley_cognitive_sim.json"),
        keep_params=True,
    )
    res = run_single_combo_eval(maze, combo, aabbs, renderer, rig, max_sim_s=70)
    assert res.tp >= 6, f"detected only {res.tp}/{res.victims_expected} victims"
    assert res.fp <= 2
    cog = [m for m in res.victim_matches if " cognitive " in m["gt"] and m["status"] == "MATCH"]
    assert len(cog) >= 3
    wrong = [(m["gt"], m["detected"]) for m in cog if m["gt"].split(" cognitive ")[1] not in m["detected"]]
    assert not wrong, wrong
