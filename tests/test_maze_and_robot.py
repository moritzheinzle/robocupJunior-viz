"""Tests for 2027 maze generation, victim textures, and STEP robot geometry."""

from __future__ import annotations
from pathlib import Path
import numpy as np

from rcj_sim.dataset_exporter import randomize_victim_in_place
from rcj_sim.maze_generator import GeneratorConfig, generate_rcjmaze_2027, save_rcjmaze_json
from rcj_sim.maze_schema import SmileyStyle, VictimSpec, load_maze
from rcj_sim.mesh_builder import build_robot_meshes
from rcj_sim.textures import generate_victim_pbr


def test_maze_generator_produces_valid_maze(tmp_path: Path) -> None:
    cfg = GeneratorConfig(width=4, height=4, seed=42)
    raw = generate_rcjmaze_2027(cfg)
    out_p = tmp_path / "gen.rcjmaze.json"
    save_rcjmaze_json(raw, out_p)
    maze = load_maze(out_p)
    assert maze.cols == 4
    assert maze.rows == 4
    assert len(maze.tiles) > 0
    assert len(maze.victims) > 0


def test_valid_smiley_circle_only_background() -> None:
    v = VictimSpec(
        id="v_test",
        col=0,
        row=0,
        wall_side="north",
        type="smiley",
        subtype="happy",
        style=SmileyStyle(bg_color="#ffcc00", stroke_color="#111111"),
    )
    pbr = generate_victim_pbr(v, size=128)
    assert tuple(int(c) for c in pbr.albedo[10, 10, :3]) == (245, 245, 245)
    assert tuple(int(c) for c in pbr.albedo[64, 64, :3]) == (255, 204, 0)

    # Verify in-place randomization works for both smiley and cognitive victims (named ring colors)
    randomize_victim_in_place(v, vary_subtype=True)
    pbr2 = generate_victim_pbr(v, size=96)
    assert pbr2.albedo.shape == (96, 96, 4)

    vc = VictimSpec(id="vc_test", col=0, row=0, wall_side="north", type="cognitive", subtype="harmed")
    randomize_victim_in_place(vc, vary_subtype=True)
    pbr_c = generate_victim_pbr(vc, size=96)
    assert pbr_c.albedo.shape == (96, 96, 4)


def test_step_robot_bounds_and_outward_winding() -> None:
    parts = build_robot_meshes()
    assert len(parts) > 0
    min_y = min(float(m.vertices[:, 1].min()) for m, _, _ in parts)
    assert abs(min_y) < 1e-4

    agree = 0
    total = 0
    for m, _, _ in parts:
        pos = m.vertices[:, 0:3]
        nrm = m.vertices[:, 3:6]
        ind = m.indices.reshape(-1, 3)
        fn = np.cross(pos[ind[:, 1]] - pos[ind[:, 0]], pos[ind[:, 2]] - pos[ind[:, 0]])
        vn = nrm[ind[:, 0]] + nrm[ind[:, 1]] + nrm[ind[:, 2]]
        dots = np.sum(fn * vn, axis=1)
        agree += int(np.sum(dots > 0))
        total += len(dots)
    assert agree == total
