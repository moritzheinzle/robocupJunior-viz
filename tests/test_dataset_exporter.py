"""Tests for batch 32x32 dataset export from the 3D PBR fisheye renderer."""

from __future__ import annotations
import json
from pathlib import Path
import glfw
import moderngl
import numpy as np

from rcj_sim.dataset_exporter import export_32x32_dataset
from rcj_sim.fisheye_rig import DualFisheyeRig, FisheyeParams
from rcj_sim.maze_schema import load_maze
from rcj_sim.pbr_renderer import LightingSettings, PBRRenderer
from rcj_sim.robot_controller import RobotController
from rcj_sim.ui_overlay import LightingVarianceConfig, NoiseVarianceConfig, RobotPoseRangeConfig
from rcj_sim.vision_pipeline import build_default_smiley_graph


def test_export_32x32_dataset_end_to_end(tmp_path: Path, gl_ctx: moderngl.Context) -> None:
    ctx = gl_ctx

    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    renderer = PBRRenderer(ctx, maze_extent_m=2.4)
    robot = RobotController(maze, [])
    rig = DualFisheyeRig(ctx, cube_size=128, out_width=320, out_height=240)
    graph = build_default_smiley_graph()

    out_dir = tmp_path / "ds_32x32"
    res = export_32x32_dataset(
        maze=maze,
        victims=maze.victims[:3],
        renderer=renderer,
        rig=rig,
        fisheye=FisheyeParams(),
        robot_model=robot.model_matrix(),
        wall_aabbs=robot.wall_aabbs,
        base_lighting=LightingSettings(),
        graph=graph,
        out_dir=out_dir,
        num_samples=4,
        pose_range=RobotPoseRangeConfig(),
        light_var=LightingVarianceConfig(),
        noise_var=NoiseVarianceConfig(),
        seed=99,
    )

    assert res["count"] == 4
    npz = np.load(out_dir / "dataset.npz")
    assert npz["images"].shape == (4, 32, 32)
    assert len(npz["labels"]) == 4
    lines = (out_dir / "metadata.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    first = json.loads(lines[0])
    assert (out_dir / first["file"]).exists()
