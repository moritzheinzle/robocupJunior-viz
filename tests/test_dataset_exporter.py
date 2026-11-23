"""Tests for batch 32x32 dataset export from the 3D PBR fisheye renderer."""

from __future__ import annotations
import json
from pathlib import Path
import glfw
import moderngl
import numpy as np

from rcj_sim.dataset.exporter_3d import export_32x32_dataset
from rcj_sim.render.fisheye_rig import DualFisheyeRig, FisheyeParams
from rcj_sim.core.maze_schema import load_maze
from rcj_sim.render.pbr_renderer import LightingSettings, PBRRenderer
from rcj_sim.core.robot_controller import RobotController
from rcj_sim.dataset.variance import LightingVarianceConfig, NoiseVarianceConfig, RobotPoseRangeConfig
from rcj_sim.vision.presets import build_default_smiley_graph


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
        num_samples=13,
        pose_range=RobotPoseRangeConfig(),
        light_var=LightingVarianceConfig(),
        noise_var=NoiseVarianceConfig(),
        seed=99,
        roi_mode=1,
        gt_bw_mode=1,
        synthesize_variations=True,
        include_fakes=True,
    )

    assert res["count"] == 13
    assert len(res["classes"]) >= 2
    assert res["gt_valid"] == res["count"]
    npz = np.load(out_dir / "dataset.npz")
    assert npz["images"].shape == (res["count"], 32, 32)
    assert len(npz["labels"]) == res["count"]
    lines = (out_dir / "metadata.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == res["count"]
    first = json.loads(lines[0])
    assert (out_dir / first["file"]).exists()
    assert first["gt_iou"] == 1.0
    assert first["difficulty"] == "medium"
    assert first["curriculum_seed"] == 99
    assert "occluded" in first and "glare" in first and "low_contrast" in first
    for ln in lines:
        rec = json.loads(ln)
        expected_lbl = f"cognitive_{rec['subtype']}" if rec["type"] == "cognitive" and not rec["subtype"].startswith("fake") else rec["subtype"]
        assert rec["label"] == expected_lbl

    # Also test Vision ROI + IoU Check mode (roi_mode=0)
    out_iou = tmp_path / "ds_iou"
    res_iou = export_32x32_dataset(
        maze=maze,
        victims=maze.victims[:3],
        renderer=renderer,
        rig=rig,
        fisheye=FisheyeParams(),
        robot_model=robot.model_matrix(),
        wall_aabbs=robot.wall_aabbs,
        base_lighting=LightingSettings(),
        graph=graph,
        out_dir=out_iou,
        num_samples=3,
        pose_range=RobotPoseRangeConfig(),
        light_var=LightingVarianceConfig(),
        noise_var=NoiseVarianceConfig(),
        seed=77,
        roi_mode=0,
        save_fp_negatives=True,
    )
    assert res_iou["count"] + res_iou["missed"] == 3


def test_curriculum_difficulty_presets_and_seed_reproducibility(tmp_path: Path, gl_ctx: moderngl.Context) -> None:
    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    renderer = PBRRenderer(gl_ctx, maze_extent_m=2.4)
    robot = RobotController(maze, [])
    rig = DualFisheyeRig(gl_ctx, cube_size=128, out_width=320, out_height=240)
    graph = build_default_smiley_graph()

    out_easy = tmp_path / "ds_easy"
    export_32x32_dataset(
        maze=maze,
        victims=maze.victims[:2],
        renderer=renderer,
        rig=rig,
        fisheye=FisheyeParams(),
        robot_model=robot.model_matrix(),
        wall_aabbs=robot.wall_aabbs,
        base_lighting=LightingSettings(),
        graph=graph,
        out_dir=out_easy,
        num_samples=6,
        pose_range=RobotPoseRangeConfig(),
        light_var=LightingVarianceConfig(),
        noise_var=NoiseVarianceConfig(),
        seed=42,
        roi_mode=1,
        use_studio_1wall=True,
        difficulty="easy",
        curriculum_seed=314,
    )
    easy_meta = [json.loads(line) for line in (out_easy / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(easy_meta) == 6
    assert all(m["difficulty"] == "easy" and m["curriculum_seed"] == 314 for m in easy_meta)
    assert not any(m["occluded"] or m["glare"] or m["low_contrast"] for m in easy_meta)

    hard_runs = []
    for sub in ("ds_hard_a", "ds_hard_b"):
        out_hard = tmp_path / sub
        export_32x32_dataset(
            maze=maze,
            victims=maze.victims[:2],
            renderer=renderer,
            rig=rig,
            fisheye=FisheyeParams(),
            robot_model=robot.model_matrix(),
            wall_aabbs=robot.wall_aabbs,
            base_lighting=LightingSettings(),
            graph=graph,
            out_dir=out_hard,
            num_samples=10,
            pose_range=RobotPoseRangeConfig(),
            light_var=LightingVarianceConfig(),
            noise_var=NoiseVarianceConfig(),
            seed=42,
            roi_mode=1,
            use_studio_1wall=True,
            difficulty="hard",
            curriculum_seed=999,
        )
        hard_runs.append([json.loads(line) for line in (out_hard / "metadata.jsonl").read_text(encoding="utf-8").splitlines()])

    assert hard_runs[0] == hard_runs[1]
    assert all(m["difficulty"] == "hard" and m["curriculum_seed"] == 999 for m in hard_runs[0])
    assert any(m["occluded"] or m["glare"] or m["low_contrast"] for m in hard_runs[0])


def test_smiley_contrast_guard_and_skip_even_roi(tmp_path: Path, gl_ctx: moderngl.Context) -> None:
    import random
    from rcj_sim.dataset.pose_sampler import _hex_luma, _sample_smiley_style
    from rcj_sim.dataset.variance import SmileyVarianceConfig
    from rcj_sim.vision.graph import VisionGraph

    rng = random.Random(123)
    for mode in (0, 1, 2, 3):
        sv = SmileyVarianceConfig(enabled=True, color_mode=mode)
        for _ in range(30):
            _, st = _sample_smiley_style(rng, sv)
            assert abs(_hex_luma(st.stroke_color) - _hex_luma(st.bg_color)) >= 80.0

    # A graph that outputs an all-even (flat) frame must have all samples skipped
    g = VisionGraph()
    src = g.add_node("source", (0, 0))
    th = g.add_node("threshold", (160, 0))
    th.params.update({"mode": 0, "thresh": 255})  # everything -> 0 (all-even)
    out = g.add_node("output", (320, 0))
    g.add_link(src.outputs[0].id, th.inputs[0].id)
    g.add_link(th.outputs[0].id, out.inputs[0].id)

    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    renderer = PBRRenderer(gl_ctx, maze_extent_m=2.4)
    robot = RobotController(maze, [])
    rig = DualFisheyeRig(gl_ctx, cube_size=128, out_width=320, out_height=240)

    res = export_32x32_dataset(
        maze=maze,
        victims=maze.victims[:2],
        renderer=renderer,
        rig=rig,
        fisheye=FisheyeParams(),
        robot_model=robot.model_matrix(),
        wall_aabbs=robot.wall_aabbs,
        base_lighting=LightingSettings(),
        graph=g,
        out_dir=tmp_path / "ds_even",
        num_samples=4,
        pose_range=RobotPoseRangeConfig(),
        light_var=LightingVarianceConfig(),
        noise_var=NoiseVarianceConfig(),
        roi_mode=2,
        use_studio_1wall=True,
    )
    assert res["count"] == 0
    assert res["missed"] == 4


def test_smiley_rotation_reflected_in_pbr_texture() -> None:
    from rcj_sim.core.maze_schema import SmileyStyle, VictimSpec
    from rcj_sim.render.textures import generate_victim_pbr

    v0 = VictimSpec(id="r0", col=0, row=0, wall_side="north", type="smiley", subtype="happy", rotation_deg=0.0, style=SmileyStyle())
    v45 = VictimSpec(id="r0", col=0, row=0, wall_side="north", type="smiley", subtype="happy", rotation_deg=45.0, style=SmileyStyle())
    a0 = generate_victim_pbr(v0, size=128).albedo
    a45 = generate_victim_pbr(v45, size=128).albedo
    assert not np.array_equal(a0, a45)


def test_unknown_invalid_geometry_and_group_unknown_export(tmp_path: Path, gl_ctx: moderngl.Context) -> None:
    from rcj_sim.dataset.pose_sampler import SYNTH_FAKE_SUBTYPES
    from rcj_sim.core.maze_schema import SmileyStyle, VictimSpec
    from rcj_sim.render.textures import generate_victim_pbr

    for sub in ("fake_noise", "fake_rect_grid", "fake_multi_dots", "fake_ring_noise", "fake_letter_A", "fake_letter_X"):
        assert sub in SYNTH_FAKE_SUBTYPES
        v = VictimSpec(id=f"u_{sub}", col=0, row=0, wall_side="north", type="smiley", subtype=sub, style=SmileyStyle())
        pbr = generate_victim_pbr(v, size=96)
        assert int(pbr.albedo[..., :3].min()) < int(pbr.albedo[..., :3].max())

    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    renderer = PBRRenderer(gl_ctx, maze_extent_m=2.4)
    robot = RobotController(maze, [])
    rig = DualFisheyeRig(gl_ctx, cube_size=128, out_width=320, out_height=240)
    graph = build_default_smiley_graph()

    res = export_32x32_dataset(
        maze=maze,
        victims=maze.victims[:2],
        renderer=renderer,
        rig=rig,
        fisheye=FisheyeParams(),
        robot_model=robot.model_matrix(),
        wall_aabbs=robot.wall_aabbs,
        base_lighting=LightingSettings(),
        graph=graph,
        out_dir=tmp_path / "ds_4cls",
        num_samples=8,
        pose_range=RobotPoseRangeConfig(),
        light_var=LightingVarianceConfig(),
        noise_var=NoiseVarianceConfig(),
        roi_mode=1,
        synth_class_preset_idx=0,  # 4-Class CNN (happy/sad/neutral + unknown)
        use_studio_1wall=True,
        difficulty="off",
        group_unknown=True,
    )
    assert set(res["classes"]).issubset({"happy", "sad", "neutral", "unknown"})
    assert "unknown" in res["classes"]


def test_generate_grayscale_fakes_into_dataset(tmp_path: Path) -> None:
    import cv2
    from rcj_sim.dataset.synth_2d import generate_grayscale_fakes_into_dataset

    ds32 = tmp_path / "fakes32"
    r32 = generate_grayscale_fakes_into_dataset(ds32, count=12, size=32, seed=7, label="unknown")
    assert r32["added"] == 12
    assert r32["total"] == 12
    lines = [json.loads(ln) for ln in (ds32 / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 12
    img = cv2.imread(str(ds32 / lines[0]["file"]), cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.shape == (32, 32)
    assert int(img.max()) - int(img.min()) >= 10

    # Append 64x64 batch into a fresh dir
    ds64 = tmp_path / "fakes64"
    r64 = generate_grayscale_fakes_into_dataset(ds64, count=6, size=64, seed=9, label="unknown")
    assert r64["added"] == 6
    lines64 = [json.loads(ln) for ln in (ds64 / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    img64 = cv2.imread(str(ds64 / lines64[0]["file"]), cv2.IMREAD_GRAYSCALE)
    assert img64 is not None and img64.shape == (64, 64)


def test_generate_fast_2d_dataset_and_append(tmp_path: Path) -> None:
    import cv2
    from rcj_sim.dataset.synth_2d import generate_fast_2d_dataset
    from rcj_sim.dataset.variance import SmileyVarianceConfig

    out_dir = tmp_path / "fast2d"
    sv = SmileyVarianceConfig(rot_max_deg=180.0)
    r1 = generate_fast_2d_dataset(
        out_dir=out_dir,
        num_samples=16,
        size=32,
        seed=11,
        class_preset_idx=0,  # 4-Class CNN (happy/sad/neutral + unknown)
        smiley_var=sv,
        group_unknown=True,
        bw_mode=False,
        append=False,
    )
    assert r1["added"] == 16 and r1["total"] == 16
    assert set(r1["classes"]) == {"happy", "sad", "neutral", "unknown"}

    r2 = generate_fast_2d_dataset(
        out_dir=out_dir,
        num_samples=8,
        size=32,
        seed=22,
        class_preset_idx=2,  # Valid Smileys
        smiley_var=sv,
        group_unknown=True,
        bw_mode=True,
        append=True,
    )
    assert r2["added"] == 8 and r2["total"] == 24
    lines = [json.loads(ln) for ln in (out_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 24
    img0 = cv2.imread(str(out_dir / lines[0]["file"]), cv2.IMREAD_GRAYSCALE)
    assert img0 is not None and img0.shape == (32, 32)


def test_5class_cognitive_targets_own_label_and_white_exterior(tmp_path: Path) -> None:
    import cv2
    from rcj_sim.dataset.synth_2d import generate_fast_2d_dataset

    out_dir = tmp_path / "fast5cls"
    res = generate_fast_2d_dataset(
        out_dir=out_dir,
        num_samples=20,
        size=32,
        seed=42,
        class_preset_idx=1,  # 5-Class CNN (happy/sad/neutral + cognitive + unknown)
        group_unknown=True,
        white_outside=True,
    )
    assert set(res["classes"]) == {"happy", "sad", "neutral", "cognitive", "unknown"}
    lines = [json.loads(ln) for ln in (out_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    cog_lines = [m for m in lines if m["label"] == "cognitive"]
    assert len(cog_lines) == 4
    img_c = cv2.imread(str(out_dir / cog_lines[0]["file"]), cv2.IMREAD_GRAYSCALE)
    assert img_c is not None and img_c.shape == (32, 32)
    assert int(img_c[0, 0]) == 255  # pure white exterior like smileys
