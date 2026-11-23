"""Non-GL tests for VisionEventRecorder, 3D-to-fisheye miss projection, and hard-example dataset export."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rcj_sim.core.maze_schema import load_maze
from rcj_sim.core.robot_controller import RobotController
from rcj_sim.render.fisheye_rig import FisheyeParams
from rcj_sim.server.vision_events import (
    VisionEventRecorder,
    export_events_to_dataset,
    load_run_vision_events,
    project_victim_to_fisheye,
)


def _dummy_det(*, detected: bool = False, label: str = "", conf: float = 0.0, boxes: list[dict] | None = None):
    return SimpleNamespace(detected=detected, label=label, conf=conf, boxes=boxes or [])


def test_project_victim_to_fisheye_in_view_and_out_of_view() -> None:
    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    assert maze is not None and maze.victims
    v = maze.victims[0]
    maze.victims = [v]
    robot = RobotController(maze=maze, wall_aabbs=[])
    calib = FisheyeParams()

    # Place robot in the victim's tile facing so left camera looks at victim's wall
    s = maze.settings.tile_size_m
    robot.x = (v.col + 0.5) * s
    robot.z = (v.row + 0.5) * s
    yaw_for_wall = {"north": 90.0, "east": 0.0, "south": 270.0, "west": 180.0}[v.wall_side]
    robot.yaw_rad = np.radians(yaw_for_wall)
    l_pos, l_rot, r_pos, r_rot, _, _ = robot.side_cameras_and_leds()

    box_l = project_victim_to_fisheye(v, maze, l_pos, l_rot, calib, 640, 480)
    box_r = project_victim_to_fisheye(v, maze, r_pos, r_rot, calib, 640, 480)
    assert box_l is not None
    assert (box_l.x1 - box_l.x0) >= 10.0 and (box_l.y1 - box_l.y0) >= 10.0
    assert box_r is None  # right camera faces away from the wall


def test_recorder_captures_fp_tp_miss_and_exports_dataset(tmp_path: Path) -> None:
    maze = load_maze(Path("assets/practice-2027.rcjmaze.json"))
    assert maze is not None and maze.victims
    v = maze.victims[0]
    maze.victims = [v]
    robot = RobotController(maze=maze, wall_aabbs=[])
    calib = FisheyeParams()

    s = maze.settings.tile_size_m
    robot.x = (v.col + 0.5) * s
    robot.z = (v.row + 0.5) * s
    robot.yaw_rad = np.radians({"north": 90.0, "east": 0.0, "south": 270.0, "west": 180.0}[v.wall_side])
    l_pos, l_rot, r_pos, r_rot, _, _ = robot.side_cameras_and_leds()

    rec = VisionEventRecorder(cooldown_s=0.0)
    run_dir = tmp_path / "run_01"
    rec.start_recording("run_01", run_dir)

    img = np.full((480, 640, 3), 120, dtype=np.uint8)
    # 1. Right camera detects with no victim -> FP; Left camera misses 3x -> miss (roi_miss)
    for _ in range(3):
        res = SimpleNamespace(
            left=_dummy_det(detected=False, boxes=[]),
            right=_dummy_det(detected=True, label="happy", conf=0.88, boxes=[{"x0": 100, "y0": 100, "x1": 180, "y1": 180, "label": "happy", "conf": 0.88}]),
        )
        rec.record_tick(
            maze=maze, robot=robot, calib=calib,
            l_bgr=img, r_bgr=img, result=res,
            l_pos=l_pos, l_rot=l_rot, r_pos=r_pos, r_rot=r_rot,
        )

    events = rec.list_events()
    kinds = {e.kind for e in events}
    assert "fp" in kinds
    assert "miss" in kinds
    miss_ev = next(e for e in events if e.kind == "miss")
    assert miss_ev.miss_reason == "roi_miss"
    assert miss_ev.gt_box is not None

    disk_events = load_run_vision_events(run_dir)
    assert len(disk_events) >= 2
    assert (run_dir / "vision_events" / f"{miss_ev.id}.jpg").is_file()

    # Export FP + miss into a dataset
    from rcj_sim.server.schemas.vision_events import VisionExportItem

    fp_ev = next(e for e in events if e.kind == "fp")
    out = export_events_to_dataset(
        datasets_root=tmp_path / "datasets",
        dataset_name="hard_ex_test",
        items=[
            VisionExportItem(id=fp_ev.id, label="negative", run_id="run_01"),
            VisionExportItem(id=miss_ev.id, label=miss_ev.suggested_label, run_id=None),
        ],
        recorder=rec,
        run_dir_resolver=lambda rid: tmp_path / rid,
        target_size=32,
    )
    assert out.exported == 2
    assert "negative" in out.classes
    meta_lines = (Path(out.dataset_dir) / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(meta_lines) == 2
    assert json.loads(meta_lines[0])["source"] == "hard_example"
