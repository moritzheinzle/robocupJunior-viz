"""Tests for 2027 maze generation, victim textures, and STEP robot geometry."""

from __future__ import annotations
from pathlib import Path
import numpy as np

from rcj_sim.dataset.pose_sampler import randomize_victim_in_place
from rcj_sim.core.maze_generator import GeneratorConfig, generate_rcjmaze_2027, save_rcjmaze_json
from rcj_sim.core.maze_schema import SmileyStyle, VictimSpec, load_maze
from rcj_sim.render.mesh_builder import build_robot_meshes
from rcj_sim.render.textures import generate_victim_pbr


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


def test_victim_signal_stand_blink_consensus_and_new_tile_rearm() -> None:
    from rcj_sim.core.robot_controller import VictimSignalConfig, VictimSignalController

    cfg = VictimSignalConfig(enabled=True, window_frames=5, min_same_frames=3, blink_duration_s=5.0, blink_hz=2.0)
    vs = VictimSignalController(cfg)

    tile_a = (1, 1, 0)
    # 2 frames of happy + 1 unknown -> not enough yet
    assert vs.update(0.05, tile_a, ("happy", 0.9)) is False
    assert vs.update(0.05, tile_a, ("unknown", 0.9)) is False
    assert vs.update(0.05, tile_a, ("happy", 0.9)) is False
    assert vs.signaling is False

    # 3rd happy within 5-frame window -> triggers stand & blink
    assert vs.update(0.05, tile_a, ("happy", 0.92)) is True
    assert vs.signaling is True
    assert vs.signal_label == "happy"
    assert vs.armed is False
    assert vs.total_victims_found == 1

    # Complete 5.0s blink duration -> stops signaling, stays disarmed in same tile
    for _ in range(55):
        vs.update(0.1, tile_a, ("happy", 0.95))
    assert vs.signaling is False
    assert vs.armed is False
    assert vs.total_victims_found == 1

    # Even 10 more detections on tile_a will NOT re-trigger
    for _ in range(10):
        assert vs.update(0.05, tile_a, ("happy", 0.95)) is False
    assert vs.total_victims_found == 1

    # Enter new field tile_b -> re-arms!
    tile_b = (2, 1, 0)
    assert vs.update(0.05, tile_b, ("sad", 0.88)) is False
    assert vs.armed is True
    assert vs.update(0.05, tile_b, ("sad", 0.88)) is False
    assert vs.update(0.05, tile_b, ("sad", 0.88)) is True
    assert vs.signal_label == "sad"
    assert vs.total_victims_found == 2

    # Enter tile_c -> cognitive target rings also trigger stand & blink
    tile_c = (3, 1, 0)
    for _ in range(55):
        vs.update(0.1, tile_c, None)
    assert vs.update(0.05, tile_c, ("cognitive", 0.90)) is False
    assert vs.update(0.05, tile_c, ("cognitive", 0.90)) is False
    assert vs.update(0.05, tile_c, ("cognitive", 0.90)) is True
    assert vs.signal_label == "cognitive"
    assert vs.total_victims_found == 3

    # wall_ok=False (right ToFs don't both see a wall) -> must NOT trigger stand & blink
    tile_d = (0, 2, 0)
    for _ in range(55):
        vs.update(0.1, tile_d, None, wall_ok=False)
    for _ in range(6):
        assert vs.update(0.05, tile_d, ("happy", 0.95), wall_ok=False) is False
    assert vs.signaling is False
    assert vs.total_victims_found == 3


def test_7_tof_sensor_layout(tmp_path: Path) -> None:
    from rcj_sim.render.mesh_builder import build_walls_mesh
    from rcj_sim.core.robot_controller import RobotController

    out_p = tmp_path / "tof_maze.rcjmaze.json"
    save_rcjmaze_json(generate_rcjmaze_2027(GeneratorConfig(width=4, height=4, seed=42)), out_p)
    maze = load_maze(out_p)
    _, wall_aabbs = build_walls_mesh(maze)
    rc = RobotController(maze=maze, wall_aabbs=wall_aabbs)
    rc.update(0.016, 0.0, 0.0)
    segs, _ = rc.debug_rays()
    assert len(segs) == 7
    assert rc.tof_front_left > 0.0 and rc.tof_front_right > 0.0
    assert rc.tof_left_front > 0.0 and rc.tof_left_rear > 0.0
    assert rc.tof_right_front > 0.0 and rc.tof_right_rear > 0.0
    assert rc.tof_back > 0.0


def test_pid_turns_stay_centered_in_tile() -> None:
    """Both frontier and wall-follow policies must drive to the tile center before turning."""
    import math
    from rcj_sim.core.robot_controller import RobotController
    from rcj_sim.render.mesh_builder import build_alu_posts_mesh, build_walls_mesh

    root = Path(__file__).resolve().parents[1]
    for maze_name in ("sample_maze.json", "practice-2027.rcjmaze.json"):
        maze = load_maze(root / "assets" / maze_name)
        _, w_aabbs = build_walls_mesh(maze)
        _, p_aabbs = build_alu_posts_mesh(maze)
        aabbs = w_aabbs + p_aabbs
        for mode in ("frontier", "wall_follow"):
            rc = RobotController(maze=maze, wall_aabbs=aabbs)
            rc.auto_explore = True
            rc.explore_mode = mode
            rc.pid.sensor_noise_mm = 0.0
            was_turning = False
            fwd_offsets: list[float] = []
            for _ in range(1800):
                rc.update(1.0 / 60.0, 0.0, 0.0)
                if rc._turning and not was_turning:
                    tile = rc.current_tile()
                    cx, cz = maze.tile_center_xz(tile[0], tile[1])
                    dx, dz = rc.x - cx, rc.z - cz
                    fwd_off = dx * math.sin(rc.yaw_rad) + dz * math.cos(rc.yaw_rad)
                    fwd_offsets.append(abs(fwd_off))
                was_turning = rc._turning
                if len(fwd_offsets) >= 8 or rc.run_finished:
                    break
            assert len(fwd_offsets) >= 4, f"{maze_name}/{mode} did not execute enough turns"
            assert max(fwd_offsets) < 0.012, (
                f"{maze_name}/{mode} turned too far from tile center: max={max(fwd_offsets)*100:.2f}cm"
            )
