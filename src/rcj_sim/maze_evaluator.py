"""Fast headless/accelerated maze runner with ToF mapping and multi-combination vision evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Callable

from .fisheye_rig import DualFisheyeRig, FisheyeParams
from .maze_schema import MazeData, VictimSpec
from .mesh_builder import (
    WallAABB,
    build_alu_posts_mesh,
    build_floor_meshes,
    build_victim_mesh,
    build_walls_mesh,
)
from .pbr_renderer import LightingSettings, PBRRenderer
from .robot_controller import RobotController, VictimSignalConfig
from .textures import (
    generate_alu_extrusion_pbr,
    generate_floor_tile_pbr,
    generate_victim_pbr,
    generate_white_wall_pbr,
)
from .vision_pipeline import VISION_PRESETS, VisionGraph, build_preset_graph, load_vision_graph, read_gl_texture_bgr


@dataclass
class EvalCombo:
    """Single vision + navigation configuration to benchmark on a maze."""

    name: str
    preset_idx: int = 8  # 1-based index into VISION_PRESETS, 0=custom_graph, -1=file_path
    num_rays: int = 16
    sat_thresh: int = 55
    val_black: int = 65
    onnx_path: str = ""
    target_speed: float = 0.28
    only_when_cognitive: bool | None = None
    file_path: str = ""
    custom_graph: VisionGraph | None = None


@dataclass
class EvalResult:
    """Quantitative mapping + victim-detection evaluation result for one combo."""

    combo_name: str
    sim_time_s: float
    wall_time_s: float
    speedup: float
    tiles_visited: int
    total_tiles: int
    coverage_pct: float
    wall_accuracy_pct: float
    victims_expected: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    subtype_matches: int
    subtype_total: int
    avg_vision_ms: float
    victim_matches: list[dict[str, Any]] = field(default_factory=list)
    visited_tiles: list[tuple[int, int, int]] = field(default_factory=list)
    discovered_walls: dict[tuple[int, int, int], list[str]] = field(default_factory=dict)
    mapped_victims: list[dict[str, Any]] = field(default_factory=list)
    replay_frames: list[Any] = field(default_factory=list)


def default_eval_combos() -> list[EvalCombo]:
    """Build a practical default suite of vision combinations to compare."""
    return [
        EvalCombo(name="P1: Smiley Adaptive+Ellipse", preset_idx=1),
        EvalCombo(name="P5: Canny+ConvexHull", preset_idx=5),
        EvalCombo(name="P7: Modular ROI (12 rays)", preset_idx=7, num_rays=12),
        EvalCombo(name="P7: Modular ROI (16 rays)", preset_idx=7, num_rays=16),
        EvalCombo(name="P8: Cog Ray-Sampler (12 rays)", preset_idx=8, num_rays=12),
        EvalCombo(name="P8: Cog Ray-Sampler (16 rays)", preset_idx=8, num_rays=16),
        EvalCombo(name="P8: Cog Ray-Sampler (24 rays)", preset_idx=8, num_rays=24),
        EvalCombo(name="P9: ROI->CNN->Cog (16 rays)", preset_idx=9, num_rays=16),
    ]


def discover_pipeline_combos(root_dir: Path) -> list[EvalCombo]:
    """Discover saved .json vision pipeline files under assets/vision_pipelines."""
    combos: list[EvalCombo] = []
    pdir = root_dir / "assets" / "vision_pipelines"
    if pdir.exists():
        for jp in sorted(pdir.glob("*.json")):
            combos.append(EvalCombo(name=f"File: {jp.stem}", preset_idx=-1, file_path=str(jp)))
    return combos


def build_combo_graph(combo: EvalCombo) -> VisionGraph:
    """Instantiate a VisionGraph for the given EvalCombo and apply parameter overrides."""
    if combo.file_path:
        g = load_vision_graph(Path(combo.file_path))
    elif combo.preset_idx == 0 and combo.custom_graph is not None:
        g = VisionGraph.from_dict(combo.custom_graph.to_dict())
    else:
        idx = max(1, min(len(VISION_PRESETS), int(combo.preset_idx)))
        g = build_preset_graph(idx)

    for node in g.nodes.values():
        if node.op == "cognitive_rings":
            node.params["num_rays"] = int(combo.num_rays)
            node.params["sat_thresh"] = int(combo.sat_thresh)
            node.params["val_black"] = int(combo.val_black)
            if combo.only_when_cognitive is not None:
                node.params["only_when_cognitive"] = bool(combo.only_when_cognitive)
        elif node.op == "onnx_classifier" and combo.onnx_path:
            node.params["model_path"] = str(combo.onnx_path)
    return g


def _expected_sub_label(v: VictimSpec) -> str:
    """Return canonical expected sub-state string for a ground-truth VictimSpec."""
    if v.type != "cognitive":
        return v.subtype
    vals = {"#212121": -2, "#d32f2f": -1, "#fbc02d": 0, "#388e3c": 1, "#1976d2": 2}
    s = sum(vals.get(c.lower(), 0) for c in (v.rings or []))
    if s == 2:
        return "HARMED (2)"
    if s == 1:
        return "STABLE (1)"
    if s == 0:
        return "UNHARMED (0)"
    return f"SUM={s}"


def _extract_cog_sub_label(graph: VisionGraph) -> str:
    for node in graph.nodes.values():
        if node.op == "cognitive_rings" and node.last_info and node.last_info != "gated":
            return str(node.last_info)
    return ""


def _score_victims(
    gt_victims: list[VictimSpec],
    mapped_victims: list[dict[str, Any]],
    maze: MazeData | None = None,
) -> tuple[int, int, int, int, int, list[dict[str, Any]]]:
    """Match mapped victim detections against ground-truth VictimSpec list."""
    used_det: set[int] = set()
    matches: list[dict[str, Any]] = []
    tp = 0
    sub_ok = 0
    sub_tot = 0

    for gt in gt_victims:
        best_idx = -1
        best_dist = 999.0
        for di, det in enumerate(mapped_victims):
            if di in used_det:
                continue
            d_tile = abs(int(det["col"]) - gt.col) + abs(int(det["row"]) - gt.row)
            if d_tile > 1:
                continue
            # Match either same tile+wall or adjacent tile facing same victim
            score = d_tile + (0.0 if det["wall_side"] == gt.wall_side else 0.4)
            if score < best_dist:
                best_dist = score
                best_idx = di

        exp_sub = _expected_sub_label(gt)
        if best_idx >= 0:
            used_det.add(best_idx)
            det = mapped_victims[best_idx]
            det_lbl = str(det.get("label", "")).lower()
            det_sub = str(det.get("sub_label", ""))
            # CNN outputs "happy"/"sad"/"neutral" directly while GT has type="smiley", subtype="happy"/"sad"/"neutral"
            if gt.type == "smiley":
                lbl_match = det_lbl in (gt.subtype.lower(), "smiley")
            elif gt.type == "cognitive":
                lbl_match = (det_lbl == "cognitive") or ("(" in det_sub or "SUM=" in det_sub)
            else:
                lbl_match = det_lbl == gt.type.lower()
            if lbl_match:
                tp += 1
            if gt.type == "cognitive":
                sub_tot += 1
                if exp_sub in det_sub:
                    sub_ok += 1
            matches.append({
                "gt": f"({gt.col},{gt.row}) {gt.wall_side} {gt.type} {exp_sub}",
                "detected": f"({det['col']},{det['row']}) {det['wall_side']} {det_lbl} {det_sub}".strip(),
                "status": "MATCH" if lbl_match else "WRONG_TYPE",
                "conf": det.get("conf", 0.0),
                "pose": det.get("pose"),
                "sim_time_s": det.get("sim_time_s", 0.0),
                "snapshot_bgr": det.get("snapshot_bgr"),
                "ann_bgr": det.get("ann_bgr"),
            })
        else:
            if gt.type == "cognitive":
                sub_tot += 1
            gt_pose = None
            if maze is not None:
                gx, gz = maze.tile_center_xz(gt.col, gt.row)
                gy = maze.elevation_at(gx, gz)
                # Right camera faces -left_vec; orient yaw so right cam looks at gt.wall_side
                yaw_map = {"north": math.pi * 0.5, "east": 0.0, "south": -math.pi * 0.5, "west": math.pi}
                gt_pose = (gx, gy, gz, yaw_map.get(gt.wall_side, 0.0))
            matches.append({
                "gt": f"({gt.col},{gt.row}) {gt.wall_side} {gt.type} {exp_sub}",
                "detected": "(missed)",
                "status": "MISSED",
                "conf": 0.0,
                "pose": gt_pose,
                "sim_time_s": 0.0,
                "snapshot_bgr": None,
                "ann_bgr": None,
            })

    fp = max(0, len(mapped_victims) - len(used_det))
    fn = max(0, len(gt_victims) - tp)
    for di, det in enumerate(mapped_victims):
        if di not in used_det:
            matches.append({
                "gt": "(none)",
                "detected": f"({det['col']},{det['row']}) {det['wall_side']} {det.get('label', '')} {det.get('sub_label', '')}".strip(),
                "status": "FALSE_POS",
                "conf": det.get("conf", 0.0),
                "pose": det.get("pose"),
                "sim_time_s": det.get("sim_time_s", 0.0),
                "snapshot_bgr": det.get("snapshot_bgr"),
                "ann_bgr": det.get("ann_bgr"),
            })
    return tp, fp, fn, sub_ok, sub_tot, matches


def build_eval_scene(ctx: Any, maze: MazeData) -> tuple[PBRRenderer, DualFisheyeRig, list[WallAABB]]:
    """Create PBRRenderer, DualFisheyeRig, and wall AABBs on an existing ModernGL context."""
    extent = max(maze.cols, maze.rows) * maze.settings.tile_size_m
    renderer = PBRRenderer(ctx, maze_extent_m=extent)
    rig = DualFisheyeRig(ctx, cube_size=192, out_width=320, out_height=240)

    wall_mat = renderer.upload_material(generate_white_wall_pbr(size=256), metallic=0.0)
    alu_mat = renderer.upload_material(generate_alu_extrusion_pbr(size=128), metallic=0.85)

    f_meshes = build_floor_meshes(maze)
    for ftype, mesh in f_meshes.items():
        if len(mesh.indices) == 0:
            continue
        mat = renderer.upload_material(generate_floor_tile_pbr(ftype, size=128), metallic=0.65 if ftype == "silver" else 0.0)
        item = renderer.create_draw_item(mesh, mat)
        if item:
            renderer.static_items.append(item)

    w_mesh, w_aabbs = build_walls_mesh(maze)
    w_item = renderer.create_draw_item(w_mesh, wall_mat)
    if w_item:
        renderer.static_items.append(w_item)

    p_mesh, p_aabbs = build_alu_posts_mesh(maze)
    p_item = renderer.create_draw_item(p_mesh, alu_mat)
    if p_item:
        renderer.static_items.append(p_item)
    w_aabbs.extend(p_aabbs)

    for v in maze.victims:
        v_mesh = build_victim_mesh(maze, v)
        v_mat = renderer.upload_material(generate_victim_pbr(v, size=256), metallic=0.0)
        v_item = renderer.create_draw_item(v_mesh, v_mat)
        if v_item:
            renderer.static_items.append(v_item)

    return renderer, rig, w_aabbs


def _build_headless_scene(maze: MazeData) -> tuple[Any, PBRRenderer, DualFisheyeRig, list[WallAABB]]:
    """Create a standalone offscreen ModernGL context, PBRRenderer, and DualFisheyeRig for maze eval."""
    import moderngl

    ctx = moderngl.create_standalone_context()
    renderer, rig, w_aabbs = build_eval_scene(ctx, maze)
    return ctx, renderer, rig, w_aabbs


def run_single_combo_eval(
    maze: MazeData,
    combo: EvalCombo,
    wall_aabbs: list[WallAABB],
    renderer: PBRRenderer,
    rig: DualFisheyeRig,
    lighting: LightingSettings | None = None,
    fisheye: FisheyeParams | None = None,
    max_sim_s: float = 45.0,
    cam_hz: float = 12.0,
    dt: float = 0.025,
) -> EvalResult:
    """Fast-forward simulate one vision/parameter combo through the maze with ToF mapping."""
    light = lighting or LightingSettings()
    lens = fisheye or FisheyeParams()
    graph = build_combo_graph(combo)
    graph.active_calib = lens

    robot = RobotController(maze, wall_aabbs)
    robot.auto_explore = True
    robot.mapping_enabled = True
    robot.pid.target_speed = float(combo.target_speed)
    robot.victim_signal.cfg = VictimSignalConfig(
        enabled=True,
        window_frames=4,
        min_same_frames=2,
        blink_duration_s=0.35,
    )

    cam_interval = 1.0 / max(1.0, float(cam_hz))
    next_cam_t = 0.0
    vis_ms_samples: list[float] = []
    n_steps = max(1, int(math.ceil(max_sim_s / dt)))
    total_tiles = max(1, len(maze.tiles))

    t_wall0 = time.perf_counter()
    for _ in range(n_steps):
        robot.update(dt, 0.0, 0.0)
        if robot._sim_time >= next_cam_t:
            next_cam_t += cam_interval
            robot_model = robot.model_matrix()
            l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = robot.side_cameras_and_leds()
            renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=light)
            rig.render(
                renderer=renderer,
                left_pos=l_pos,
                left_rot=l_rot,
                right_pos=r_pos,
                right_rot=r_rot,
                robot_model=robot_model,
                led_pos=led_pos,
                led_dir=led_dir,
                lighting=light,
                params=lens,
            )

            best_det: tuple[str, float] | None = None
            best_cam = "right"
            best_sub = ""
            best_src_bgr = None
            best_ann_bgr = None
            for cam_name, tex in (("left", rig.left.out_tex), ("right", rig.right.out_tex)):
                t0_v = time.perf_counter()
                src_bgr = read_gl_texture_bgr(tex)
                out_bgr = graph.evaluate(src_bgr)
                vis_ms_samples.append((time.perf_counter() - t0_v) * 1000.0)
                det = graph.last_detection
                sub = _extract_cog_sub_label(graph)
                # Only treat cognitive_rings as an algorithmic detection if >=3 rings were decoded (avoid 1-ring shadow noise)
                ring_len = (sub.rfind("]") - sub.find("[") - 1) if ("[" in sub and "]" in sub) else 0
                if det is None and ring_len >= 3 and ("(" in sub or "SUM=" in sub):
                    det = ("cognitive", 0.90)
                if det is not None and (best_det is None or det[1] > best_det[1]):
                    best_det = det
                    best_cam = cam_name
                    best_sub = sub
                    best_src_bgr = src_bgr
                    best_ann_bgr = out_bgr

            wall_ok = robot.has_left_wall() if best_cam == "left" else robot.has_right_wall()
            if best_det is not None and wall_ok:
                import cv2 as _cv2
                snap_s = _cv2.resize(best_src_bgr, (240, 180)) if best_src_bgr is not None else None
                ann_s = _cv2.resize(best_ann_bgr, (240, 180)) if best_ann_bgr is not None else None
                robot.record_mapped_victim(best_cam, best_det[0], sub_label=best_sub, conf=best_det[1], snapshot_bgr=snap_s, ann_bgr=ann_s)
            robot.victim_signal.update(cam_interval, robot.current_tile(), best_det, wall_ok=wall_ok)

        # Early exit once frontier explorer finishes all reachable tiles and returns to start
        if robot.run_finished:
            break

    wall_time_s = max(1e-4, time.perf_counter() - t_wall0)
    stats = robot.map_stats()
    tp, fp, fn, sub_ok, sub_tot, matches = _score_victims(maze.victims, robot.mapped_victims, maze=maze)
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else (1.0 if not maze.victims else 0.0)
    rec = tp / max(1, tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return EvalResult(
        combo_name=combo.name,
        sim_time_s=round(robot._sim_time, 2),
        wall_time_s=round(wall_time_s, 3),
        speedup=round(robot._sim_time / wall_time_s, 2),
        tiles_visited=int(stats["visited_tiles"]),
        total_tiles=int(stats["total_tiles"]),
        coverage_pct=round(float(stats["coverage_pct"]), 1),
        wall_accuracy_pct=round(float(stats["wall_accuracy_pct"]), 1),
        victims_expected=len(maze.victims),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(prec, 3),
        recall=round(rec, 3),
        f1=round(f1, 3),
        subtype_matches=sub_ok,
        subtype_total=sub_tot,
        avg_vision_ms=round(sum(vis_ms_samples) / max(1, len(vis_ms_samples)), 2),
        victim_matches=matches,
        visited_tiles=sorted(robot.visited_tiles),
        discovered_walls={k: sorted(v) for k, v in robot.discovered_walls.items()},
        mapped_victims=list(robot.mapped_victims),
        replay_frames=list(robot.replay_frames),
    )


def evaluate_combinations(
    maze: MazeData,
    combos: list[EvalCombo],
    max_sim_s: float = 45.0,
    cam_hz: float = 12.0,
    renderer: PBRRenderer | None = None,
    rig: DualFisheyeRig | None = None,
    wall_aabbs: list[WallAABB] | None = None,
    lighting: LightingSettings | None = None,
    fisheye: FisheyeParams | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> list[EvalResult]:
    """Evaluate multiple vision/parameter combinations on a maze with fast mapping."""
    own_ctx = None
    if renderer is None or rig is None or wall_aabbs is None:
        own_ctx, renderer, rig, wall_aabbs = _build_headless_scene(maze)

    results: list[EvalResult] = []
    try:
        for i, combo in enumerate(combos):
            if progress_cb is not None:
                progress_cb(i, len(combos), combo.name)
            res = run_single_combo_eval(
                maze=maze,
                combo=combo,
                wall_aabbs=wall_aabbs,
                renderer=renderer,
                rig=rig,
                lighting=lighting,
                fisheye=fisheye,
                max_sim_s=max_sim_s,
                cam_hz=cam_hz,
            )
            results.append(res)
    finally:
        if own_ctx is not None:
            own_ctx.release()

    results.sort(key=lambda r: (r.f1, r.coverage_pct, -r.avg_vision_ms), reverse=True)
    return results


@dataclass
class MazeEvalSession:
    """Incremental, non-blocking maze evaluation session stepped per render frame."""

    maze: MazeData
    combos: list[EvalCombo]
    renderer: PBRRenderer
    rig: DualFisheyeRig
    wall_aabbs: list[WallAABB]
    lighting: LightingSettings
    fisheye: FisheyeParams
    max_sim_s: float = 45.0
    cam_hz: float = 12.0
    dt: float = 0.025
    combo_idx: int = 0
    results: list[EvalResult] = field(default_factory=list)
    active_robot: RobotController | None = None
    active_graph: VisionGraph | None = None
    active_step: int = 0
    total_steps: int = 1
    next_cam_t: float = 0.0
    vis_ms_samples: list[float] = field(default_factory=list)
    combo_wall_t0: float = 0.0
    done: bool = False
    cancelled: bool = False


def start_eval_session(
    maze: MazeData,
    combos: list[EvalCombo],
    renderer: PBRRenderer,
    rig: DualFisheyeRig,
    wall_aabbs: list[WallAABB],
    lighting: LightingSettings | None = None,
    fisheye: FisheyeParams | None = None,
    max_sim_s: float = 45.0,
    cam_hz: float = 12.0,
    dt: float = 0.025,
) -> MazeEvalSession:
    """Initialize a non-blocking incremental MazeEvalSession."""
    sess = MazeEvalSession(
        maze=maze,
        combos=list(combos),
        renderer=renderer,
        rig=rig,
        wall_aabbs=wall_aabbs,
        lighting=lighting or LightingSettings(),
        fisheye=fisheye or FisheyeParams(),
        max_sim_s=max_sim_s,
        cam_hz=cam_hz,
        dt=dt,
        total_steps=max(1, int(math.ceil(max_sim_s / dt))),
    )
    if not sess.combos:
        sess.done = True
    else:
        _init_session_combo(sess)
    return sess


def _init_session_combo(sess: MazeEvalSession) -> None:
    combo = sess.combos[sess.combo_idx]
    graph = build_combo_graph(combo)
    graph.active_calib = sess.fisheye
    robot = RobotController(sess.maze, sess.wall_aabbs)
    robot.auto_explore = True
    robot.mapping_enabled = True
    robot.pid.target_speed = float(combo.target_speed)
    robot.victim_signal.cfg = VictimSignalConfig(
        enabled=True,
        window_frames=4,
        min_same_frames=2,
        blink_duration_s=0.35,
    )
    sess.active_robot = robot
    sess.active_graph = graph
    sess.active_step = 0
    sess.next_cam_t = 0.0
    sess.vis_ms_samples = []
    sess.combo_wall_t0 = time.perf_counter()


def _finalize_session_combo(sess: MazeEvalSession) -> None:
    robot = sess.active_robot
    if robot is None:
        return
    combo = sess.combos[sess.combo_idx]
    wall_time_s = max(1e-4, time.perf_counter() - sess.combo_wall_t0)
    stats = robot.map_stats()
    tp, fp, fn, sub_ok, sub_tot, matches = _score_victims(sess.maze.victims, robot.mapped_victims, maze=sess.maze)
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else (1.0 if not sess.maze.victims else 0.0)
    rec = tp / max(1, tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    sess.results.append(
        EvalResult(
            combo_name=combo.name,
            sim_time_s=round(robot._sim_time, 2),
            wall_time_s=round(wall_time_s, 3),
            speedup=round(robot._sim_time / wall_time_s, 2),
            tiles_visited=int(stats["visited_tiles"]),
            total_tiles=int(stats["total_tiles"]),
            coverage_pct=round(float(stats["coverage_pct"]), 1),
            wall_accuracy_pct=round(float(stats["wall_accuracy_pct"]), 1),
            victims_expected=len(sess.maze.victims),
            tp=tp,
            fp=fp,
            fn=fn,
            precision=round(prec, 3),
            recall=round(rec, 3),
            f1=round(f1, 3),
            subtype_matches=sub_ok,
            subtype_total=sub_tot,
            avg_vision_ms=round(sum(sess.vis_ms_samples) / max(1, len(sess.vis_ms_samples)), 2),
            victim_matches=matches,
            visited_tiles=sorted(robot.visited_tiles),
            discovered_walls={k: sorted(v) for k, v in robot.discovered_walls.items()},
            mapped_victims=list(robot.mapped_victims),
            replay_frames=list(robot.replay_frames),
        )
    )
    sess.results.sort(key=lambda r: (r.f1, r.coverage_pct, -r.avg_vision_ms), reverse=True)


def step_eval_session(sess: MazeEvalSession, budget_ms: float = 14.0) -> bool:
    """Advance the evaluation session within a per-frame time budget; returns True when finished."""
    if sess.done or sess.cancelled:
        sess.done = True
        return True

    t_frame0 = time.perf_counter()
    cam_interval = 1.0 / max(1.0, float(sess.cam_hz))
    total_tiles = max(1, len(sess.maze.tiles))

    while not sess.done and not sess.cancelled:
        robot = sess.active_robot
        graph = sess.active_graph
        if robot is None or graph is None:
            _init_session_combo(sess)
            robot = sess.active_robot
            graph = sess.active_graph
            assert robot is not None and graph is not None

        robot.update(sess.dt, 0.0, 0.0)
        sess.active_step += 1

        if robot._sim_time >= sess.next_cam_t:
            sess.next_cam_t += cam_interval
            robot_model = robot.model_matrix()
            l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = robot.side_cameras_and_leds()
            sess.renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=sess.lighting)
            sess.rig.render(
                renderer=sess.renderer,
                left_pos=l_pos,
                left_rot=l_rot,
                right_pos=r_pos,
                right_rot=r_rot,
                robot_model=robot_model,
                led_pos=led_pos,
                led_dir=led_dir,
                lighting=sess.lighting,
                params=sess.fisheye,
            )

            best_det: tuple[str, float] | None = None
            best_cam = "right"
            best_sub = ""
            best_src_bgr = None
            best_ann_bgr = None
            for cam_name, tex in (("left", sess.rig.left.out_tex), ("right", sess.rig.right.out_tex)):
                t0_v = time.perf_counter()
                src_bgr = read_gl_texture_bgr(tex)
                out_bgr = graph.evaluate(src_bgr)
                sess.vis_ms_samples.append((time.perf_counter() - t0_v) * 1000.0)
                det = graph.last_detection
                sub = _extract_cog_sub_label(graph)
                ring_len = (sub.rfind("]") - sub.find("[") - 1) if ("[" in sub and "]" in sub) else 0
                if det is None and ring_len >= 3 and ("(" in sub or "SUM=" in sub):
                    det = ("cognitive", 0.90)
                if det is not None and (best_det is None or det[1] > best_det[1]):
                    best_det = det
                    best_cam = cam_name
                    best_sub = sub
                    best_src_bgr = src_bgr
                    best_ann_bgr = out_bgr

            wall_ok = robot.has_left_wall() if best_cam == "left" else robot.has_right_wall()
            if best_det is not None and wall_ok:
                import cv2 as _cv2
                snap_s = _cv2.resize(best_src_bgr, (240, 180)) if best_src_bgr is not None else None
                ann_s = _cv2.resize(best_ann_bgr, (240, 180)) if best_ann_bgr is not None else None
                robot.record_mapped_victim(best_cam, best_det[0], sub_label=best_sub, conf=best_det[1], snapshot_bgr=snap_s, ann_bgr=ann_s)
            robot.victim_signal.update(cam_interval, robot.current_tile(), best_det, wall_ok=wall_ok)

        combo_finished = sess.active_step >= sess.total_steps or robot.run_finished
        if combo_finished:
            _finalize_session_combo(sess)
            sess.combo_idx += 1
            if sess.combo_idx >= len(sess.combos):
                sess.done = True
                return True
            _init_session_combo(sess)

        if (time.perf_counter() - t_frame0) * 1000.0 >= budget_ms:
            break

    return sess.done
