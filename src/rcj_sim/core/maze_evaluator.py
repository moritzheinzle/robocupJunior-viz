"""Fast headless/accelerated maze runner with ToF mapping and multi-combination vision evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Callable

import cv2
import numpy as np

from ..render.fisheye_rig import DualFisheyeRig, FisheyeParams
from .victim_mapper import victim_along_world
from .maze_schema import MazeData, VictimSpec
from ..render.mesh_builder import WallAABB, build_alu_posts_mesh, build_floor_meshes, build_victim_mesh, build_walls_mesh
from ..render.pbr_renderer import LightingSettings, PBRRenderer
from .robot_controller import RobotController, VictimSignalConfig
from ..render.textures import generate_alu_extrusion_pbr, generate_floor_tile_pbr, generate_victim_pbr, generate_white_wall_pbr
from ..vision.presets import VISION_PRESETS, build_preset_graph
from ..vision.graph import VisionGraph, load_vision_graph
from ..vision.gl_interop import read_gl_texture_bgr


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
    # True for user-supplied graphs (tab snapshot, added file): evaluate the graph exactly as saved, without the
    # ``num_rays``/``sat_thresh``/``val_black``/``onnx_path`` overrides that the built-in presets get.
    keep_params: bool = False
    # Where the combo came from (kind, path, hash, tab id ...), recorded in the run config; not used by the session.
    source: dict[str, Any] = field(default_factory=dict)


# Render size of the evaluation rig (``build_eval_scene``); recorded with the run so a debug re-render matches.
EVAL_CUBE_SIZE = 320
EVAL_OUT_W = 640
EVAL_OUT_H = 480


@dataclass
class DebugFrame:
    """One evaluated camera frame of a combo: the pose that was rendered plus what the eval decided there.

    The list of these is stored with the run (``debug/frames.npz``) so a finished eval can re-render any frame.
    """

    sim_time_s: float
    x: float
    y: float
    z: float
    yaw_rad: float
    pitch_rad: float
    tile: tuple[int, int, int]
    has_left_wall: bool
    has_right_wall: bool
    det_cam: str = ""  # "left" | "right" | "" (no detection this frame)
    det_label: str = ""
    det_conf: float = 0.0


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
    debug_frames: list[DebugFrame] = field(default_factory=list)
    graph_dict: dict[str, Any] | None = None  # the graph exactly as it ran (after preset overrides)


@dataclass
class _CachedCamFrame:
    """Single recorded camera + robot pose snapshot for deterministic cross-combo replay."""

    sim_time_s: float
    x: float
    y: float
    z: float
    yaw_rad: float
    pitch_rad: float
    tile: tuple[int, int, int]
    has_left_wall: bool
    has_right_wall: bool
    left_bgr: np.ndarray
    right_bgr: np.ndarray


@dataclass
class _CachedTrajectory:
    """Cached physics trajectory, SLAM map, and rendered stereo fisheye frames."""

    frames: list[_CachedCamFrame]
    final_sim_time: float
    final_pose: tuple[float, float, float, float, float]
    visited_tiles: set[tuple[int, int, int]]
    discovered_walls: dict[tuple[int, int, int], set[str]]
    discovered_open: dict[tuple[int, int, int], set[str]]
    replay_frames: list[Any]


_PhysicsKey = tuple[float, float, float, float]


def _physics_cache_key(combo: EvalCombo, max_sim_s: float, cam_hz: float, dt: float) -> _PhysicsKey:
    return (
        round(float(combo.target_speed), 6),
        round(float(max_sim_s), 6),
        round(float(cam_hz), 6),
        round(float(dt), 6),
    )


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
    if combo.preset_idx == 0 and combo.custom_graph is not None:
        g = VisionGraph.from_dict(combo.custom_graph.to_dict())
    elif combo.file_path:
        g = load_vision_graph(Path(combo.file_path))
    else:
        idx = max(1, min(len(VISION_PRESETS), int(combo.preset_idx)))
        g = build_preset_graph(idx)

    if combo.keep_params:
        return g
    for node in g.nodes.values():
        if node.op == "cognitive_rings":
            node.params["num_rays"] = int(combo.num_rays)
            node.params["sat_thresh"] = int(combo.sat_thresh)
            node.params["val_black"] = int(combo.val_black)
            if combo.only_when_cognitive is not None:
                node.params["only_when_cognitive"] = bool(combo.only_when_cognitive)
        elif node.op == "onnx_classifier" and combo.onnx_path:
            node.params["onnx_path"] = str(combo.onnx_path)
    return g


ALONG_MATCH_M = 0.12  # a measured record matches a target within this distance along its wall

_RING_SCORES = {
    "#1e1e1e": -2,  # RCJMaze 2027.1 loader maps "black" to this
    "#212121": -2,
    "#d32f2f": -1,
    "#fbc02d": 0,
    "#388e3c": 1,
    "#1976d2": 2,
}


def _ring_score(hex_col: str) -> int:
    """Score of one ring colour (black -2, red -1, yellow 0, green +1, blue +2); unknown colours score 0 (e.g. a card-white ring)."""
    return _RING_SCORES.get(str(hex_col).lower(), 0)


def _expected_sub_label(v: VictimSpec) -> str:
    """Return canonical expected sub-state string for a ground-truth VictimSpec."""
    if v.type != "cognitive":
        return v.subtype
    s = sum(_ring_score(c) for c in (v.rings or []))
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


def is_decoy_victim(v: VictimSpec) -> bool:
    """A decoy is no victim (RCJMAZE_2027_SPEC.md: a cognitive target with ring sum not in {0, 1, 2} is "fake"; the
    generator also marks smiley decoys ``fake_*``): reporting it is a false positive, ignoring it counts as nothing."""
    sub = str(v.subtype)
    if sub.startswith("fake"):
        return True
    if v.type == "cognitive":
        return sum(_ring_score(c) for c in (v.rings or [])) not in (0, 1, 2)
    return v.type == "smiley" and sub not in ("happy", "sad", "neutral")


def expected_victims(gt_victims: list[VictimSpec]) -> list[VictimSpec]:
    """The targets the robot should report (decoys excluded); the single helper eval, benchmark and diagnosis share."""
    return [v for v in gt_victims if not is_decoy_victim(v)]


def _score_victims(
    gt_victims: list[VictimSpec],
    mapped_victims: list[dict[str, Any]],
    maze: MazeData | None = None,
) -> tuple[int, int, int, int, int, list[dict[str, Any]]]:
    """Match mapped victim detections against the ground truth. Decoys are not expected: a record that lands on one
    is a false positive (status ``FALSE_POS`` in the decoy's slot), an unreported decoy is ``IGNORED`` and counts as
    nothing. ``matches`` has one entry per ``gt_victims`` item in order, then one per unmatched record."""
    # Greedy global assignment, best pair first. Records with a measured position (``along``) must sit on the victim's
    # tile and wall and are compared along the wall; legacy records (no ROI) keep the tile+-1 rule.
    pairs: list[tuple[float, int, int]] = []
    for gi, gt in enumerate(gt_victims):
        g_along = victim_along_world(maze, gt) if maze is not None else None
        for di, det in enumerate(mapped_victims):
            d_tile = abs(int(det["col"]) - gt.col) + abs(int(det["row"]) - gt.row)
            along = det.get("along")
            if along is not None and g_along is not None:
                if d_tile != 0 or det["wall_side"] != gt.wall_side:
                    continue
                score = abs(float(along) - g_along)
                if score > ALONG_MATCH_M:
                    continue
            else:
                if d_tile > 1:
                    continue
                score = d_tile + (0.0 if det["wall_side"] == gt.wall_side else 0.4)
            pairs.append((score, gi, di))
    pairs.sort()
    gt_to_det: dict[int, int] = {}
    used_det: set[int] = set()
    for _score, gi, di in pairs:
        if gi in gt_to_det or di in used_det:
            continue
        gt_to_det[gi] = di
        used_det.add(di)

    def _row(gt: VictimSpec, gt_txt: str, det: dict[str, Any] | None, status: str, sub_hit: bool | None, missing: str) -> dict[str, Any]:
        return {
            "gt_type": gt.type,
            "sub_ok": sub_hit,
            "gt": gt_txt,
            "detected": (
                f"({det['col']},{det['row']}) {det['wall_side']} {str(det.get('label', '')).lower()} {det.get('sub_label', '')}".strip()
                if det else missing
            ),
            "status": status,
            "conf": det.get("conf", 0.0) if det else 0.0,
            "pose": det.get("pose") if det else None,
            "sim_time_s": det.get("sim_time_s", 0.0) if det else 0.0,
            "snapshot_bgr": det.get("snapshot_bgr") if det else None,
            "ann_bgr": det.get("ann_bgr") if det else None,
        }

    matches: list[dict[str, Any]] = []
    tp = 0
    sub_ok = 0
    sub_tot = 0
    n_expected = 0
    for gi, gt in enumerate(gt_victims):
        exp_sub = _expected_sub_label(gt)
        det = mapped_victims[gt_to_det[gi]] if gi in gt_to_det else None
        if is_decoy_victim(gt):
            matches.append(_row(gt, f"({gt.col},{gt.row}) {gt.wall_side} decoy {exp_sub}", det,
                                "FALSE_POS" if det else "IGNORED", None, "(ignored)"))
            continue
        n_expected += 1
        gt_txt = f"({gt.col},{gt.row}) {gt.wall_side} {gt.type} {exp_sub}"
        if gt.type == "cognitive":
            sub_tot += 1
        if det is None:
            row = _row(gt, gt_txt, None, "MISSED", None, "(missed)")
            if maze is not None:
                gx, gz = maze.tile_center_xz(gt.col, gt.row)
                gy = maze.elevation_at(gx, gz)
                # Right camera faces -left_vec; orient yaw so right cam looks at gt.wall_side
                yaw_map = {"north": math.pi * 0.5, "east": 0.0, "south": -math.pi * 0.5, "west": math.pi}
                row["pose"] = (gx, gy, gz, yaw_map.get(gt.wall_side, 0.0))
            matches.append(row)
            continue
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
        sub_hit: bool | None = None
        if gt.type == "cognitive":
            sub_hit = exp_sub in det_sub
            if sub_hit:
                sub_ok += 1
        matches.append(_row(gt, gt_txt, det, "MATCH" if lbl_match else "WRONG_TYPE", sub_hit, ""))

    fp = len(mapped_victims) - sum(1 for gi in gt_to_det if not is_decoy_victim(gt_victims[gi]))
    fn = max(0, n_expected - tp)
    for di, det in enumerate(mapped_victims):
        if di not in used_det:
            matches.append({**_row(gt_victims[0], "(none)", det, "FALSE_POS", None, ""), "gt_type": ""} if gt_victims else {
                "gt_type": "", "sub_ok": None, "gt": "(none)", "status": "FALSE_POS", "detected": f"({det['col']},{det['row']}) {det['wall_side']} {det.get('label', '')}", "conf": det.get("conf", 0.0),
                "pose": det.get("pose"), "sim_time_s": det.get("sim_time_s", 0.0), "snapshot_bgr": None, "ann_bgr": None})
    return tp, fp, fn, sub_ok, sub_tot, matches


def _create_eval_robot(
    maze: MazeData,
    wall_aabbs: list[WallAABB],
    target_speed: float,
) -> RobotController:
    """Create a fresh RobotController configured for deterministic maze evaluation."""
    robot = RobotController(maze, wall_aabbs)
    robot.auto_explore = True
    robot.mapping_enabled = True
    robot.pid.target_speed = float(target_speed)
    robot.victim_signal.cfg = VictimSignalConfig(
        enabled=True,
        window_frames=4,
        min_same_frames=2,
        blink_duration_s=0.35,
    )
    return robot


def _render_camera_pair(
    robot: RobotController,
    renderer: PBRRenderer,
    rig: DualFisheyeRig,
    lighting: LightingSettings,
    fisheye: FisheyeParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Render both side fisheye cameras and read back BGR frames."""
    robot_model = robot.model_matrix()
    l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = robot.side_cameras_and_leds()
    renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=lighting)
    rig.render(
        renderer=renderer,
        left_pos=l_pos,
        left_rot=l_rot,
        right_pos=r_pos,
        right_rot=r_rot,
        robot_model=robot_model,
        led_pos=led_pos,
        led_dir=led_dir,
        lighting=lighting,
        params=fisheye,
    )
    left_bgr = read_gl_texture_bgr(rig.left.out_tex)
    right_bgr = read_gl_texture_bgr(rig.right.out_tex)
    return left_bgr, right_bgr


def graph_detection(graph: VisionGraph) -> tuple[tuple[str, float] | None, str]:
    """The detection the eval takes from a graph that just ran: ``(detection, cognitive sub label)``."""
    det = graph.last_detection
    sub = _extract_cog_sub_label(graph)
    # Only treat cognitive_rings as an algorithmic detection if >=3 rings were decoded (avoid 1-ring shadow noise)
    ring_len = (sub.rfind("]") - sub.find("[") - 1) if ("[" in sub and "]" in sub) else 0
    if det is None and ring_len >= 3 and ("(" in sub or "SUM=" in sub):
        det = ("cognitive", 0.90)
    return det, sub


def _evaluate_camera_pair(
    graph: VisionGraph,
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    vis_ms_samples: list[float],
) -> tuple[tuple[str, float] | None, str, str, np.ndarray | None, np.ndarray | None, tuple[float, float, float, float] | None]:
    """Run vision graph on left & right BGR images and pick the highest-confidence detection."""
    best_det: tuple[str, float] | None = None
    best_cam = "right"
    best_sub = ""
    best_src_bgr: np.ndarray | None = None
    best_ann_bgr: np.ndarray | None = None
    best_roi: tuple[float, float, float, float] | None = None

    for cam_name, src_bgr in (("left", left_bgr), ("right", right_bgr)):
        t0_v = time.perf_counter()
        out_bgr = graph.evaluate(src_bgr)
        vis_ms_samples.append((time.perf_counter() - t0_v) * 1000.0)
        det, sub = graph_detection(graph)
        if det is not None and (best_det is None or det[1] > best_det[1]):
            best_det = det
            best_cam = cam_name
            best_sub = sub
            best_src_bgr = src_bgr
            best_ann_bgr = out_bgr
            rois = list(graph.last_rois)  # the classifier labels the largest ROI, listed first (see _cam_detection)
            rb = rois[0].get("src_bbox", rois[0].get("bbox")) if rois else None
            best_roi = tuple(float(v) for v in rb) if rb is not None else None  # type: ignore[assignment]

    return best_det, best_cam, best_sub, best_src_bgr, best_ann_bgr, best_roi


def _log_debug_frame(
    sess: MazeEvalSession,
    robot: RobotController,
    tile: tuple[int, int, int],
    has_l: bool,
    has_r: bool,
    best_det: tuple[str, float] | None,
    best_cam: str,
) -> None:
    sess.debug_log.append(
        DebugFrame(
            sim_time_s=float(robot._sim_time),
            x=float(robot.x),
            y=float(robot.y),
            z=float(robot.z),
            yaw_rad=float(robot.yaw_rad),
            pitch_rad=float(robot.pitch_rad),
            tile=(int(tile[0]), int(tile[1]), int(tile[2])),
            has_left_wall=bool(has_l),
            has_right_wall=bool(has_r),
            det_cam=best_cam if best_det is not None else "",
            det_label=best_det[0] if best_det is not None else "",
            det_conf=float(best_det[1]) if best_det is not None else 0.0,
        )
    )


def _record_vision_step(
    robot: RobotController,
    cam_interval: float,
    tile: tuple[int, int, int],
    has_left_wall: bool,
    has_right_wall: bool,
    best_det: tuple[str, float] | None,
    best_cam: str,
    best_sub: str,
    best_src_bgr: np.ndarray | None,
    best_ann_bgr: np.ndarray | None,
    best_roi: tuple[float, float, float, float] | None = None,
    fisheye: FisheyeParams | None = None,
) -> None:
    """Record detected victim snapshot onto the robot map and update the victim signal state."""
    wall_ok = has_left_wall if best_cam == "left" else has_right_wall
    if best_det is not None and wall_ok:
        snap_s = cv2.resize(best_src_bgr, (240, 180)) if best_src_bgr is not None else None
        ann_s = cv2.resize(best_ann_bgr, (240, 180)) if best_ann_bgr is not None else None
        robot.record_mapped_victim(
            best_cam,
            best_det[0],
            sub_label=best_sub,
            conf=best_det[1],
            snapshot_bgr=snap_s,
            ann_bgr=ann_s,
            roi_bbox=best_roi,
            frame_wh=(best_src_bgr.shape[1], best_src_bgr.shape[0]) if best_src_bgr is not None else None,
            fisheye=fisheye,
        )
    robot.victim_signal.update(cam_interval, tile, best_det, wall_ok=wall_ok)


def _apply_cached_frame_to_robot(robot: RobotController, frame: _CachedCamFrame) -> None:
    robot.x = frame.x
    robot.y = frame.y
    robot.z = frame.z
    robot.yaw_rad = frame.yaw_rad
    robot.pitch_rad = frame.pitch_rad
    robot._sim_time = frame.sim_time_s


def _copy_cached_map_to_robot(robot: RobotController, traj: _CachedTrajectory) -> None:
    robot.visited_tiles = set(traj.visited_tiles)
    robot.discovered_walls = {k: set(v) for k, v in traj.discovered_walls.items()}
    robot.discovered_open = {k: set(v) for k, v in traj.discovered_open.items()}
    robot.replay_frames = list(traj.replay_frames)
    robot.x, robot.y, robot.z, robot.yaw_rad, robot.pitch_rad = traj.final_pose
    robot._sim_time = traj.final_sim_time


def _snapshot_trajectory(robot: RobotController, frames: list[_CachedCamFrame]) -> _CachedTrajectory:
    return _CachedTrajectory(
        frames=frames,
        final_sim_time=robot._sim_time,
        final_pose=(robot.x, robot.y, robot.z, robot.yaw_rad, robot.pitch_rad),
        visited_tiles=set(robot.visited_tiles),
        discovered_walls={k: set(v) for k, v in robot.discovered_walls.items()},
        discovered_open={k: set(v) for k, v in robot.discovered_open.items()},
        replay_frames=list(robot.replay_frames),
    )


def _build_eval_result(
    maze: MazeData,
    combo: EvalCombo,
    robot: RobotController,
    wall_time_s: float,
    vis_ms_samples: list[float],
) -> EvalResult:
    """Compute final EvalResult metrics from a completed robot run."""
    stats = robot.map_stats()
    tp, fp, fn, sub_ok, sub_tot, matches = _score_victims(maze.victims, robot.mapped_victims, maze=maze)
    n_exp = len(expected_victims(maze.victims))
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else (1.0 if not n_exp else 0.0)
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
        victims_expected=n_exp,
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


def build_eval_scene(ctx: Any, maze: MazeData) -> tuple[PBRRenderer, DualFisheyeRig, list[WallAABB]]:
    """Create PBRRenderer, DualFisheyeRig, and wall AABBs on an existing ModernGL context."""
    extent = max(maze.cols, maze.rows) * maze.settings.tile_size_m
    renderer = PBRRenderer(ctx, maze_extent_m=extent)
    rig = DualFisheyeRig(ctx, cube_size=EVAL_CUBE_SIZE, out_width=EVAL_OUT_W, out_height=EVAL_OUT_H)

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


def drain_gl_errors() -> None:
    """PyOpenGL raises on a stale GL error flag; releasing renderers can leave one behind."""
    from OpenGL import GL as gl

    for _ in range(16):
        if gl.glGetError() == gl.GL_NO_ERROR:
            break


def release_eval_scene(ctx: Any, renderer: PBRRenderer | None, rig: DualFisheyeRig | None) -> None:
    """Free a scene made by :func:`build_eval_scene` (engine thread).

    moderngl remembers the last bound framebuffer; if that is one of ours and we delete it, the next
    ``ctx.framebuffer(...)`` anywhere fails with INVALID_OPERATION. Rebind the default one first.
    """
    try:
        ctx.detect_framebuffer(0).use()
    except Exception:  # noqa: BLE001
        pass
    for obj in (rig, renderer):
        if obj is None:
            continue
        try:
            obj.release()
        except Exception:  # noqa: BLE001
            pass
    drain_gl_errors()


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
    max_sim_s: float = 120.0,
    cam_hz: float = 12.0,
    dt: float = 0.025,
    _trajectory_cache: dict[_PhysicsKey, _CachedTrajectory] | None = None,
) -> EvalResult:
    """Fast-forward simulate one vision/parameter combo through the maze with ToF mapping."""
    light = lighting or LightingSettings()
    lens = fisheye or FisheyeParams()
    graph = build_combo_graph(combo)
    graph.active_calib = lens
    robot = _create_eval_robot(maze, wall_aabbs, combo.target_speed)

    cam_interval = 1.0 / max(1.0, float(cam_hz))
    vis_ms_samples: list[float] = []
    phys_key = _physics_cache_key(combo, max_sim_s, cam_hz, dt)
    cached_traj = _trajectory_cache.get(phys_key) if _trajectory_cache is not None else None

    t_wall0 = time.perf_counter()
    if cached_traj is not None:
        for frame in cached_traj.frames:
            _apply_cached_frame_to_robot(robot, frame)
            best_det, best_cam, best_sub, best_src_bgr, best_ann_bgr, best_roi = _evaluate_camera_pair(
                graph, frame.left_bgr, frame.right_bgr, vis_ms_samples
            )
            _record_vision_step(
                robot,
                cam_interval,
                frame.tile,
                frame.has_left_wall,
                frame.has_right_wall,
                best_det,
                best_cam,
                best_sub,
                best_src_bgr,
                best_ann_bgr,
                best_roi,
                lens,
            )
        _copy_cached_map_to_robot(robot, cached_traj)
    else:
        next_cam_t = 0.0
        n_steps = max(1, int(math.ceil(max_sim_s / dt)))
        recorded_frames: list[_CachedCamFrame] | None = [] if _trajectory_cache is not None else None

        for _ in range(n_steps):
            robot.update(dt, 0.0, 0.0)
            if robot._sim_time >= next_cam_t:
                next_cam_t += cam_interval
                left_bgr, right_bgr = _render_camera_pair(robot, renderer, rig, light, lens)
                has_l = robot.has_left_wall()
                has_r = robot.has_right_wall()
                tile = robot.current_tile()
                if recorded_frames is not None:
                    recorded_frames.append(
                        _CachedCamFrame(
                            sim_time_s=robot._sim_time,
                            x=robot.x,
                            y=robot.y,
                            z=robot.z,
                            yaw_rad=robot.yaw_rad,
                            pitch_rad=robot.pitch_rad,
                            tile=tile,
                            has_left_wall=has_l,
                            has_right_wall=has_r,
                            left_bgr=left_bgr,
                            right_bgr=right_bgr,
                        )
                    )
                best_det, best_cam, best_sub, best_src_bgr, best_ann_bgr, best_roi = _evaluate_camera_pair(
                    graph, left_bgr, right_bgr, vis_ms_samples
                )
                _record_vision_step(
                    robot, cam_interval, tile, has_l, has_r, best_det, best_cam, best_sub, best_src_bgr, best_ann_bgr,
                    best_roi, lens,
                )

            if robot.run_finished:
                break

        if _trajectory_cache is not None and recorded_frames is not None:
            _trajectory_cache[phys_key] = _snapshot_trajectory(robot, recorded_frames)

    wall_time_s = max(1e-4, time.perf_counter() - t_wall0)
    return _build_eval_result(maze, combo, robot, wall_time_s, vis_ms_samples)


def evaluate_combinations(
    maze: MazeData,
    combos: list[EvalCombo],
    max_sim_s: float = 120.0,
    cam_hz: float = 12.0,
    renderer: PBRRenderer | None = None,
    rig: DualFisheyeRig | None = None,
    wall_aabbs: list[WallAABB] | None = None,
    lighting: LightingSettings | None = None,
    fisheye: FisheyeParams | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> list[EvalResult]:
    """Evaluate multiple vision/parameter combinations on a maze with fast mapping & trajectory caching."""
    own_ctx = None
    if renderer is None or rig is None or wall_aabbs is None:
        own_ctx, renderer, rig, wall_aabbs = _build_headless_scene(maze)

    results: list[EvalResult] = []
    traj_cache: dict[_PhysicsKey, _CachedTrajectory] = {}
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
                _trajectory_cache=traj_cache,
            )
            results.append(res)
    finally:
        traj_cache.clear()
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
    max_sim_s: float = 120.0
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
    trajectory_cache: dict[_PhysicsKey, _CachedTrajectory] = field(default_factory=dict)
    _recording_frames: list[_CachedCamFrame] | None = None
    _replay_traj: _CachedTrajectory | None = None
    _replay_idx: int = 0
    debug_log: list[DebugFrame] = field(default_factory=list)


def start_eval_session(
    maze: MazeData,
    combos: list[EvalCombo],
    renderer: PBRRenderer,
    rig: DualFisheyeRig,
    wall_aabbs: list[WallAABB],
    lighting: LightingSettings | None = None,
    fisheye: FisheyeParams | None = None,
    max_sim_s: float = 120.0,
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
    robot = _create_eval_robot(sess.maze, sess.wall_aabbs, combo.target_speed)

    phys_key = _physics_cache_key(combo, sess.max_sim_s, sess.cam_hz, sess.dt)
    cached = sess.trajectory_cache.get(phys_key)
    if cached is not None:
        sess._replay_traj = cached
        sess._replay_idx = 0
        sess._recording_frames = None
        _copy_cached_map_to_robot(robot, cached)
    else:
        sess._replay_traj = None
        sess._replay_idx = 0
        sess._recording_frames = []

    sess.active_robot = robot
    sess.active_graph = graph
    sess.debug_log = []
    sess.active_step = 0
    sess.next_cam_t = 0.0
    sess.vis_ms_samples = []
    sess.combo_wall_t0 = time.perf_counter()


def _finalize_session_combo(sess: MazeEvalSession) -> None:
    robot = sess.active_robot
    if robot is None:
        return
    combo = sess.combos[sess.combo_idx]
    if sess._replay_traj is not None:
        _copy_cached_map_to_robot(robot, sess._replay_traj)
    elif sess._recording_frames is not None:
        phys_key = _physics_cache_key(combo, sess.max_sim_s, sess.cam_hz, sess.dt)
        sess.trajectory_cache[phys_key] = _snapshot_trajectory(robot, sess._recording_frames)

    wall_time_s = max(1e-4, time.perf_counter() - sess.combo_wall_t0)
    res = _build_eval_result(sess.maze, combo, robot, wall_time_s, sess.vis_ms_samples)
    res.debug_frames = sess.debug_log
    res.graph_dict = sess.active_graph.to_dict() if sess.active_graph is not None else None
    sess.results.append(res)
    sess.results.sort(key=lambda r: (r.f1, r.coverage_pct, -r.avg_vision_ms), reverse=True)


def step_eval_session(sess: MazeEvalSession, budget_ms: float = 14.0) -> bool:
    """Advance the evaluation session within a per-frame time budget; returns True when finished."""
    if sess.done or sess.cancelled:
        sess.done = True
        return True

    t_frame0 = time.perf_counter()
    cam_interval = 1.0 / max(1.0, float(sess.cam_hz))

    while not sess.done and not sess.cancelled:
        robot = sess.active_robot
        graph = sess.active_graph
        if robot is None or graph is None:
            _init_session_combo(sess)
            robot = sess.active_robot
            graph = sess.active_graph
            assert robot is not None and graph is not None

        if sess._replay_traj is not None:
            frames = sess._replay_traj.frames
            if sess._replay_idx < len(frames):
                frame = frames[sess._replay_idx]
                sess._replay_idx += 1
                _apply_cached_frame_to_robot(robot, frame)
                best_det, best_cam, best_sub, best_src_bgr, best_ann_bgr, best_roi = _evaluate_camera_pair(
                    graph, frame.left_bgr, frame.right_bgr, sess.vis_ms_samples
                )
                _log_debug_frame(sess, robot, frame.tile, frame.has_left_wall, frame.has_right_wall, best_det, best_cam)
                _record_vision_step(
                    robot,
                    cam_interval,
                    frame.tile,
                    frame.has_left_wall,
                    frame.has_right_wall,
                    best_det,
                    best_cam,
                    best_sub,
                    best_src_bgr,
                    best_ann_bgr,
                    best_roi,
                    sess.fisheye,
                )
                sess.active_step = int(round((sess._replay_idx / max(1, len(frames))) * sess.total_steps))
            combo_finished = sess._replay_idx >= len(frames)
        else:
            robot.update(sess.dt, 0.0, 0.0)
            sess.active_step += 1

            if robot._sim_time >= sess.next_cam_t:
                sess.next_cam_t += cam_interval
                left_bgr, right_bgr = _render_camera_pair(robot, sess.renderer, sess.rig, sess.lighting, sess.fisheye)
                has_l = robot.has_left_wall()
                has_r = robot.has_right_wall()
                tile = robot.current_tile()
                if sess._recording_frames is not None:
                    sess._recording_frames.append(
                        _CachedCamFrame(
                            sim_time_s=robot._sim_time,
                            x=robot.x,
                            y=robot.y,
                            z=robot.z,
                            yaw_rad=robot.yaw_rad,
                            pitch_rad=robot.pitch_rad,
                            tile=tile,
                            has_left_wall=has_l,
                            has_right_wall=has_r,
                            left_bgr=left_bgr,
                            right_bgr=right_bgr,
                        )
                    )
                best_det, best_cam, best_sub, best_src_bgr, best_ann_bgr, best_roi = _evaluate_camera_pair(
                    graph, left_bgr, right_bgr, sess.vis_ms_samples
                )
                _log_debug_frame(sess, robot, tile, has_l, has_r, best_det, best_cam)
                _record_vision_step(
                    robot, cam_interval, tile, has_l, has_r, best_det, best_cam, best_sub, best_src_bgr, best_ann_bgr,
                    best_roi, sess.fisheye,
                )

            combo_finished = sess.active_step >= sess.total_steps or robot.run_finished

        if combo_finished:
            _finalize_session_combo(sess)
            sess.combo_idx += 1
            if sess.combo_idx >= len(sess.combos):
                sess.done = True
                sess.trajectory_cache.clear()
                return True
            _init_session_combo(sess)

        if (time.perf_counter() - t_frame0) * 1000.0 >= budget_ms:
            break

    return sess.done
