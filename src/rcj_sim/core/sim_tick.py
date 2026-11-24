"""Headless simulation tick: physics / replay stepping and the render-gating scene signature.

Used by the web engine (``server/engine.py``).
No UI imports allowed here.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .app_context import AppContext


def scene_signature(app: AppContext, wall_preset_idx: int, alu_preset_idx: int, floor_preset_idx: int) -> tuple:
    lighting = app.lighting
    fisheye = app.fisheye
    robot = app.robot
    lights_sig = tuple(
        (
            ol.enabled,
            round(ol.offset_x, 3),
            round(ol.offset_z, 3),
            round(ol.height, 3),
            round(ol.intensity, 2),
            round(ol.size, 3),
            round(ol.kelvin, 0),
        )
        for ol in lighting.overhead_lights
    )
    return (
        round(robot.x, 4),
        round(robot.y, 4),
        round(robot.z, 4),
        round(robot.yaw_rad, 4),
        round(robot.pitch_rad, 4),
        len(app.renderer.static_items),
        len(app.renderer.instanced_static_items),
        wall_preset_idx,
        alu_preset_idx,
        floor_preset_idx,
        round(lighting.shadow_softness, 2),
        round(lighting.led_left_brightness, 2),
        round(lighting.led_right_brightness, 2),
        round(lighting.exposure, 2),
        round(lighting.bounce_intensity, 2),
        round(lighting.surface_noise, 2),
        lighting.noise_seed,
        round(lighting.led_falloff, 2),
        round(lighting.led_cone_deg, 1),
        lighting.raytraced_fx,
        lighting.arena_quality,
        lighting.fisheye_quality,
        lighting.rt_reflections,
        lighting.rt_soft_shadows_gi,
        lighting.hdr_bloom,
        round(lighting.bloom_intensity, 2),
        lighting.material_detail,
        lights_sig,
        round(fisheye.fov_deg, 1),
        round(fisheye.k1, 4),
        round(fisheye.k2, 4),
        round(fisheye.k3, 4),
        round(fisheye.k4, 4),
        round(fisheye.cx_norm, 3),
        round(fisheye.cy_norm, 3),
        round(fisheye.aspect_ratio, 3),
        fisheye.circular_mask,
    )


@dataclass
class SimTickResult:
    """Outcome of one :func:`step_sim` call."""

    replay_playing: bool
    replay_idx: int
    robot_model: np.ndarray
    # Camera/LED poses; all None when the sim was idle (no physics step, no replay).
    l_pos: Any = None
    l_rot: Any = None
    r_pos: Any = None
    r_rot: Any = None
    led_pos: Any = None
    led_dir: Any = None


def step_sim(
    app: AppContext,
    dt: float,
    fwd_in: float,
    turn_in: float,
    *,
    need_sim: bool,
    replay_playing: bool,
    replay_idx: int,
    sim_speed: float,
    ext_pose_fn: Callable[[], dict | None] | None = None,
) -> SimTickResult:
    """Advance the replay or the physics by ``dt`` seconds (extracted from ``main.run_app``).

    ``need_sim`` is true when something consumes the live sim (3D view, auto-explore, ...);
    manual drive input always steps. ``ext_pose_fn`` returns an externally supplied pose
    (live HTTP API) that overrides x/z/yaw when the robot is not auto-exploring.
    """
    robot = app.robot
    res = app.resources
    if replay_playing and robot.replay_frames:
        robot.auto_explore = False
        res.replay_acc += dt * max(1.0, float(sim_speed))
        while res.replay_acc >= 0.15:
            res.replay_acc -= 0.15
            replay_idx += 1
            if replay_idx >= len(robot.replay_frames):
                replay_idx = len(robot.replay_frames) - 1
                replay_playing = False
                break
        robot.apply_replay_frame(replay_idx)
        cams = robot.side_cameras_and_leds()
    elif need_sim or fwd_in != 0.0 or turn_in != 0.0:
        spd_mult = max(1.0, float(sim_speed)) if robot.auto_explore else 1.0
        total_sim_dt = dt * spd_mult
        n_sub = max(1, min(25, int(math.ceil(total_sim_dt / 0.025))))
        sub_dt = total_sim_dt / n_sub
        for _ in range(n_sub):
            robot.update(sub_dt, fwd_in, turn_in)
        if ext_pose_fn is not None and not robot.auto_explore:
            ext_pose = ext_pose_fn()
            if ext_pose is not None:
                robot.x = float(ext_pose.get("x", robot.x))
                robot.z = float(ext_pose.get("z", robot.z))
                if "yaw_deg" in ext_pose:
                    robot.yaw_rad = math.radians(float(ext_pose["yaw_deg"]))
        cams = robot.side_cameras_and_leds()
    else:
        return SimTickResult(replay_playing, replay_idx, robot.model_matrix())
    l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = cams
    return SimTickResult(replay_playing, replay_idx, robot.model_matrix(), l_pos, l_rot, r_pos, r_rot, led_pos, led_dir)


# -- victim detection + stand & blink (extracted from ``main.run_app``) ---------------------------------------

DETECTION_PERIOD_S = 0.025
DETECTOR_OPS = ("onnx_classifier", "smiley_32x32")
MAX_DETECTION_BOXES = 6


@dataclass
class CamDetection:
    """Detection output for one camera: ROI boxes plus the graph's label/confidence.

    ``boxes`` are in the pipeline image's pixels (undistorted when the graph undistorts), ``src_boxes`` in raw camera
    frame pixels. Draw each on the matching picture; compare ``src_boxes`` with raw-frame ground truth.
    """

    cam: str
    boxes: list[dict[str, Any]] = field(default_factory=list)  # {"x0","y0","x1","y1","label","conf"}
    label: str = ""
    conf: float = 0.0
    out_bgr: np.ndarray | None = None  # the graph's output image (legacy desktop UI previews)
    src_boxes: list[dict[str, Any]] = field(default_factory=list)

    @property
    def detected(self) -> bool:
        return bool(self.label)


@dataclass
class DetectionResult:
    left: CamDetection
    right: CamDetection
    best_det: tuple[str, float] | None
    best_cam: str
    cog_sub: str
    ms: float = 0.0
    frame_wh: tuple[int, int] = (0, 0)  # raw camera frame size (width, height) the ROI boxes refer to
    calib: Any = None  # the FisheyeParams the frames were taken with
    cam_poses: dict[str, tuple[np.ndarray, np.ndarray]] | None = None  # camera (pos, rot) of the evaluated frames


def graph_has_detector(graph: Any) -> bool:
    return any(n.op in DETECTOR_OPS for n in graph.nodes.values())


def detection_due(res: Any, now: float, graph_version: int, period_s: float = DETECTION_PERIOD_S) -> bool:
    """At most one detection every ``period_s`` (65 ms), unless the graph changed."""
    return (now - res.last_det_t) >= period_s or res.last_det_ver != graph_version


def _cam_detection(graph: Any, cam: str, out_bgr: np.ndarray | None) -> CamDetection:
    det = graph.last_detection
    label, conf = (det[0], float(det[1])) if det is not None else ("", 0.0)
    boxes: list[dict[str, Any]] = []
    src_boxes: list[dict[str, Any]] = []
    for r in list(graph.last_rois)[:MAX_DETECTION_BOXES]:
        bb = r.get("bbox")
        if bb is None:
            continue
        sb = r.get("src_bbox", bb)
        boxes.append({"x0": int(bb[0]), "y0": int(bb[1]), "x1": int(bb[2]), "y1": int(bb[3]), "label": "", "conf": 0.0})
        src_boxes.append({"x0": int(sb[0]), "y0": int(sb[1]), "x1": int(sb[2]), "y1": int(sb[3]), "label": "", "conf": 0.0})
    if boxes and label:  # the classifier labels the largest ROI
        boxes[0]["label"], boxes[0]["conf"] = label, conf
        src_boxes[0]["label"], src_boxes[0]["conf"] = label, conf
    return CamDetection(cam, boxes, label, conf, out_bgr, src_boxes)


def evaluate_detection(
    graph: Any, calib: Any, l_bgr: np.ndarray, r_bgr: np.ndarray, *, collect_roi_crops: bool = False
) -> DetectionResult:
    """Run the vision graph on both side cameras. Touches no GL state, so it may run on a worker thread
    as long as nothing else evaluates ``graph`` concurrently. ``collect_roi_crops`` is needed for ROI boxes."""
    t0 = time.perf_counter()
    graph.active_calib = calib
    out_l = graph.evaluate(l_bgr, collect_previews=False, collect_roi_crops=collect_roi_crops)
    left = _cam_detection(graph, "left", out_l)
    best_det = graph.last_detection
    best_cam = "left" if best_det is not None else "right"
    out_r = graph.evaluate(r_bgr, collect_previews=False, collect_roi_crops=collect_roi_crops)
    right = _cam_detection(graph, "right", out_r)
    if graph.last_detection is not None and (best_det is None or graph.last_detection[1] > best_det[1]):
        best_det = graph.last_detection
        best_cam = "right"
    cog_sub = ""
    for vn in graph.nodes.values():
        if vn.op == "cognitive_rings" and vn.last_info and vn.last_info != "gated":
            cog_sub = str(vn.last_info)
            break
    return DetectionResult(
        left, right, best_det, best_cam, cog_sub, (time.perf_counter() - t0) * 1000.0,
        frame_wh=(int(l_bgr.shape[1]), int(l_bgr.shape[0])), calib=calib,
    )


def detection_wall_ok(robot: Any, cam: str) -> bool:
    """A victim on the left camera needs a left wall, one on the right camera a right wall (audit item 10)."""
    return bool(robot.has_left_wall()) if cam == "left" else bool(robot.has_right_wall())


def signal_step(app: AppContext, result: DetectionResult | None, sim_dt: float, last_cam: str = "right") -> str:
    """Stand & blink step: map the detected victim and advance the signaling state machine.

    ``result`` is None on ticks without a fresh detection (the timer still advances). Returns the camera used for
    the wall check so callers can carry it over (a signaling-only tick has no detection of its own).
    """
    robot = app.robot
    vs = robot.victim_signal
    if not vs.cfg.enabled:
        return last_cam
    best_det = result.best_det if result is not None else None
    best_cam = result.best_cam if result is not None else last_cam
    s_tile = app.maze.settings.tile_size_m
    cur_tile = (
        max(0, min(app.maze.cols - 1, int(robot.x // s_tile))),
        max(0, min(app.maze.rows - 1, int(robot.z // s_tile))),
        int(round(robot.y / max(app.maze.settings.wall_height_m, 0.05))),
    )
    wall_ok = detection_wall_ok(robot, best_cam)
    if best_det is not None and wall_ok:
        roi = None
        if result is not None:
            cd = result.left if best_cam == "left" else result.right
            if cd.src_boxes:  # the classifier labels the largest ROI, listed first
                b0 = cd.src_boxes[0]
                roi = (float(b0["x0"]), float(b0["y0"]), float(b0["x1"]), float(b0["y1"]))
        robot.record_mapped_victim(
            best_cam, best_det[0], sub_label=result.cog_sub if result is not None else "", conf=best_det[1],
            roi_bbox=roi,
            frame_wh=result.frame_wh if result is not None else None,
            fisheye=result.calib if result is not None else None,
            cam_pose=result.cam_poses.get(best_cam) if result is not None and result.cam_poses else None,
        )
    vs.update(sim_dt, cur_tile, best_det, wall_ok=wall_ok)
    return best_cam
