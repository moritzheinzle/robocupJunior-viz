"""ROI boxes must land on the target in the raw frame and in the undistorted output (issue #151)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from rcj_sim.core.sim_tick import evaluate_detection
from rcj_sim.evolution.evaluator import _extract_roi_bboxes
from rcj_sim.render.fisheye_rig import FisheyeParams
from rcj_sim.vision.graph import VisionGraph

R = 35


def _graph(balance: float, fov_scale: float, undistort: bool = True) -> VisionGraph:
    g = VisionGraph()
    src = g.add_node("source", (0, 0))
    prev = src
    if undistort:
        und = g.add_node("undistort", (1, 0))
        und.params.update(balance=balance, fov_scale=fov_scale)
        g.add_link(src.outputs[0].id, und.inputs[0].id)
        prev = und
    thr = g.add_node("threshold", (2, 0))
    thr.params.update(mode=0, thresh=150)
    cnt = g.add_node("find_contours", (3, 0))
    cnt.params.update(min_area=4, max_area=300000, min_circularity=0.0)
    roi = g.add_node("roi_crop", (4, 0))
    g.add_link(prev.outputs[0].id, thr.inputs[0].id)
    g.add_link(thr.outputs[0].id, cnt.inputs[0].id)
    g.add_link(cnt.outputs[0].id, roi.inputs[0].id)
    g.add_link(prev.outputs[0].id, roi.inputs[1].id)
    return g


def _iou(a: dict, b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a["x1"], b[2]) - max(a["x0"], b[0]))
    iy = max(0, min(a["y1"], b[3]) - max(a["y0"], b[1]))
    inter = ix * iy
    return inter / ((a["x1"] - a["x0"]) * (a["y1"] - a["y0"]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


@pytest.mark.parametrize(("balance", "fov_scale"), [(0.5, 1.0), (0.0, 1.0), (0.0, 0.6), (0.0, 0.3)])
@pytest.mark.parametrize("center", [(320, 240), (240, 170), (420, 300)])
def test_source_box_lands_on_raw_target(balance: float, fov_scale: float, center: tuple[int, int]) -> None:
    img = np.full((480, 640, 3), 60, np.uint8)
    cv2.circle(img, center, R, (250, 250, 250), -1)
    det = evaluate_detection(_graph(balance, fov_scale), FisheyeParams(), img, img, collect_roi_crops=True)
    truth = (center[0] - R, center[1] - R, center[0] + R, center[1] + R)
    # At balance 0.5 the target is ~19 px in the undistorted image, so 1 px of contour rounding is ~4 raw px.
    assert _iou(det.left.src_boxes[0], truth) > 0.6


def test_pipeline_boxes_stay_in_output_space() -> None:
    img = np.full((480, 640, 3), 60, np.uint8)
    cv2.circle(img, (240, 170), R, (250, 250, 250), -1)
    g = _graph(0.5, 1.0)
    g.active_calib = FisheyeParams()
    g.evaluate(img, collect_previews=True, collect_roi_crops=True)
    und = next(n.id for n in g.nodes.values() if n.op == "undistort")
    mask = (cv2.cvtColor(g.node_previews[und], cv2.COLOR_BGR2GRAY) > 150).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    assert g.last_rois[0]["bbox"] == (x, y, x + w, y + h)
    assert g.last_rois[0]["src_bbox"] != g.last_rois[0]["bbox"]


def test_without_undistort_both_spaces_match() -> None:
    img = np.full((480, 640, 3), 60, np.uint8)
    cv2.circle(img, (240, 170), R, (250, 250, 250), -1)
    det = evaluate_detection(_graph(0, 1, undistort=False), FisheyeParams(), img, img, collect_roi_crops=True)
    assert det.left.boxes == det.left.src_boxes


def test_evolution_reads_boxes_as_corners() -> None:
    class G:
        last_rois = [{"bbox": (100, 120, 150, 180)}]

    assert _extract_roi_bboxes(G()) == [(100, 120, 150, 180)]


def test_arena_meta_uses_the_box_space_of_the_shown_picture() -> None:
    from rcj_sim.core.sim_tick import CamDetection, DetectionResult
    from rcj_sim.server.detection import DetectionService

    pipe = {"x0": 300, "y0": 220, "x1": 320, "y1": 240, "label": "", "conf": 0.0}
    raw = {"x0": 205, "y0": 135, "x1": 275, "y1": 205, "label": "", "conf": 0.0}
    left = CamDetection("left", [pipe], out_bgr=np.zeros((480, 640, 3), np.uint8), src_boxes=[raw])
    svc = DetectionService(VisionGraph())
    try:
        svc.result = DetectionResult(left, CamDetection("right"), None, "left", "")
        assert svc.cam_meta("arena.cam.left").boxes[0].x0 == raw["x0"]
        assert svc.cam_meta("arena.cam.left", pipeline_view=True).boxes[0].x0 == pipe["x0"]
    finally:
        svc.close()
