"""Lost-stage diagnosis logic (issue #150): pure, no GL."""

from __future__ import annotations

import cv2
import numpy as np

from rcj_sim.core.eval_debug import Candidate, FrameEval, GraphCaps, GraphRunner, Roi
from rcj_sim.core.eval_diagnosis import VictimDiag, analyze_frame, boxes_match, iou
from rcj_sim.core.maze_schema import SmileyStyle, VictimSpec
from rcj_sim.render.fisheye_rig import FisheyeParams
from rcj_sim.vision.graph import VisionGraph

GT = (100, 100, 160, 160)
FULL = GraphCaps(contours=True, shape=True, classifier=True, rings=True, crop_index=0, ring_index=0)


def victim(kind: str = "cognitive", sub: str = "happy") -> VictimSpec:
    return VictimSpec(
        id="v", col=0, row=0, wall_side="north", type=kind, subtype=sub, style=SmileyStyle(),
        rings=["#212121", "#d32f2f", "#fbc02d", "#388e3c", "#1976d2"][:3] if kind == "cognitive" else [],
    )


def roi(box=GT, index: int = 0) -> Roi:
    return Roi(index=index, bbox=box, src_bbox=box, area=3000.0, circ=0.9, aspect=1.0, sol=0.9)


def ev(*, cands=(GT,), rois=(GT,), det=None, ring="", reason=None) -> FrameEval:
    return FrameEval(
        nodes=[], rois=[roi(b, i) for i, b in enumerate(rois)],
        candidates=[Candidate(src_bbox=b, area=3000.0, reason=reason if b not in rois else None) for b in cands],
        detection=det, sub="", ring_info=ring, previews={}, output=np.zeros((4, 4, 3), np.uint8),
    )


def test_box_matching_is_symmetric_and_requires_overlap() -> None:
    assert boxes_match(GT, (105, 105, 165, 165))
    assert boxes_match(GT, (110, 110, 150, 150))  # contained box: centres inside each other
    assert not boxes_match(GT, (300, 300, 360, 360))
    assert iou(GT, GT) == 1.0 and iou(GT, (0, 0, 10, 10)) == 0.0


def test_no_contour_near_gt() -> None:
    fs = analyze_frame(ev(cands=((300, 300, 360, 360),), rois=()), FULL, GT, victim("smiley"))
    assert fs.failed == "contour" and fs.status["shape_gate"] == "skipped" and fs.depth == 0


def test_shape_gate_reports_filter_reason() -> None:
    fs = analyze_frame(ev(cands=(GT,), rois=(), reason="aspect 0.30 outside 0.55..1.80"), FULL, GT, victim("smiley"))
    assert fs.failed == "shape_gate" and "aspect 0.30" in fs.detail


def test_classifier_rejects_or_is_wrong() -> None:
    v = victim("smiley", "happy")
    none = analyze_frame(ev(), FULL, GT, v)
    assert none.failed == "classifier" and "rejected" in none.detail
    wrong = analyze_frame(ev(det=("sad", 0.9)), FULL, GT, v)
    assert wrong.failed == "classifier" and "'sad'" in wrong.detail
    ok = analyze_frame(ev(det=("happy", 0.9)), FULL, GT, v)
    assert ok.detected and ok.failed is None and ok.status["ring_decode"] == "n/a"  # smiley: rings not applicable


def test_classifier_must_look_at_the_victims_roi() -> None:
    other = (300, 300, 380, 380)
    e = ev(cands=(other, GT), rois=(other, GT), det=("happy", 0.9))  # biggest ROI is something else
    fs = analyze_frame(e, FULL, GT, victim("smiley", "happy"))
    assert fs.failed == "classifier" and fs.roi_idx == 1 and "ROI 0" in fs.detail


def test_outer_and_inner_contour_of_one_victim_count_as_the_classified_roi() -> None:
    inner = (102, 102, 158, 158)  # a tighter contour of the same smiley, listed after the outer one
    e = ev(cands=(GT, inner), rois=((96, 96, 164, 164), inner), det=("happy", 0.9))
    fs = analyze_frame(e, FULL, GT, victim("smiley", "happy"))
    assert fs.roi_idx == 1 and fs.detected  # best IoU is the inner box, but ROI 0 (also on the victim) is what the CNN saw


def test_ring_decode_wrong_and_right() -> None:
    v = victim("cognitive")  # rings K,R,Y = -2-1+0 = -3 -> expected "SUM=-3"
    wrong = analyze_frame(ev(det=("cognitive", 0.9), ring="HARMED (2) [BB]"), FULL, GT, v)
    assert wrong.failed == "ring_decode" and "expected" in wrong.detail
    right = analyze_frame(ev(det=("cognitive", 0.9), ring="SUM=-3 [KRY]"), FULL, GT, v)
    assert right.detected and right.depth == 5


def test_missing_stages_are_na_not_blamed() -> None:
    caps = GraphCaps(contours=True, shape=True, classifier=False, rings=False, crop_index=None, ring_index=None)
    fs = analyze_frame(ev(det=None), caps, GT, victim("smiley"))
    assert fs.status["classifier"] == "n/a" and fs.status["ring_decode"] == "n/a"
    assert fs.failed is None and not fs.detected and fs.detail  # undeterminable, not guessed
    none_caps = GraphCaps(False, False, False, False, None, None)
    fs2 = analyze_frame(ev(cands=(), rois=()), none_caps, GT, victim("smiley"))
    assert set(fs2.status.values()) == {"n/a"} and fs2.failed is None


def diag(reported: str, *frames) -> VictimDiag:
    d = VictimDiag(index=0, label="x", reported=reported)
    for i, (cam, fs) in enumerate(frames):
        d.add(i, cam, fs)
    d.finish()
    return d


def test_victim_stage_aggregation() -> None:
    v = victim("smiley", "happy")
    f_contour = analyze_frame(ev(cands=(), rois=()), FULL, GT, v)
    f_class = analyze_frame(ev(), FULL, GT, v)
    f_det = analyze_frame(ev(det=("happy", 0.9)), FULL, GT, v)
    assert diag("MISSED").stage == "not_visible"
    assert diag("MISSED", ("left", f_contour)).stage == "no_contour"
    assert diag("MISSED", ("left", f_contour), ("right", f_class)).stage == "classifier"  # furthest frame wins
    sg = diag("MISSED", ("left", f_class), ("right", f_det))
    assert sg.stage == "signal_gate" and sg.best_frame == 1 and sg.furthest == "signal_gate"
    assert diag("MATCH", ("left", f_det)).stage == "reported"
    assert diag("WRONG_TYPE", ("left", f_det)).stage == "classifier"


def test_ellipse_reason_agrees_with_the_filter_node() -> None:
    """``ellipse_gate_reason`` is None exactly for the contours the real ellipse_filter keeps."""
    g = VisionGraph()
    src, fc, ef = g.add_node("source"), g.add_node("find_contours"), g.add_node("ellipse_filter")
    g.add_link(src.outputs[0].id, fc.inputs[0].id)
    g.add_link(fc.outputs[0].id, ef.inputs[0].id)
    fc.params.update(mode=0, min_area=40, max_area=70000)
    ef.params.update(min_area=600, max_area=65000, min_aspect=0.6, max_aspect=1.8, min_circularity=0.5, min_solidity=0.5)
    img = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(img, (60, 60), 30, (255, 255, 255), -1)  # kept
    cv2.rectangle(img, (120, 20), (300, 40), (255, 255, 255), -1)  # aspect
    cv2.rectangle(img, (20, 150), (30, 160), (255, 255, 255), -1)  # area
    cv2.ellipse(img, (200, 150), (50, 20), 0, 0, 360, (255, 255, 255), -1)  # aspect (0.4)
    r = GraphRunner(g.to_dict(), FisheyeParams())
    out = r.run(img)
    assert len(out.candidates) == 4
    kept = [c for c in out.candidates if c.reason is None]
    assert len(kept) == len(out.rois) == 1
    reasons = [c.reason or "" for c in out.candidates if c.reason]
    assert len(reasons) == 3 and any("aspect" in r for r in reasons)
    assert sum("fewer than 5" in r for r in reasons) == 2  # axis-aligned rectangles simplify to 4 points
