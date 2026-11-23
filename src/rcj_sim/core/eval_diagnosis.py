"""Lost-stage diagnosis of ground-truth victims from re-evaluated eval frames (issue #150). Pure logic, no GL.

A victim passes through the detector stages in order::

    visible -> contour -> shape_gate -> classifier -> ring_decode -> signal_gate -> reported

Per frame and camera where a GT victim is visible, the graph's real data is compared with the GT box in **raw-frame
space** (``src_bbox`` of ROIs and contours, never the undistorted ``bbox``). A stage the graph does not have is
``n/a`` and is neither passed nor blamed; if nothing determinable explains a miss the victim's stage is ``n/a``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .eval_debug import Candidate, FrameEval, GraphCaps, Roi
from .maze_evaluator import _expected_sub_label

STAGES = ("contour", "shape_gate", "classifier", "ring_decode")  # per-frame stages, in order
LOST = ("not_visible", "no_contour", "shape_gate", "classifier", "ring_decode", "signal_gate", "reported", "n/a")
_FAIL_TO_LOST = {"contour": "no_contour", "shape_gate": "shape_gate", "classifier": "classifier", "ring_decode": "ring_decode"}

Box = tuple[int, int, int, int]


def iou(a: Box, b: Box) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1])) + max(1, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / ua


def _inside(c: tuple[float, float], b: Box) -> bool:
    return b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3]


def _centre(b: Box) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def boxes_match(a: Box, b: Box) -> bool:
    """Same object in raw-frame space: IoU >= 0.15, or each box's centre lies inside the other."""
    return iou(a, b) >= 0.15 or (_inside(_centre(a), b) and _inside(_centre(b), a))


def label_matches(victim: Any, label: str) -> bool:
    """The eval's rule (``_score_victims``): smileys by subtype or "smiley", cognitive victims by "cognitive"."""
    lbl = label.lower()
    if victim.type == "smiley":
        return lbl in (str(victim.subtype).lower(), "smiley")
    if victim.type == "cognitive":
        return lbl == "cognitive"
    return lbl == str(victim.type).lower()


@dataclass
class FrameStages:
    """Outcome of one (frame, camera) for one visible GT victim."""

    status: dict[str, str]  # stage -> "pass" | "fail" | "n/a" | "skipped"
    depth: int  # stages passed in a row (n/a counts as passed through); len(STAGES) + 1 when detected
    failed: str | None  # first failing stage, None when detected or undeterminable
    detected: bool
    detail: str
    score: float  # tie-break: best IoU of the matched ROI / candidate
    cand_idx: int | None = None
    roi_idx: int | None = None


def _best(boxes: list[Box], gt: Box) -> tuple[int | None, float]:
    best_i, best = None, 0.0
    for i, b in enumerate(boxes):
        if boxes_match(b, gt):
            v = iou(b, gt) + 1e-3
            if v > best:
                best_i, best = i, v
    return best_i, best


def analyze_frame(ev: FrameEval, caps: GraphCaps, gt: Box, victim: Any) -> FrameStages:
    status = {s: "skipped" for s in STAGES}
    detail = ""
    cand_i, c_score = _best([c.src_bbox for c in ev.candidates], gt)
    roi_i, r_score = _best([r.src_bbox for r in ev.rois], gt)
    roi_hits = [i for i, r in enumerate(ev.rois) if boxes_match(r.src_bbox, gt)]  # every ROI on the victim (outer and inner contour)
    failed: str | None = None

    def stage(name: str, applicable: bool, ok: bool, why: str) -> bool:
        """Record one stage; returns False when the walk must stop (a determinable stage failed)."""
        nonlocal failed, detail
        if not applicable:
            status[name] = "n/a"
            return True
        status[name] = "pass" if ok else "fail"
        if not ok:
            failed, detail = name, why
        return ok

    cand: Candidate | None = ev.candidates[cand_i] if cand_i is not None else None
    ok = stage("contour", caps.contours, cand_i is not None, f"no contour near the GT box ({len(ev.candidates)} candidates elsewhere)")
    if ok:
        why = ""
        if not caps.shape and cand is None:
            pass
        elif cand is not None and cand.reason:
            why = f"filter rejected the nearby contour: {cand.reason}"
        else:
            why = "no ROI on the GT box" + ("" if cand is None else " (contour existed but was not kept)")
        ok = stage("shape_gate", caps.shape, roi_i is not None, why)
    if ok:
        det_lbl = ev.detection[0] if ev.detection else ""
        used = caps.crop_index is None or min(caps.crop_index, max(0, len(ev.rois) - 1)) in roi_hits
        good = bool(det_lbl) and label_matches(victim, det_lbl) and used
        if not used and roi_i is not None:
            why = f"classifier looks at ROI {caps.crop_index}, the victim is ROI {roi_i}"
        elif det_lbl:
            why = f"classifier said {det_lbl!r} ({ev.detection[1]:.2f}), expected {victim.type}"  # type: ignore[index]
        else:
            why = "classifier rejected the ROI (no accepted class)"
        ok = stage("classifier", caps.classifier, good, why)
    if ok:
        exp = _expected_sub_label(victim)
        used = caps.ring_index is None or min(caps.ring_index, max(0, len(ev.rois) - 1)) in roi_hits
        good = victim.type != "cognitive" or (used and exp in ev.ring_info)
        why = (
            f"ring sampler looks at ROI {caps.ring_index}, the victim is ROI {roi_i}" if not used
            else f"rings decoded {ev.ring_info or 'nothing'}, expected {exp}"
        )
        ok = stage("ring_decode", caps.rings and victim.type == "cognitive", good, why)

    depth = 0
    for s in STAGES:
        if status[s] == "fail":
            break
        depth += 1
    detected = False
    if failed is None:
        det_lbl = ev.detection[0] if ev.detection else ""
        applicable = [s for s in STAGES if status[s] != "n/a"]
        detected = bool(applicable) and roi_i is not None and bool(det_lbl) and label_matches(victim, det_lbl)
        if detected:
            depth = len(STAGES) + 1
        else:
            detail = "no stage of this graph explains the miss" if not applicable else "stages passed but no matching detection"
    return FrameStages(
        status=status, depth=depth, failed=failed, detected=detected, detail=detail, score=max(c_score, r_score),
        cand_idx=cand_i, roi_idx=roi_i,
    )


@dataclass
class VictimDiag:
    index: int
    label: str
    reported: str  # result status: MATCH | WRONG_TYPE | MISSED
    visible_frames: int = 0
    best_frame: int | None = None
    best_cam: str | None = None
    stage: str = "n/a"  # one of LOST
    furthest: str = "visible"
    detail: str = ""
    stages: dict[str, str] = field(default_factory=dict)
    detected_frames: int = 0
    _best: tuple[int, float] = (-1, -1.0)
    _fs: FrameStages | None = None

    def add(self, frame: int, cam: str, fs: FrameStages) -> None:
        self.visible_frames += 1
        self.detected_frames += int(fs.detected)
        key = (fs.depth, fs.score)
        if key > self._best:
            self._best = key
            self.best_frame, self.best_cam = frame, cam
            self.stages = dict(fs.status)
            self.detail = fs.detail
            self._fs = fs

    def finish(self, sub_ok: bool = True) -> None:
        """Decide ``stage``/``furthest`` from the best frame and the eval's own result for this victim."""
        if self.visible_frames == 0:
            self.stage, self.furthest, self.detail = "not_visible", "visible", "never inside the GT visibility range on either camera"
            return
        fs = self._fs
        assert fs is not None
        passed = [s for s in STAGES if fs.status[s] == "pass"]
        self.furthest = "signal_gate" if fs.detected else (passed[-1] if passed else "visible")
        if self.reported == "MATCH":
            if not sub_ok:
                self.stage, self.detail = "ring_decode", f"reported, but the rings were decoded wrong ({self.detail or 'sub label differs'})"
            else:
                self.stage, self.detail = "reported", ""
            return
        if self.reported == "WRONG_TYPE":
            self.stage, self.detail = "classifier", "reported with the wrong type"
            return
        if fs.failed is not None:
            self.stage = _FAIL_TO_LOST[fs.failed]
        elif fs.detected:
            self.stage = "signal_gate"
            self.detail = f"detected in {self.detected_frames} frame(s) but the signal/mapping logic never reported it"
        else:
            self.stage = "n/a"

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index, "label": self.label, "reported": self.reported, "visible_frames": self.visible_frames,
            "detected_frames": self.detected_frames, "best_frame": self.best_frame, "best_cam": self.best_cam,
            "stage": self.stage, "furthest": self.furthest, "detail": self.detail, "stages": self.stages,
        }
