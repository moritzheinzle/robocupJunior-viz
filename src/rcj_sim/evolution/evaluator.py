"""Shaped continuous ROI & End-to-End fitness evaluators + preview renderer (zero UI imports)."""

from __future__ import annotations

import threading
import time
from typing import Any

import cv2
import numpy as np

from ..vision.registry import ensure_bgr
from .contracts import BenchmarkSample, Candidate, EvalMetrics, EvolutionConfig

_THREAD_LOCAL = threading.local()


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / max(area_a + area_b - inter, 1e-6)


def _extract_roi_bboxes(graph: Any) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for r in getattr(graph, "last_rois", ()):
        b = r.get("src_bbox", r.get("bbox"))  # (x0, y0, x1, y1) in raw-frame pixels, like the ground truth
        if b is not None and len(b) == 4:
            x0, y0, x1, y1 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
            if x1 > x0 and y1 > y0:
                out.append((x0, y0, x1, y1))
    return out


def _normalize_label(lbl: str) -> str:
    low = str(lbl).strip().lower()
    if low in ("happy", "unharmed", "u"):
        return "happy"
    if low in ("sad", "harmed", "h"):
        return "sad"
    if low in ("neutral", "stable", "s"):
        return "neutral"
    if "cog" in low or low in ("ring", "rings"):
        return "cognitive"
    return low


def _eval_split_roi(
    graph: Any,
    samples: list[BenchmarkSample],
    iou_thresh: float,
) -> tuple[float, float, float, float, float, float]:
    """Return (f1, precision, recall, mean_iou, avg_fp_per_frame, total_ms)."""
    if not samples:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    tp = fp = fn = 0
    extra_fps = 0
    ious: list[float] = []
    t0 = time.perf_counter()

    for s in samples:
        graph.evaluate(s.bgr, collect_previews=False, collect_roi_crops=True)
        preds = _extract_roi_bboxes(graph)

        if s.gt_bbox is not None:
            best_iou = max((bbox_iou(p, s.gt_bbox) for p in preds), default=0.0)
            ious.append(best_iou)
            if best_iou >= iou_thresh:
                tp += 1
                # Count excess junk proposals beyond the matched GT ROI
                extra_fps += max(0, len(preds) - 1)
            else:
                fn += 1
                extra_fps += len(preds)
        else:
            if preds:
                fp += 1
                extra_fps += len(preds)

    total_ms = (time.perf_counter() - t0) * 1000.0
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 1e-9 else 0.0
    mean_iou = float(sum(ious) / len(ious)) if ious else 0.0
    avg_fp = extra_fps / float(len(samples))
    return f1, precision, recall, mean_iou, avg_fp, total_ms


def _eval_split_end_to_end(
    graph: Any,
    samples: list[BenchmarkSample],
    iou_thresh: float,
) -> tuple[float, float, float, float, float, float]:
    if not samples:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    tp = fp = fn = 0
    extra_fps = 0
    ious: list[float] = []
    t0 = time.perf_counter()

    for s in samples:
        graph.evaluate(s.bgr, collect_previews=False, collect_roi_crops=True)
        preds = _extract_roi_bboxes(graph)
        det = getattr(graph, "last_detection", None)
        det_lbl = _normalize_label(det[0]) if det is not None else ""

        if s.gt_bbox is not None:
            best_iou = max((bbox_iou(p, s.gt_bbox) for p in preds), default=0.0)
            ious.append(best_iou)
            if det is not None and det_lbl == _normalize_label(s.gt_label):
                tp += 1
            else:
                fn += 1
                if det is not None:
                    fp += 1
                    extra_fps += 1
        else:
            if det is not None and det_lbl not in ("", "unknown", "negative", "none", "fake"):
                fp += 1
                extra_fps += 1

    total_ms = (time.perf_counter() - t0) * 1000.0
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 1e-9 else 0.0
    mean_iou = float(sum(ious) / len(ious)) if ious else 0.0
    avg_fp = extra_fps / float(len(samples))
    return f1, precision, recall, mean_iou, avg_fp, total_ms


class ShapedVisionEvaluator:
    """Default multi-objective FitnessEvaluator with continuous IoU shaping & FP suppression.

    Shaped ROI fitness eliminates the binary ``IoU >= thresh`` zero-gradient cliff:
      ``quality = 0.65 * train_f1 + 0.35 * mean_iou``
      ``fitness = quality - fp_penalty_weight * avg_fp_per_frame
                  - latency_weight * avg_ms - complexity_weight * active_nodes``
    """

    def evaluate(
        self,
        candidate: Candidate,
        samples: list[BenchmarkSample],
        cfg: EvolutionConfig,
    ) -> EvalMetrics:
        n_nodes = len(candidate.active_ops)
        if not samples:
            return EvalMetrics(
                fitness=0.0,
                train_f1=0.0,
                val_f1=0.0,
                mean_iou=0.0,
                precision=0.0,
                recall=0.0,
                avg_fp_per_frame=0.0,
                avg_ms=0.0,
                active_nodes=n_nodes,
            )

        train_s = [s for s in samples if not s.is_holdout] or samples
        val_s = [s for s in samples if s.is_holdout]
        eval_fn = _eval_split_roi if cfg.target_mode == "roi_finder" else _eval_split_end_to_end

        try:
            # Give each worker thread its own ONNX cache to avoid cv2.dnn race conditions
            graph = candidate.graph
            if not hasattr(_THREAD_LOCAL, "onnx_cache"):
                _THREAD_LOCAL.onnx_cache = {}
            graph._onnx_cache = _THREAD_LOCAL.onnx_cache

            tr_f1, prec, rec, tr_iou, tr_fp, tr_ms = eval_fn(graph, train_s, cfg.iou_threshold)
            if val_s:
                va_f1, _, _, _, _, va_ms = eval_fn(graph, val_s, cfg.iou_threshold)
            else:
                va_f1, va_ms = tr_f1, 0.0

            avg_ms = (tr_ms + va_ms) / float(max(1, len(train_s) + len(val_s)))
            # Continuous shaped quality so evolution climbs smoothly even from low initial IoU
            quality = 0.65 * tr_f1 + 0.35 * tr_iou
            fitness = (
                quality
                - cfg.fp_penalty_weight * min(5.0, tr_fp)
                - cfg.latency_weight * avg_ms
                - cfg.complexity_weight * n_nodes
            )
            return EvalMetrics(
                fitness=round(float(fitness), 5),
                train_f1=round(float(tr_f1), 4),
                val_f1=round(float(va_f1), 4),
                mean_iou=round(float(tr_iou), 4),
                precision=round(float(prec), 4),
                recall=round(float(rec), 4),
                avg_fp_per_frame=round(float(tr_fp), 3),
                avg_ms=round(float(avg_ms), 3),
                active_nodes=n_nodes,
            )
        except Exception as exc:
            return EvalMetrics(
                fitness=-1.0,
                train_f1=0.0,
                val_f1=0.0,
                mean_iou=0.0,
                precision=0.0,
                recall=0.0,
                avg_fp_per_frame=0.0,
                avg_ms=999.0,
                active_nodes=n_nodes,
                error=str(exc),
            )


def render_candidate_preview(
    candidate: Candidate,
    sample: BenchmarkSample,
) -> tuple[np.ndarray, str]:
    """Render GT (green) vs Predicted ROI (cyan) overlay and diagnostics text."""
    vis = ensure_bgr(sample.bgr).copy()
    t0 = time.perf_counter()
    try:
        candidate.graph.evaluate(sample.bgr, collect_previews=False, collect_roi_crops=True)
    except Exception as exc:
        return vis, f"Eval error: {exc}"
    ms = (time.perf_counter() - t0) * 1000.0

    preds = _extract_roi_bboxes(candidate.graph)
    if sample.gt_bbox is not None:
        x0, y0, x1, y1 = sample.gt_bbox
        cv2.rectangle(vis, (x0, y0), (x1, y1), (60, 215, 90), 2)
        cv2.putText(vis, f"GT:{sample.gt_label}", (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 215, 90), 1, cv2.LINE_AA)

    best_iou = 0.0
    for idx, (x0, y0, x1, y1) in enumerate(preds[:6]):
        cv2.rectangle(vis, (x0, y0), (x1, y1), (240, 200, 40), 2)
        if sample.gt_bbox is not None:
            best_iou = max(best_iou, bbox_iou((x0, y0, x1, y1), sample.gt_bbox))
        cv2.putText(vis, f"ROI#{idx + 1}", (x0, min(vis.shape[0] - 4, y1 + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 200, 40), 1, cv2.LINE_AA)

    det = getattr(candidate.graph, "last_detection", None)
    det_txt = f"{det[0]} ({det[1] * 100:.0f}%)" if det is not None else "none"
    info = (
        f"GT: {sample.gt_label} | ROIs: {len(preds)} | Best IoU: {best_iou:.2f} | "
        f"Det: {det_txt} | {ms:.2f} ms"
    )
    return vis, info
