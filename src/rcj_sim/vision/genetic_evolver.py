"""Typed Cartesian Genetic Programming (CGP) Vision Pipeline Evolver.

Evolves OpenCV ``VisionGraph`` pipelines from scratch (or seeded from an existing
graph) using multi-objective fitness (F1, latency, complexity) evaluated in
parallel over synthetic 2D, 3D PBR fisheye, or cached-maze benchmark packs.
"""

from __future__ import annotations

from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass, field
import math
import random
import threading
import time
from typing import Any

import cv2
import numpy as np

from .graph import VisionGraph
from .nodes import NODE_REGISTRY
from .registry import PinDef, VisionLink, VisionNode, ensure_bgr


# ---------------------------------------------------------------------------
# Dynamic Typed Operator Pools (discovered from NODE_REGISTRY)
# ---------------------------------------------------------------------------

_IMAGE_OP_EXCLUDE: frozenset[str] = frozenset({
    "source",
    "output",
    "undistort",
    "onnx_classifier",
    "cognitive_rings",
    "smiley_32x32",
    "smiley_algo",
    "overlay",
    "victim_overlay",
    "hough_circles",
    "pad_square",
    "resize",
    "bitwise",
})

_CONTOUR_FILTER_EXCLUDE: frozenset[str] = frozenset({
    "onnx_classifier",
    "cognitive_rings",
    "victim_overlay",
    "smiley_32x32",
})

_IMG_MASK_TYPES: frozenset[str] = frozenset({"image", "mask"})


def _build_operator_pools() -> tuple[list[str], list[str], list[str], list[str]]:
    """Inspect NODE_REGISTRY dynamically and partition into typed operator pools."""
    image_ops: list[str] = []
    mask_gen_ops: list[str] = []
    contour_gen_ops: list[str] = []
    contour_filter_ops: list[str] = []

    for op, spec in NODE_REGISTRY.items():
        in_types = [pt for _, pt in spec.inputs]
        out_types = [pt for _, pt in spec.outputs]

        # Contour generators: 1 image/mask input -> contours output
        if len(in_types) == 1 and in_types[0] in _IMG_MASK_TYPES and "contours" in out_types:
            contour_gen_ops.append(op)
            continue

        # Contour filters: first input is contours -> contours or image output
        if (
            op not in _CONTOUR_FILTER_EXCLUDE
            and len(in_types) >= 1
            and in_types[0] == "contours"
            and any(ot in ("contours", "image") for ot in out_types)
        ):
            contour_filter_ops.append(op)
            continue

        # Image / mask transforms (1-input or 2-input binary mask ops) preserving HxW
        if (
            op not in _IMAGE_OP_EXCLUDE
            and len(in_types) in (1, 2)
            and all(it in _IMG_MASK_TYPES for it in in_types)
            and len(out_types) >= 1
            and out_types[0] in _IMG_MASK_TYPES
        ):
            image_ops.append(op)
            if out_types[0] == "mask" and op in ("threshold", "adaptive_thresh", "hsv_range", "lab_range", "canny"):
                mask_gen_ops.append(op)

    return image_ops, mask_gen_ops, contour_gen_ops, contour_filter_ops


IMAGE_OPS, MASK_GEN_OPS, CONTOUR_GEN_OPS, CONTOUR_FILTER_OPS = _build_operator_pools()


# ---------------------------------------------------------------------------
# Parameter Specs & Safe Clamping / Mutation
# ---------------------------------------------------------------------------
# Each spec is a tuple:
#   ("int", lo, hi)
#   ("odd", lo, hi)
#   ("float", lo, hi)
#   ("bool",)
#   ("choice", [v1, v2, ...])

PARAM_SPECS: dict[str, dict[str, tuple[Any, ...]]] = {
    "grayscale": {"mode": ("choice", [0, 1, 2, 3, 4])},
    "color_convert": {"space": ("choice", [0, 1, 2])},
    "channel_split": {"channel": ("choice", [0, 1, 2])},
    "clahe": {"clip_limit": ("float", 0.5, 6.0), "tile_grid": ("int", 2, 16)},
    "blur": {"method": ("choice", [0, 1, 2]), "ksize": ("odd", 3, 11), "sigma": ("float", 0.3, 3.5)},
    "sharpen": {"amount": ("float", 0.2, 2.5), "radius": ("odd", 3, 9)},
    "normalize": {"alpha": ("float", 0.5, 2.5), "beta": ("float", -40.0, 40.0), "minmax": ("bool",)},
    "gamma": {"gamma": ("float", 0.35, 2.5), "gain": ("float", 0.6, 1.6)},
    "hist_eq": {"mode": ("choice", [0, 1])},
    "invert": {},
    "threshold": {"mode": ("choice", [0, 1, 2, 3, 4, 5]), "thresh": ("int", 20, 235)},
    "adaptive_thresh": {
        "method": ("choice", [0, 1]),
        "block_size": ("odd", 7, 45),
        "c_val": ("int", -10, 18),
        "invert": ("bool",),
    },
    "hsv_range": {
        "h_min": ("int", 0, 179),
        "h_max": ("int", 0, 179),
        "s_min": ("int", 0, 255),
        "s_max": ("int", 0, 255),
        "v_min": ("int", 0, 255),
        "v_max": ("int", 0, 255),
        "invert": ("bool",),
    },
    "lab_range": {
        "l_min": ("int", 0, 255),
        "l_max": ("int", 0, 255),
        "a_min": ("int", 0, 255),
        "a_max": ("int", 0, 255),
        "b_min": ("int", 0, 255),
        "b_max": ("int", 0, 255),
        "invert": ("bool",),
    },
    "morphology": {
        "op": ("choice", [0, 1, 2, 3, 4, 5, 6]),
        "shape": ("choice", [0, 1]),
        "ksize": ("odd", 3, 9),
        "iterations": ("int", 1, 3),
    },
    "canny": {"t1": ("int", 15, 160), "t2": ("int", 40, 240), "aperture": ("choice", [3, 5])},
    "sobel_laplacian": {"method": ("choice", [0, 1]), "ksize": ("choice", [3, 5])},
    "and_gate": {},
    "or_gate": {},
    "not_gate": {},
    "fill_holes": {},
    "blob_filter": {"min_area": ("int", 30, 1500), "max_area": ("int", 4000, 65000)},
    "distance_transform": {"metric": ("choice", [0, 1])},
    "find_contours": {
        "mode": ("choice", [0, 1, 2]),
        "min_area": ("int", 40, 1200),
        "max_area": ("int", 5000, 75000),
    },
    "ellipse_filter": {
        "min_area": ("int", 80, 2000),
        "max_area": ("int", 4000, 65000),
        "min_aspect": ("float", 0.35, 0.85),
        "max_aspect": ("float", 1.15, 2.20),
        "min_circularity": ("float", 0.25, 0.80),
        "min_solidity": ("float", 0.45, 0.90),
    },
    "symmetry_score": {
        "min_area": ("int", 80, 2000),
        "max_area": ("int", 4000, 65000),
        "min_aspect": ("float", 0.35, 0.85),
        "min_inner_contrast": ("float", 4.0, 30.0),
        "min_circ": ("float", 0.25, 0.80),
    },
    "roi_crop": {"pad": ("int", 0, 12), "square_pad": ("bool",)},
    "smiley_32x32": {"mode": ("choice", [0, 1, 2]), "pad": ("int", 0, 10), "invert": ("bool",)},
    "smiley_algo": {"curve_thresh": ("float", 0.4, 2.2), "invert": ("bool",)},
    "onnx_classifier": {"conf_thresh": ("float", 0.30, 0.85), "max_rois": ("int", 1, 6)},
    "cognitive_rings": {
        "num_rays": ("choice", [8, 12, 16, 24]),
        "sat_thresh": ("int", 30, 90),
        "val_black": ("int", 35, 95),
    },
}

_PAIRED_BOUNDS: tuple[tuple[str, str, float], ...] = (
    ("min_area", "max_area", 500.0),
    ("min_aspect", "max_aspect", 0.15),
    ("t1", "t2", 15.0),
    ("h_min", "h_max", 10.0),
    ("s_min", "s_max", 20.0),
    ("v_min", "v_max", 20.0),
    ("l_min", "l_max", 20.0),
    ("a_min", "a_max", 20.0),
    ("b_min", "b_max", 20.0),
)


def _clamp_param(spec: tuple[Any, ...], val: Any) -> Any:
    kind = spec[0]
    if kind == "bool":
        return bool(val)
    if kind == "choice":
        choices = spec[1]
        return val if val in choices else choices[0]
    if kind == "int":
        lo, hi = int(spec[1]), int(spec[2])
        return max(lo, min(hi, int(round(float(val)))))
    if kind == "odd":
        lo, hi = int(spec[1]), int(spec[2])
        v = max(lo, min(hi, int(round(float(val)))))
        if v % 2 == 0:
            v = v + 1 if v < hi else v - 1
        return max(lo, min(hi, v))
    if kind == "float":
        lo, hi = float(spec[1]), float(spec[2])
        return round(max(lo, min(hi, float(val))), 3)
    return val


def _enforce_paired_bounds(op: str, params: dict[str, Any]) -> dict[str, Any]:
    specs = PARAM_SPECS.get(op, {})
    for lo_k, hi_k, gap in _PAIRED_BOUNDS:
        if lo_k in params and hi_k in params:
            if float(params[lo_k]) >= float(params[hi_k]) - gap * 0.25:
                is_int = specs.get(lo_k, ("int",))[0] in ("int", "odd")
                if is_int:
                    hi_lim = int(specs[hi_k][2]) if hi_k in specs else int(params[hi_k])
                    lo_lim = int(specs[lo_k][1]) if lo_k in specs else 0
                    mid = int(params[lo_k])
                    new_hi = min(hi_lim, mid + int(gap))
                    new_lo = max(lo_lim, min(mid, new_hi - int(gap)))
                    params[lo_k] = new_lo
                    params[hi_k] = max(new_lo + 1, new_hi)
                else:
                    hi_lim = float(specs[hi_k][2]) if hi_k in specs else float(params[hi_k])
                    lo_lim = float(specs[lo_k][1]) if lo_k in specs else 0.0
                    mid = float(params[lo_k])
                    new_hi = min(hi_lim, mid + gap)
                    new_lo = max(lo_lim, min(mid, new_hi - gap))
                    params[lo_k] = round(new_lo, 3)
                    params[hi_k] = round(max(new_lo + 0.05, new_hi), 3)
    return params


def _random_params(op: str, rng: random.Random) -> dict[str, Any]:
    base = dict(NODE_REGISTRY[op].default_params) if op in NODE_REGISTRY else {}
    specs = PARAM_SPECS.get(op, {})
    for k, sp in specs.items():
        kind = sp[0]
        if kind == "bool":
            base[k] = rng.random() < 0.5
        elif kind == "choice":
            base[k] = rng.choice(sp[1])
        elif kind == "int":
            base[k] = rng.randint(int(sp[1]), int(sp[2]))
        elif kind == "odd":
            lo, hi = int(sp[1]), int(sp[2])
            odds = list(range(lo | 1, hi + 1, 2))
            base[k] = rng.choice(odds) if odds else (lo | 1)
        elif kind == "float":
            base[k] = round(rng.uniform(float(sp[1]), float(sp[2])), 3)
    return _enforce_paired_bounds(op, base)


def _mutate_params(op: str, params: dict[str, Any], rng: random.Random, rate: float) -> dict[str, Any]:
    out = dict(params)
    specs = PARAM_SPECS.get(op, {})
    for k, sp in specs.items():
        if rng.random() > rate:
            continue
        kind = sp[0]
        cur = out.get(k)
        if kind == "bool":
            out[k] = not bool(cur)
        elif kind == "choice":
            out[k] = rng.choice(sp[1])
        elif kind == "int":
            lo, hi = int(sp[1]), int(sp[2])
            span = max(1.0, (hi - lo) * 0.25)
            base_v = float(cur) if cur is not None else rng.uniform(lo, hi)
            out[k] = _clamp_param(sp, base_v + rng.gauss(0.0, span))
        elif kind == "odd":
            lo, hi = int(sp[1]), int(sp[2])
            span = max(2.0, (hi - lo) * 0.25)
            base_v = float(cur) if cur is not None else rng.uniform(lo, hi)
            out[k] = _clamp_param(sp, base_v + rng.gauss(0.0, span))
        elif kind == "float":
            lo, hi = float(sp[1]), float(sp[2])
            span = max(0.05, (hi - lo) * 0.22)
            base_v = float(cur) if cur is not None else rng.uniform(lo, hi)
            out[k] = _clamp_param(sp, base_v + rng.gauss(0.0, span))
    return _enforce_paired_bounds(op, out)


def _op_input_count(op: str) -> int:
    spec = NODE_REGISTRY.get(op)
    return len(spec.inputs) if spec is not None else 1


# ---------------------------------------------------------------------------
# Typed CGP Genome
# ---------------------------------------------------------------------------


@dataclass
class CGPNodeGene:
    """Single node gene in the Typed Cartesian Genetic Programming DAG."""

    op: str
    inputs: list[int]  # 0 = source, 1..i = previous gene (idx - 1)
    params: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> CGPNodeGene:
        return CGPNodeGene(op=self.op, inputs=list(self.inputs), params=copy.deepcopy(self.params))


@dataclass
class CGPGenome:
    """Typed CGP genome compiling directly into a layout-clean ``VisionGraph``."""

    genes: list[CGPNodeGene]
    contour_gene_idx: int  # 0 = source, 1..len(genes) = gene index (1-based)
    contour_gen_params: dict[str, Any] = field(default_factory=dict)
    use_convex_hull: bool = False
    roi_filter_op: str = "ellipse_filter"
    roi_params: dict[str, Any] = field(default_factory=dict)
    target_mode: str = "roi_finder"  # "roi_finder" | "end_to_end"
    classifier_op: str = "onnx_classifier"  # "onnx_classifier" | "smiley_32x32" | "smiley_algo" | "cognitive_rings"
    classifier_params: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> CGPGenome:
        return CGPGenome(
            genes=[g.clone() for g in self.genes],
            contour_gene_idx=int(self.contour_gene_idx),
            contour_gen_params=copy.deepcopy(self.contour_gen_params),
            use_convex_hull=bool(self.use_convex_hull),
            roi_filter_op=str(self.roi_filter_op),
            roi_params=copy.deepcopy(self.roi_params),
            target_mode=str(self.target_mode),
            classifier_op=str(self.classifier_op),
            classifier_params=copy.deepcopy(self.classifier_params),
        )

    @classmethod
    def random(
        cls,
        rng: random.Random,
        num_nodes: int = 12,
        target_mode: str = "roi_finder",
        classifier_op: str = "onnx_classifier",
        onnx_path: str = "models/smiley_32x32.onnx",
    ) -> CGPGenome:
        """Create a random typed CGP genome with sensible mask-generation bias."""
        n = max(4, int(num_nodes))
        pool = IMAGE_OPS if IMAGE_OPS else ["grayscale", "blur", "adaptive_thresh", "morphology"]
        mask_pool = MASK_GEN_OPS if MASK_GEN_OPS else ["adaptive_thresh", "threshold"]

        genes: list[CGPNodeGene] = []
        for i in range(n):
            # Bias the upper half slightly toward threshold/edge ops so contours are non-empty
            if i == n - 2 and rng.random() < 0.70:
                op = rng.choice(mask_pool)
            elif i == n - 1 and rng.random() < 0.55 and "morphology" in pool:
                op = rng.choice([o for o in ("morphology", "fill_holes", "blob_filter") if o in pool] or pool)
            else:
                op = rng.choice(pool)
            n_in = _op_input_count(op)
            inputs = [rng.randint(0, i) for _ in range(n_in)]
            genes.append(CGPNodeGene(op=op, inputs=inputs, params=_random_params(op, rng)))

        contour_gene_idx = rng.randint(max(1, n // 2), n)
        contour_gen_params = _random_params("find_contours", rng)
        roi_filter_op = "ellipse_filter" if rng.random() < 0.8 else (
            "symmetry_score" if "symmetry_score" in CONTOUR_FILTER_OPS else "ellipse_filter"
        )
        roi_params = _random_params(roi_filter_op, rng)

        clf_op = classifier_op if classifier_op in ("onnx_classifier", "smiley_32x32", "smiley_algo", "cognitive_rings") else "onnx_classifier"
        clf_params = _random_params(clf_op, rng)
        if clf_op == "onnx_classifier":
            clf_params["onnx_path"] = onnx_path
            clf_params["temporal_votes"] = 1
        elif clf_op == "cognitive_rings":
            clf_params["only_when_cognitive"] = False

        return cls(
            genes=genes,
            contour_gene_idx=contour_gene_idx,
            contour_gen_params=contour_gen_params,
            use_convex_hull=rng.random() < 0.25,
            roi_filter_op=roi_filter_op,
            roi_params=roi_params,
            target_mode=target_mode,
            classifier_op=clf_op,
            classifier_params=clf_params,
        )

    def active_gene_indices(self) -> list[int]:
        """Return sorted 0-based indices of genes reachable from ``contour_gene_idx``."""
        n = len(self.genes)
        if n == 0:
            return []
        start = max(0, min(n, int(self.contour_gene_idx)))
        if start == 0:
            return []
        active: set[int] = set()
        stack: list[int] = [start - 1]
        while stack:
            gi = stack.pop()
            if gi < 0 or gi >= n or gi in active:
                continue
            active.add(gi)
            for inp in self.genes[gi].inputs:
                if 1 <= inp <= gi:
                    stack.append(inp - 1)
        return sorted(active)

    def active_ops(self) -> list[str]:
        """Return ordered list of active op names for UI pill-chain display."""
        ops = [self.genes[i].op for i in self.active_gene_indices()]
        ops.append("find_contours")
        if self.use_convex_hull:
            ops.append("convex_hull")
        ops.append(self.roi_filter_op)
        if self.target_mode == "end_to_end":
            if self.classifier_op == "onnx_classifier":
                ops.extend(["roi_crop", "onnx_classifier"])
            elif self.classifier_op in ("smiley_32x32", "smiley_algo"):
                ops.extend(["smiley_32x32", "smiley_algo"])
            elif self.classifier_op == "cognitive_rings":
                ops.append("cognitive_rings")
        return ops

    def to_vision_graph(self) -> VisionGraph:
        """Compile only active reachable genes + ROI/classifier tail into a neat ``VisionGraph``."""
        g = VisionGraph()
        step_x = 220.0
        row_y = 220.0

        src = g.add_node("source", (20.0, 120.0))
        active_idxs = self.active_gene_indices()

        # Compute DAG depth for each active gene to lay out nodes cleanly left-to-right
        depths: dict[int, int] = {}
        for gi in active_idxs:
            d = 1
            for inp in self.genes[gi].inputs:
                if 1 <= inp <= gi and (inp - 1) in depths:
                    d = max(d, depths[inp - 1] + 1)
            depths[gi] = d

        depth_counts: dict[int, int] = {}
        node_map: dict[int, VisionNode] = {0: src}  # 0 -> source, (gi+1) -> gene node
        max_depth = 0
        for gi in active_idxs:
            gene = self.genes[gi]
            d = depths[gi]
            max_depth = max(max_depth, d)
            lane = depth_counts.get(d, 0)
            depth_counts[d] = lane + 1
            pos = (20.0 + d * step_x, 80.0 + lane * row_y)
            node = g.add_node(gene.op, pos)
            node.params.update(copy.deepcopy(gene.params))
            node_map[gi + 1] = node

            for pin_i in range(len(node.inputs)):
                inp_ref = gene.inputs[pin_i] if pin_i < len(gene.inputs) else 0
                if inp_ref not in node_map:
                    inp_ref = 0
                src_n = node_map[inp_ref]
                if src_n.outputs:
                    g.add_link(src_n.outputs[0].id, node.inputs[pin_i].id)

        # Contour generation & ROI filtering tail
        tail_col = max_depth + 1
        cnt_node = g.add_node("find_contours", (20.0 + tail_col * step_x, 120.0))
        cnt_node.params.update(copy.deepcopy(self.contour_gen_params))
        feed_node = node_map.get(self.contour_gene_idx, src)
        g.add_link(feed_node.outputs[0].id, cnt_node.inputs[0].id)
        tail_col += 1

        cur_cnt_node = cnt_node
        cur_cnt_pin_idx = 0

        if self.use_convex_hull and "convex_hull" in NODE_REGISTRY:
            hull_node = g.add_node("convex_hull", (20.0 + tail_col * step_x, 120.0))
            g.add_link(cur_cnt_node.outputs[cur_cnt_pin_idx].id, hull_node.inputs[0].id)
            cur_cnt_node = hull_node
            cur_cnt_pin_idx = 0
            tail_col += 1

        roi_op = self.roi_filter_op if self.roi_filter_op in NODE_REGISTRY else "ellipse_filter"
        roi_node = g.add_node(roi_op, (20.0 + tail_col * step_x, 120.0))
        roi_node.params.update(copy.deepcopy(self.roi_params))
        g.add_link(cur_cnt_node.outputs[cur_cnt_pin_idx].id, roi_node.inputs[0].id)
        if len(roi_node.inputs) > 1:
            g.add_link(src.outputs[0].id, roi_node.inputs[1].id)
        tail_col += 1

        if self.target_mode == "end_to_end":
            if self.classifier_op == "onnx_classifier" and "onnx_classifier" in NODE_REGISTRY:
                crop_node = g.add_node("roi_crop", (20.0 + tail_col * step_x, 280.0))
                crop_node.params.update({"size": 32, "pad": 4, "square_pad": True, "index": 0, "fit_view": False})
                g.add_link(roi_node.outputs[1].id, crop_node.inputs[0].id)
                g.add_link(src.outputs[0].id, crop_node.inputs[1].id)
                tail_col += 1

                clf_node = g.add_node("onnx_classifier", (20.0 + tail_col * step_x, 280.0))
                clf_node.params.update(copy.deepcopy(self.classifier_params))
                clf_node.params.setdefault("temporal_votes", 1)
                g.add_link(crop_node.outputs[0].id, clf_node.inputs[0].id)
                g.add_link(roi_node.outputs[1].id, clf_node.inputs[1].id)
                tail_col += 1

                ovl_node = g.add_node("victim_overlay", (20.0 + tail_col * step_x, 120.0))
                g.add_link(src.outputs[0].id, ovl_node.inputs[0].id)
                g.add_link(roi_node.outputs[1].id, ovl_node.inputs[1].id)
                g.add_link(clf_node.outputs[1].id, ovl_node.inputs[2].id)
                tail_col += 1

                out_node = g.add_node("output", (20.0 + tail_col * step_x, 120.0))
                g.add_link(ovl_node.outputs[0].id, out_node.inputs[0].id)
            elif self.classifier_op in ("smiley_32x32", "smiley_algo") and "smiley_algo" in NODE_REGISTRY:
                s32_node = g.add_node("smiley_32x32", (20.0 + tail_col * step_x, 120.0))
                if self.classifier_op == "smiley_32x32":
                    s32_node.params.update(copy.deepcopy(self.classifier_params))
                g.add_link(roi_node.outputs[1].id, s32_node.inputs[0].id)
                g.add_link(src.outputs[0].id, s32_node.inputs[1].id)
                tail_col += 1

                algo_node = g.add_node("smiley_algo", (20.0 + tail_col * step_x, 120.0))
                if self.classifier_op == "smiley_algo":
                    algo_node.params.update(copy.deepcopy(self.classifier_params))
                g.add_link(s32_node.outputs[0].id, algo_node.inputs[0].id)
                tail_col += 1

                out_node = g.add_node("output", (20.0 + tail_col * step_x, 120.0))
                g.add_link(algo_node.outputs[0].id, out_node.inputs[0].id)
            elif self.classifier_op == "cognitive_rings" and "cognitive_rings" in NODE_REGISTRY:
                cog_node = g.add_node("cognitive_rings", (20.0 + tail_col * step_x, 120.0))
                cog_node.params.update(copy.deepcopy(self.classifier_params))
                cog_node.params["only_when_cognitive"] = False
                g.add_link(src.outputs[0].id, cog_node.inputs[0].id)
                g.add_link(roi_node.outputs[1].id, cog_node.inputs[1].id)
                tail_col += 1

                out_node = g.add_node("output", (20.0 + tail_col * step_x, 120.0))
                g.add_link(cog_node.outputs[0].id, out_node.inputs[0].id)
            else:
                out_node = g.add_node("output", (20.0 + tail_col * step_x, 120.0))
                g.add_link(roi_node.outputs[0].id, out_node.inputs[0].id)
        else:
            out_node = g.add_node("output", (20.0 + tail_col * step_x, 120.0))
            g.add_link(roi_node.outputs[0].id, out_node.inputs[0].id)

        g.needs_pos_init = True
        return g

    def mutate(self, rng: random.Random, rate: float = 0.20) -> CGPGenome:
        """Return a mutated copy of this genome with parameter-safe clamping."""
        child = self.clone()
        pool = IMAGE_OPS if IMAGE_OPS else ["grayscale", "blur", "adaptive_thresh", "morphology"]
        n = len(child.genes)
        eff_rate = max(0.02, min(0.95, float(rate)))

        for i, gene in enumerate(child.genes):
            if rng.random() < eff_rate * 0.45:
                new_op = rng.choice(pool)
                gene.op = new_op
                n_in = _op_input_count(new_op)
                gene.inputs = [rng.randint(0, i) for _ in range(n_in)]
                gene.params = _random_params(new_op, rng)
            else:
                for k in range(len(gene.inputs)):
                    if rng.random() < eff_rate * 0.65:
                        gene.inputs[k] = rng.randint(0, i)
                gene.params = _mutate_params(gene.op, gene.params, rng, eff_rate)

        if n > 0 and rng.random() < eff_rate * 0.55:
            child.contour_gene_idx = rng.randint(1, n)

        child.contour_gen_params = _mutate_params("find_contours", child.contour_gen_params, rng, eff_rate)

        if rng.random() < eff_rate * 0.25:
            child.use_convex_hull = not child.use_convex_hull

        if rng.random() < eff_rate * 0.20 and "symmetry_score" in CONTOUR_FILTER_OPS:
            new_roi_op = "symmetry_score" if child.roi_filter_op == "ellipse_filter" else "ellipse_filter"
            child.roi_filter_op = new_roi_op
            child.roi_params = _random_params(new_roi_op, rng)
        else:
            child.roi_params = _mutate_params(child.roi_filter_op, child.roi_params, rng, eff_rate)

        if child.target_mode == "end_to_end":
            child.classifier_params = _mutate_params(child.classifier_op, child.classifier_params, rng, eff_rate)
            if child.classifier_op == "onnx_classifier":
                child.classifier_params["temporal_votes"] = 1
            elif child.classifier_op == "cognitive_rings":
                child.classifier_params["only_when_cognitive"] = False

        return child

    @classmethod
    def crossover(cls, parent_a: CGPGenome, parent_b: CGPGenome, rng: random.Random) -> CGPGenome:
        """Uniform / block crossover between two compatible CGP genomes."""
        n = min(len(parent_a.genes), len(parent_b.genes))
        if n == 0:
            return parent_a.clone()

        cut = rng.randint(1, max(1, n - 1))
        genes: list[CGPNodeGene] = []
        for i in range(n):
            src_g = parent_a.genes[i] if i < cut else parent_b.genes[i]
            g_copy = src_g.clone()
            # Ensure input indices remain valid DAG references (0..i)
            g_copy.inputs = [max(0, min(i, inp)) for inp in g_copy.inputs]
            genes.append(g_copy)

        take_a_tail = rng.random() < 0.5
        tail_src = parent_a if take_a_tail else parent_b
        return cls(
            genes=genes,
            contour_gene_idx=max(0, min(n, tail_src.contour_gene_idx)),
            contour_gen_params=copy.deepcopy(tail_src.contour_gen_params),
            use_convex_hull=tail_src.use_convex_hull,
            roi_filter_op=tail_src.roi_filter_op,
            roi_params=copy.deepcopy(tail_src.roi_params),
            target_mode=parent_a.target_mode,
            classifier_op=parent_a.classifier_op,
            classifier_params=copy.deepcopy(tail_src.classifier_params),
        )


def genome_from_vision_graph(
    graph: VisionGraph,
    num_nodes: int = 12,
    target_mode: str = "roi_finder",
    classifier_op: str = "onnx_classifier",
    onnx_path: str = "models/smiley_32x32.onnx",
    seed: int = 42,
) -> CGPGenome:
    """Extract a seed ``CGPGenome`` from an existing ``VisionGraph`` (fallback to random if incompatible)."""
    rng = random.Random(seed)
    n = max(4, int(num_nodes))
    base = CGPGenome.random(
        rng,
        num_nodes=n,
        target_mode=target_mode,
        classifier_op=classifier_op,
        onnx_path=onnx_path,
    )
    if graph is None or not graph.nodes:
        return base

    try:
        topo_order, in_map = graph._ensure_topo_cache()
        pin_to_node: dict[int, int] = {}
        for nid, node in graph.nodes.items():
            for p in node.outputs:
                pin_to_node[p.id] = nid

        # Extract image/mask ops in topological order
        img_nodes: list[VisionNode] = []
        nid_to_gene_ref: dict[int, int] = {}
        contour_node: VisionNode | None = None
        roi_node: VisionNode | None = None
        clf_node: VisionNode | None = None
        has_hull = False

        for nid in topo_order:
            node = graph.nodes[nid]
            if node.op == "source":
                nid_to_gene_ref[nid] = 0
            elif node.op in IMAGE_OPS and len(img_nodes) < n:
                img_nodes.append(node)
                nid_to_gene_ref[nid] = len(img_nodes)  # 1-based gene ref
            elif node.op == "find_contours" and contour_node is None:
                contour_node = node
            elif node.op == "convex_hull":
                has_hull = True
            elif node.op in ("ellipse_filter", "symmetry_score") and roi_node is None:
                roi_node = node
            elif node.op in ("onnx_classifier", "smiley_algo", "smiley_32x32", "cognitive_rings") and clf_node is None:
                clf_node = node

        if not img_nodes:
            return base

        genes: list[CGPNodeGene] = []
        for idx, node in enumerate(img_nodes):
            in_refs: list[int] = []
            for p in node.inputs:
                sp = in_map.get(p.id)
                src_nid = pin_to_node.get(sp) if sp is not None else None
                ref = nid_to_gene_ref.get(src_nid, 0) if src_nid is not None else 0
                in_refs.append(max(0, min(idx, ref)))
            params = _enforce_paired_bounds(node.op, dict(node.params))
            genes.append(CGPNodeGene(op=node.op, inputs=in_refs, params=params))

        # Pad remaining CGP slots with neutral random genes (inactive until mutated into path)
        while len(genes) < n:
            i = len(genes)
            op = rng.choice(IMAGE_OPS)
            genes.append(CGPNodeGene(op=op, inputs=[rng.randint(0, i) for _ in range(_op_input_count(op))], params=_random_params(op, rng)))

        contour_ref = len(img_nodes)
        if contour_node is not None and contour_node.inputs:
            sp = in_map.get(contour_node.inputs[0].id)
            src_nid = pin_to_node.get(sp) if sp is not None else None
            if src_nid in nid_to_gene_ref:
                contour_ref = max(1, min(n, nid_to_gene_ref[src_nid]))

        contour_params = (
            _enforce_paired_bounds("find_contours", dict(contour_node.params))
            if contour_node is not None
            else base.contour_gen_params
        )
        roi_op = roi_node.op if roi_node is not None else base.roi_filter_op
        roi_params = (
            _enforce_paired_bounds(roi_op, dict(roi_node.params))
            if roi_node is not None
            else base.roi_params
        )

        out_clf_op = classifier_op
        out_clf_params = dict(base.classifier_params)
        if clf_node is not None and target_mode == "end_to_end":
            out_clf_op = clf_node.op
            out_clf_params = dict(clf_node.params)
            if out_clf_op == "onnx_classifier":
                out_clf_params["temporal_votes"] = 1
            elif out_clf_op == "cognitive_rings":
                out_clf_params["only_when_cognitive"] = False

        return CGPGenome(
            genes=genes,
            contour_gene_idx=contour_ref,
            contour_gen_params=contour_params,
            use_convex_hull=has_hull,
            roi_filter_op=roi_op,
            roi_params=roi_params,
            target_mode=target_mode,
            classifier_op=out_clf_op,
            classifier_params=out_clf_params,
        )
    except Exception:
        return base


# ---------------------------------------------------------------------------
# Benchmark Samples & Pack Builders
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkSample:
    """Single labeled benchmark frame for genetic vision evaluation."""

    bgr: np.ndarray
    gt_bbox: tuple[int, int, int, int] | None  # (x1, y1, x2, y2) or None for negative
    gt_label: str  # "happy" | "sad" | "neutral" | "cognitive" | "negative"
    is_holdout: bool = False
    meta: str = ""


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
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


def _draw_synthetic_wall_bg(
    w: int,
    h: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Generate a realistic RCJ white/off-white maze wall background with gradient & floor strip."""
    base_v = rng.uniform(165.0, 228.0)
    gx = rng.uniform(-34.0, 34.0)
    gy = rng.uniform(-26.0, 26.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(max(1, w)) - 0.5
    yn = yy / float(max(1, h)) - 0.5
    wall_luma = np.clip(base_v + gx * xn + gy * yn, 95.0, 248.0)

    # Slight warm/cool lighting tint
    tint = np.array([rng.uniform(0.94, 1.04), rng.uniform(0.96, 1.03), rng.uniform(0.95, 1.05)], dtype=np.float32)
    img = np.clip(wall_luma[:, :, None] * tint[None, None, :], 0.0, 255.0).astype(np.uint8)

    # Dark floor strip near bottom
    floor_y = int(h * rng.uniform(0.78, 0.90))
    floor_col = (rng.randint(45, 90), rng.randint(48, 92), rng.randint(50, 95))
    cv2.rectangle(img, (0, floor_y), (w, h), floor_col, -1)
    cv2.line(img, (0, floor_y), (w, floor_y), (35, 35, 38), 2)

    # Optional vertical aluminum extrusion post at edge
    if rng.random() < 0.45:
        px = rng.randint(4, 24) if rng.random() < 0.5 else rng.randint(w - 28, w - 6)
        pw = rng.randint(6, 12)
        cv2.rectangle(img, (px, 0), (min(w - 1, px + pw), floor_y), (115, 118, 122), -1)

    # Subtle sensor grain
    sigma = rng.uniform(1.5, 5.5)
    noise = np_rng.normal(0.0, sigma, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return img


def _draw_synthetic_smiley(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    subtype: str,
    rng: random.Random,
) -> tuple[int, int, int, int]:
    """Draw a high-contrast smiley victim onto ``canvas`` and return its exact bbox."""
    # High-contrast disc background + dark outline/features
    bg_col = rng.choice([(242, 242, 242), (232, 238, 245), (210, 235, 245), (235, 242, 225)])
    fg_col = rng.choice([(18, 18, 22), (25, 25, 30), (35, 30, 25), (20, 45, 110)])
    thk = max(2, int(round(min(rx, ry) * rng.uniform(0.10, 0.16))))

    cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, bg_col, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, fg_col, thk, cv2.LINE_AA)

    # Eyes
    ex_off = max(3, int(round(rx * 0.34)))
    ey = cy - max(2, int(round(ry * 0.22)))
    er = max(2, int(round(min(rx, ry) * 0.12)))
    cv2.circle(canvas, (cx - ex_off, ey), er, fg_col, -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx + ex_off, ey), er, fg_col, -1, cv2.LINE_AA)

    # Mouth
    mw = max(4, int(round(rx * 0.44)))
    mh = max(3, int(round(ry * 0.24)))
    my = cy + max(3, int(round(ry * 0.22)))
    if subtype == "happy":
        cv2.ellipse(canvas, (cx, my - mh // 3), (mw, mh), 0, 15, 165, fg_col, thk, cv2.LINE_AA)
    elif subtype == "sad":
        cv2.ellipse(canvas, (cx, my + mh // 2), (mw, mh), 0, 195, 345, fg_col, thk, cv2.LINE_AA)
    else:  # neutral
        cv2.line(canvas, (cx - mw, my), (cx + mw, my), fg_col, thk, cv2.LINE_AA)

    h, w = canvas.shape[:2]
    pad = max(1, thk // 2)
    return (max(0, cx - rx - pad), max(0, cy - ry - pad), min(w, cx + rx + pad), min(h, cy + ry + pad))


def _draw_synthetic_cognitive(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    rng: random.Random,
) -> tuple[int, int, int, int]:
    """Draw a 5-ring colored cognitive target onto ``canvas`` and return its exact bbox."""
    ring_colors_bgr = [
        (30, 30, 30),      # Black (-2)
        (45, 45, 210),     # Red (-1)
        (40, 195, 248),    # Yellow (0)
        (55, 145, 52),     # Green (+1)
        (210, 118, 28),    # Blue (+2)
    ]
    n_rings = rng.choice([4, 5])
    chosen = [rng.choice(ring_colors_bgr) for _ in range(n_rings)]
    for ri, col in enumerate(chosen):
        frac = 1.0 - (ri / float(n_rings))
        rxi = max(3, int(round(rx * frac)))
        ryi = max(3, int(round(ry * frac)))
        cv2.ellipse(canvas, (cx, cy), (rxi, ryi), 0, 0, 360, col, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy), (rx, ry), 0, 0, 360, (25, 25, 25), 2, cv2.LINE_AA)

    h, w = canvas.shape[:2]
    return (max(0, cx - rx - 1), max(0, cy - ry - 1), min(w, cx + rx + 1), min(h, cy + ry + 1))


def _draw_synthetic_decoy(canvas: np.ndarray, rng: random.Random) -> None:
    """Draw non-victim wall clutter (square sign, tape strip, shadow patch) on negative frames."""
    h, w = canvas.shape[:2]
    kind = rng.choice(["empty", "square", "stripes", "corner_shadow"])
    if kind == "empty":
        return
    col = (rng.randint(35, 95), rng.randint(35, 95), rng.randint(35, 95))
    cx = rng.randint(w // 4, 3 * w // 4)
    cy = rng.randint(h // 4, int(h * 0.65))
    if kind == "square":
        s = rng.randint(16, 36)
        cv2.rectangle(canvas, (cx - s, cy - s), (cx + s, cy + s), col, rng.randint(2, 4))
    elif kind == "stripes":
        for k in range(-2, 3):
            y = cy + k * 9
            cv2.line(canvas, (cx - 32, y), (cx + 32, y), col, 2)
    else:
        cv2.rectangle(canvas, (0, 0), (rng.randint(40, 100), rng.randint(40, 90)), col, -1)


BenchmarkProgress = Generator[tuple[float, str], None, list[BenchmarkSample]]


def drain_benchmark(gen: BenchmarkProgress) -> list[BenchmarkSample]:
    """Run an ``iter_build_*`` generator to completion and return its samples (the blocking builders use this)."""
    while True:
        try:
            next(gen)
        except StopIteration as stop:
            return stop.value


def iter_build_synthetic_benchmark_pack(
    num_samples: int = 24,
    holdout_frac: float = 0.2,
    seed: int = 42,
    width: int = 320,
    height: int = 240,
) -> BenchmarkProgress:
    """Fast pure-CPU/OpenCV benchmark pack (320x240) with exact GT bboxes and labels.

    Generator: yields ``(fraction, text)`` after every sample so a job can poll cancellation; returns the samples."""
    n = max(4, int(num_samples))
    rng = random.Random(int(seed))
    np_rng = np.random.default_rng(int(seed))
    class_cycle = ["happy", "sad", "neutral", "cognitive", "negative"]

    samples: list[BenchmarkSample] = []
    for i in range(n):
        lbl = class_cycle[i % len(class_cycle)]
        img = _draw_synthetic_wall_bg(width, height, rng, np_rng)
        gt_bbox: tuple[int, int, int, int] | None = None

        if lbl != "negative":
            rad = rng.randint(24, 48)
            rx = max(18, int(round(rad * rng.uniform(0.84, 1.05))))
            ry = max(18, int(round(rad * rng.uniform(0.88, 1.06))))
            cx = rng.randint(rx + 26, max(rx + 27, width - rx - 26))
            cy = rng.randint(ry + 22, max(ry + 23, int(height * 0.72) - ry))
            if lbl == "cognitive":
                gt_bbox = _draw_synthetic_cognitive(img, cx, cy, rx, ry, rng)
            else:
                gt_bbox = _draw_synthetic_smiley(img, cx, cy, rx, ry, lbl, rng)
        else:
            _draw_synthetic_decoy(img, rng)

        if rng.random() < 0.35:
            img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.4, 0.9))

        samples.append(
            BenchmarkSample(
                bgr=img,
                gt_bbox=gt_bbox,
                gt_label=lbl,
                is_holdout=False,
                meta=f"synth_{i:03d}_{lbl}",
            )
        )
        yield (i + 1) / n, f"synthetic sample {i + 1}/{n}"

    # Stratified holdout split
    n_holdout = max(1, int(round(n * max(0.05, min(0.5, float(holdout_frac))))))
    indices = list(range(n))
    rng.shuffle(indices)
    for idx in indices[:n_holdout]:
        samples[idx].is_holdout = True
    return samples


def build_synthetic_benchmark_pack(
    num_samples: int = 24,
    holdout_frac: float = 0.2,
    seed: int = 42,
    width: int = 320,
    height: int = 240,
) -> list[BenchmarkSample]:
    """Blocking variant of :func:`iter_build_synthetic_benchmark_pack`."""
    return drain_benchmark(iter_build_synthetic_benchmark_pack(num_samples, holdout_frac, seed, width, height))


def _canonical_victim_label(v: Any) -> str:
    vtype = str(getattr(v, "type", "smiley")).lower()
    sub = str(getattr(v, "subtype", "happy")).lower()
    if sub.startswith("fake"):
        return "negative"
    if vtype == "cognitive":
        return "cognitive"
    if sub in ("happy", "sad", "neutral"):
        return sub
    return "happy"


def iter_build_3d_benchmark_pack(
    maze: Any,
    renderer: Any,
    rig: Any,
    fisheye: Any,
    robot_model: np.ndarray,
    wall_aabbs: list[Any],
    lighting: Any,
    num_samples: int = 24,
    holdout_frac: float = 0.2,
    seed: int = 42,
) -> BenchmarkProgress:
    """Render real 3D PBR fisheye victim + negative wall frames with exact projected GT bboxes.

    Generator for a GL-slice job (one render per step): yields ``(fraction, text)``, returns the samples."""
    from ..dataset.pose_sampler import (
        _is_segment_clear_of_walls,
        collect_solid_walls,
        sample_victim_render_pose,
    )
    from ..render.fisheye_rig import project_victim_bbox_fisheye
    from .gl_interop import read_gl_texture_bgr

    @dataclass
    class _DefaultPoseRange:
        dist_min_m: float = 0.11
        dist_max_m: float = 0.24
        cam_h_min_m: float = 0.055
        cam_h_max_m: float = 0.090
        yaw_max_deg: float = 24.0
        pitch_max_deg: float = 8.0
        lateral_max_m: float = 0.05

    @dataclass
    class _DefaultLightVar:
        enabled: bool = True
        led_min: float = 0.55
        led_max: float = 1.25
        exp_min: float = 0.85
        exp_max: float = 1.25
        kelvin_min: float = 4200.0
        kelvin_max: float = 6500.0
        noise_min: float = 0.02
        noise_max: float = 0.15

    @dataclass
    class _DefaultNoiseVar:
        enabled: bool = False
        grain_max: float = 0.0
        jpeg_min: int = 95
        motion_blur_prob: float = 0.0
        vignette_max: float = 0.0
        chromatic_max: float = 0.0

    rng = random.Random(int(seed))
    n = max(4, int(num_samples))
    victims = list(getattr(maze, "victims", []))
    n_neg = max(1, n // 4) if victims else n
    n_pos = n - n_neg

    pose_range = _DefaultPoseRange()
    light_var = _DefaultLightVar()
    noise_var = _DefaultNoiseVar()
    samples: list[BenchmarkSample] = []

    # Positive victim renders
    for i in range(n_pos):
        yield i / max(1, n), f"3D victim render {i + 1}/{n_pos}"
        if not victims:
            break
        v = victims[i % len(victims)]
        chosen_sp = None
        chosen_gt = None
        tile = maze.tiles.get((v.col, v.row, v.elevation_level))
        base_y = tile.elevation_m if tile else 0.0
        for _ in range(10):
            sp = sample_victim_render_pose(maze, v, wall_aabbs, pose_range, light_var, noise_var, lighting, rng=rng)
            gt = project_victim_bbox_fisheye(
                sp.v_pos, sp.r_wall, max(0.015, v.diameter_m * 0.5),
                sp.c_pos, sp.c_rot, fisheye, rig.out_width, rig.out_height,
            )
            if gt is not None and (gt[2] - gt[0]) >= 12 and (gt[3] - gt[1]) >= 12:
                if _is_segment_clear_of_walls(sp.c_pos, sp.v_pos, wall_aabbs, base_y, maze.settings.wall_height_m):
                    chosen_sp, chosen_gt = sp, gt
                    break
        if chosen_sp is None or chosen_gt is None:
            continue
        renderer.render_shadow_map(robot_model, led_pos=chosen_sp.led_pos, led_dir=chosen_sp.led_dir, lighting=chosen_sp.lighting)
        rig.render_victim_pose(
            renderer, chosen_sp.c_pos, chosen_sp.c_rot, robot_model,
            chosen_sp.led_pos, chosen_sp.led_dir, chosen_sp.lighting, fisheye,
        )
        bgr = read_gl_texture_bgr(rig.victim_cam.out_tex)
        lbl = _canonical_victim_label(v)
        samples.append(
            BenchmarkSample(
                bgr=bgr,
                gt_bbox=None if lbl == "negative" else chosen_gt,
                gt_label=lbl,
                meta=f"3d_{v.id}_{chosen_sp.dist_m*100:.0f}cm",
            )
        )

    # Negative empty-wall renders
    victim_walls = {(v.col, v.row, v.elevation_level, v.wall_side) for v in victims}
    empty_walls = [w for w in collect_solid_walls(maze) if w not in victim_walls]
    s_m = maze.settings.tile_size_m
    half_t = maze.settings.wall_thickness_m * 0.5
    for i in range(n_neg):
        yield (n_pos + i) / max(1, n), f"3D wall render {i + 1}/{n_neg}"
        if not empty_walls:
            break
        col, row, lvl, side = empty_walls[rng.randrange(len(empty_walls))]
        tile = maze.tiles.get((col, row, lvl))
        base_y = tile.elevation_m if tile else 0.0
        cx_t, cz_t = (col + 0.5) * s_m, (row + 0.5) * s_m
        dist = rng.uniform(0.12, 0.22)
        cam_y = base_y + rng.uniform(0.06, 0.09)
        if side == "north":
            w_pt = np.array([cx_t, cam_y, row * s_m + half_t], dtype=np.float32)
            n_in = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        elif side == "south":
            w_pt = np.array([cx_t, cam_y, (row + 1) * s_m - half_t], dtype=np.float32)
            n_in = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        elif side == "west":
            w_pt = np.array([col * s_m + half_t, cam_y, cz_t], dtype=np.float32)
            n_in = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            w_pt = np.array([(col + 1) * s_m - half_t, cam_y, cz_t], dtype=np.float32)
            n_in = np.array([-1.0, 0.0, 0.0], dtype=np.float32)

        c_pos = w_pt + n_in * dist
        fwd = -n_in
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, up)
        right /= max(float(np.linalg.norm(right)), 1e-6)
        c_rot = np.stack([right, up, -fwd], axis=1).astype(np.float32)
        led_pos = (c_pos, c_pos)
        led_dir = (fwd, fwd)
        renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=lighting)
        rig.render_victim_pose(renderer, c_pos, c_rot, robot_model, led_pos, led_dir, lighting, fisheye)
        bgr = read_gl_texture_bgr(rig.victim_cam.out_tex)
        samples.append(
            BenchmarkSample(
                bgr=bgr,
                gt_bbox=None,
                gt_label="negative",
                meta=f"3d_neg_{col}_{row}_{side}",
            )
        )

    if samples:
        n_holdout = max(1, int(round(len(samples) * max(0.05, min(0.5, float(holdout_frac))))))
        idxs = list(range(len(samples)))
        rng.shuffle(idxs)
        for idx in idxs[:n_holdout]:
            samples[idx].is_holdout = True
    return samples


def build_3d_benchmark_pack(
    maze: Any,
    renderer: Any,
    rig: Any,
    fisheye: Any,
    robot_model: np.ndarray,
    wall_aabbs: list[Any],
    lighting: Any,
    num_samples: int = 24,
    holdout_frac: float = 0.2,
    seed: int = 42,
) -> list[BenchmarkSample]:
    """Blocking variant of :func:`iter_build_3d_benchmark_pack` (runs on the calling GL thread)."""
    return drain_benchmark(
        iter_build_3d_benchmark_pack(
            maze, renderer, rig, fisheye, robot_model, wall_aabbs, lighting, num_samples, holdout_frac, seed
        )
    )


def _victim_world_pos_and_basis(maze: Any, v: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (v_pos, r_wall, n_in, base_y) for a VictimSpec in maze world coordinates."""
    tile = maze.tiles.get((v.col, v.row, v.elevation_level))
    if tile is None:
        tile = next((t for t in maze.tiles.values() if t.col == v.col and t.row == v.row), None)
    base_y = tile.elevation_m if tile else 0.0
    s_m = maze.settings.tile_size_m
    half_t = maze.settings.wall_thickness_m * 0.5
    cx_t, cz_t = (v.col + 0.5) * s_m, (v.row + 0.5) * s_m
    mount_y = base_y + (v.mount_y_m if v.mount_y_m is not None else 0.070) + v.offset_xy[1]
    along = v.offset_xy[0]

    if v.wall_side == "north":
        v_pos = np.array([cx_t + along, mount_y, v.row * s_m + half_t], dtype=np.float32)
        n_in = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        r_wall = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    elif v.wall_side == "south":
        v_pos = np.array([cx_t - along, mount_y, (v.row + 1) * s_m - half_t], dtype=np.float32)
        n_in = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        r_wall = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    elif v.wall_side == "west":
        v_pos = np.array([v.col * s_m + half_t, mount_y, cz_t - along], dtype=np.float32)
        n_in = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        r_wall = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    else:
        v_pos = np.array([(v.col + 1) * s_m - half_t, mount_y, cz_t + along], dtype=np.float32)
        n_in = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        r_wall = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return v_pos, r_wall, n_in, base_y


def iter_build_cached_maze_benchmark(
    maze: Any,
    renderer: Any,
    rig: Any,
    wall_aabbs: list[Any],
    lighting: Any,
    fisheye: Any,
    max_sim_s: float = 25.0,
    cam_hz: float = 4.0,
    holdout_frac: float = 0.2,
    dt: float = 0.025,
    max_negatives: int = 24,
) -> BenchmarkProgress:
    """Drive the robot through the maze ONCE, caching stereo frames + projected GT victim bboxes.

    Generator for a GL-slice job: yields ``(fraction, text)`` after every camera render (and every 40 physics
    steps in between), returns the samples."""
    from ..core.robot_controller import RobotController
    from ..dataset.pose_sampler import _is_segment_clear_of_walls
    from ..render.fisheye_rig import project_victim_bbox_fisheye
    from .gl_interop import read_gl_texture_bgr

    robot = RobotController(maze, wall_aabbs)
    robot.auto_explore = True
    robot.mapping_enabled = True
    robot.pid.target_speed = 0.28

    cam_interval = 1.0 / max(1.0, float(cam_hz))
    n_steps = max(1, int(math.ceil(max_sim_s / dt)))
    next_cam_t = 0.0

    victim_geom = [(v, *_victim_world_pos_and_basis(maze, v)) for v in getattr(maze, "victims", [])]
    pos_samples: list[BenchmarkSample] = []
    neg_samples: list[BenchmarkSample] = []

    for step_i in range(n_steps):
        robot.update(dt, 0.0, 0.0)
        if step_i % 40 == 0:
            yield step_i / n_steps, f"maze drive {robot._sim_time:.1f}/{max_sim_s:.0f} s"
        if robot._sim_time >= next_cam_t:
            next_cam_t += cam_interval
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
            cam_views = (
                ("left", l_pos, l_rot, read_gl_texture_bgr(rig.left.out_tex)),
                ("right", r_pos, r_rot, read_gl_texture_bgr(rig.right.out_tex)),
            )

            yield step_i / n_steps, f"maze camera frame at {robot._sim_time:.1f} s"
            for cam_name, c_pos, c_rot, bgr in cam_views:
                best_v = None
                best_gt = None
                best_area = 0
                for v, v_pos, r_wall, n_in, base_y in victim_geom:
                    to_cam = c_pos - v_pos
                    dist = float(np.linalg.norm(to_cam))
                    if dist > 0.36 or dist < 0.04:
                        continue
                    if float(np.dot(to_cam, n_in)) <= 0.02:
                        continue
                    gt = project_victim_bbox_fisheye(
                        v_pos, r_wall, max(0.015, v.diameter_m * 0.5),
                        c_pos, c_rot, fisheye, rig.out_width, rig.out_height,
                    )
                    if gt is None:
                        continue
                    bw, bh = gt[2] - gt[0], gt[3] - gt[1]
                    if bw < 14 or bh < 14:
                        continue
                    if not _is_segment_clear_of_walls(c_pos, v_pos, wall_aabbs, base_y, maze.settings.wall_height_m):
                        continue
                    area = bw * bh
                    if area > best_area:
                        best_area = area
                        best_v = v
                        best_gt = gt

                if best_v is not None and best_gt is not None:
                    lbl = _canonical_victim_label(best_v)
                    pos_samples.append(
                        BenchmarkSample(
                            bgr=bgr,
                            gt_bbox=None if lbl == "negative" else best_gt,
                            gt_label=lbl,
                            meta=f"maze_{cam_name}_t{robot._sim_time:.1f}s_{best_v.id}",
                        )
                    )
                else:
                    neg_samples.append(
                        BenchmarkSample(
                            bgr=bgr,
                            gt_bbox=None,
                            gt_label="negative",
                            meta=f"maze_{cam_name}_t{robot._sim_time:.1f}s_neg",
                        )
                    )

        if robot.run_finished:
            break

    # Subsample negatives evenly so dataset stays balanced and fast
    target_neg = min(len(neg_samples), max(max_negatives, len(pos_samples)))
    if len(neg_samples) > target_neg > 0:
        step = len(neg_samples) / float(target_neg)
        neg_samples = [neg_samples[int(i * step)] for i in range(target_neg)]

    samples = pos_samples + neg_samples
    if samples:
        rng = random.Random(1337)
        n_holdout = max(1, int(round(len(samples) * max(0.05, min(0.5, float(holdout_frac))))))
        idxs = list(range(len(samples)))
        rng.shuffle(idxs)
        for idx in idxs[:n_holdout]:
            samples[idx].is_holdout = True
    return samples


def build_cached_maze_benchmark(
    maze: Any,
    renderer: Any,
    rig: Any,
    wall_aabbs: list[Any],
    lighting: Any,
    fisheye: Any,
    max_sim_s: float = 25.0,
    cam_hz: float = 4.0,
    holdout_frac: float = 0.2,
    dt: float = 0.025,
    max_negatives: int = 24,
) -> list[BenchmarkSample]:
    """Blocking variant of :func:`iter_build_cached_maze_benchmark` (runs on the calling GL thread)."""
    return drain_benchmark(
        iter_build_cached_maze_benchmark(
            maze, renderer, rig, wall_aabbs, lighting, fisheye, max_sim_s, cam_hz, holdout_frac, dt, max_negatives
        )
    )


# ---------------------------------------------------------------------------
# Multi-Objective Fitness Evaluation & Preview Rendering
# ---------------------------------------------------------------------------


@dataclass
class GeneticConfig:
    """Configuration for Typed CGP Vision Evolution."""

    population_size: int = 24
    elite_count: int = 4
    tournament_k: int = 3
    num_nodes: int = 12
    mutation_rate: float = 0.20
    crossover_rate: float = 0.55
    latency_weight: float = 0.008
    complexity_weight: float = 0.005
    iou_threshold: float = 0.35
    target_mode: str = "roi_finder"  # "roi_finder" | "end_to_end"
    classifier_op: str = "onnx_classifier"  # "onnx_classifier" | "smiley_32x32" | "smiley_algo" | "cognitive_rings"
    onnx_path: str = "models/smiley_32x32.onnx"
    workers: int = 4
    max_generations: int = 100  # 0 = run until stopped
    seed: int = 42


@dataclass
class IndividualResult:
    """Evaluation metrics for one compiled CGP genome."""

    genome: CGPGenome
    fitness: float
    train_f1: float
    val_f1: float
    mean_iou: float
    avg_ms: float
    active_nodes: int
    tp: int = 0
    fp: int = 0
    fn: int = 0
    error: str = ""


@dataclass
class GenerationStats:
    """Per-generation telemetry for UI sparklines & progress display."""

    generation: int
    best_fitness: float
    mean_fitness: float
    best_train_f1: float
    best_val_f1: float
    best_mean_iou: float
    best_avg_ms: float
    best_active_nodes: int
    evals_per_sec: float


# Thread-local ONNX cache so worker threads never share mutable cv2.dnn.Net state
_THREAD_LOCAL = threading.local()


def _get_thread_onnx_cache() -> dict[str, Any]:
    cache = getattr(_THREAD_LOCAL, "onnx_cache", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.onnx_cache = cache
    return cache


def _extract_graph_pred_label(graph: VisionGraph) -> str | None:
    """Extract canonical predicted victim label from a VisionGraph after evaluation."""
    if graph.last_detection is not None:
        lbl = str(graph.last_detection[0]).lower().strip()
        if lbl and lbl != "unknown":
            return lbl
    for node in graph.nodes.values():
        if node.op == "cognitive_rings" and node.last_info and node.last_info != "gated":
            sub = str(node.last_info)
            if "[" in sub and "]" in sub:
                ring_len = sub.rfind("]") - sub.find("[") - 1
                if ring_len >= 3 and ("(" in sub or "SUM=" in sub):
                    return "cognitive"
    return None


def _compute_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / float(denom)) if denom > 0 else 0.0


def evaluate_genome(
    genome: CGPGenome,
    samples: list[BenchmarkSample],
    cfg: GeneticConfig,
) -> IndividualResult:
    """Compile and evaluate a ``CGPGenome`` on train & holdout benchmark samples."""
    active_nodes = len(genome.active_ops())
    if not samples:
        return IndividualResult(
            genome=genome,
            fitness=-1.0,
            train_f1=0.0,
            val_f1=0.0,
            mean_iou=0.0,
            avg_ms=0.0,
            active_nodes=active_nodes,
            error="empty_samples",
        )

    try:
        graph = genome.to_vision_graph()
        # Share per-thread ONNX Net cache to avoid re-reading weights from disk
        graph._onnx_cache = _get_thread_onnx_cache()
        has_classifier = any(
            n.op in ("onnx_classifier", "smiley_algo", "cognitive_rings") for n in graph.nodes.values()
        )
        use_end_to_end = (genome.target_mode == "end_to_end") and has_classifier

        tr_tp = tr_fp = tr_fn = 0
        va_tp = va_fp = va_fn = 0
        ious: list[float] = []
        ms_list: list[float] = []

        for s in samples:
            # Clear temporal vote history between independent benchmark samples
            for node in graph.nodes.values():
                if hasattr(node, "_vote_hist"):
                    node._vote_hist.clear()

            t0 = time.perf_counter()
            graph.evaluate(s.bgr, collect_previews=False, collect_roi_crops=True)
            ms_list.append((time.perf_counter() - t0) * 1000.0)

            rois = graph.last_rois
            best_iou = 0.0
            if s.gt_bbox is not None and rois:
                for r in rois:
                    rb = r.get("bbox")
                    if rb is not None:
                        best_iou = max(best_iou, _bbox_iou(rb, s.gt_bbox))
            if s.gt_bbox is not None:
                ious.append(best_iou)

            tp_inc = fp_inc = fn_inc = 0
            if use_end_to_end:
                pred = _extract_graph_pred_label(graph)
                gt_l = s.gt_label.lower()
                if gt_l == "negative":
                    if pred is not None:
                        fp_inc = 1
                else:
                    match = (pred == gt_l) or (gt_l.startswith("cognitive") and pred == "cognitive")
                    if match:
                        tp_inc = 1
                    else:
                        fn_inc = 1
                        if pred is not None:
                            fp_inc = 1
            else:
                if s.gt_bbox is not None:
                    if best_iou >= cfg.iou_threshold:
                        tp_inc = 1
                        if len(rois) > 2:
                            fp_inc = 1  # discourage spamming many false ROIs
                    else:
                        fn_inc = 1
                        if len(rois) > 0:
                            fp_inc = 1
                else:
                    if len(rois) > 0:
                        fp_inc = 1

            if s.is_holdout:
                va_tp += tp_inc
                va_fp += fp_inc
                va_fn += fn_inc
            else:
                tr_tp += tp_inc
                tr_fp += fp_inc
                tr_fn += fn_inc

        train_f1 = _compute_f1(tr_tp, tr_fp, tr_fn)
        has_val = any(s.is_holdout for s in samples)
        val_f1 = _compute_f1(va_tp, va_fp, va_fn) if has_val else train_f1
        mean_iou = float(sum(ious) / max(1, len(ious))) if ious else 0.0
        avg_ms = float(sum(ms_list) / max(1, len(ms_list)))

        fitness = train_f1 - cfg.latency_weight * avg_ms - cfg.complexity_weight * active_nodes
        # Gentle IoU shaping when F1 is still 0 so early random genomes have gradient toward GT
        if not use_end_to_end and train_f1 == 0.0 and mean_iou > 0.0:
            fitness += 0.15 * mean_iou

        return IndividualResult(
            genome=genome,
            fitness=round(fitness, 5),
            train_f1=round(train_f1, 4),
            val_f1=round(val_f1, 4),
            mean_iou=round(mean_iou, 4),
            avg_ms=round(avg_ms, 3),
            active_nodes=active_nodes,
            tp=tr_tp + va_tp,
            fp=tr_fp + va_fp,
            fn=tr_fn + va_fn,
        )
    except Exception as exc:
        return IndividualResult(
            genome=genome,
            fitness=-1.0,
            train_f1=0.0,
            val_f1=0.0,
            mean_iou=0.0,
            avg_ms=0.0,
            active_nodes=active_nodes,
            error=str(exc)[:80],
        )


def render_champion_preview(genome: CGPGenome, sample: BenchmarkSample) -> tuple[np.ndarray, str]:
    """Render GT bbox (green), predicted ROIs (cyan), and detection/IoU overlay onto sample.bgr."""
    vis = ensure_bgr(sample.bgr).copy()
    graph = genome.to_vision_graph()
    graph._onnx_cache = _get_thread_onnx_cache()
    t0 = time.perf_counter()
    graph.evaluate(sample.bgr, collect_previews=False, collect_roi_crops=True)
    eval_ms = (time.perf_counter() - t0) * 1000.0

    best_iou = 0.0
    if sample.gt_bbox is not None:
        gx0, gy0, gx1, gy1 = sample.gt_bbox
        cv2.rectangle(vis, (gx0, gy0), (gx1, gy1), (50, 235, 80), 2)
        cv2.putText(
            vis,
            f"GT:{sample.gt_label}",
            (gx0, max(14, gy0 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (50, 235, 80),
            1,
            cv2.LINE_AA,
        )

    for r in graph.last_rois:
        rb = r.get("bbox")
        if rb is None:
            continue
        rx0, ry0, rx1, ry1 = rb
        cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), (240, 220, 40), 2)
        if sample.gt_bbox is not None:
            best_iou = max(best_iou, _bbox_iou(rb, sample.gt_bbox))

    pred_lbl = _extract_graph_pred_label(graph)
    det_str = pred_lbl if pred_lbl else (f"ROI({len(graph.last_rois)})" if graph.last_rois else "none")
    summary = f"Pred: {det_str} | GT: {sample.gt_label} | IoU: {best_iou:.2f} | {eval_ms:.1f}ms"

    cv2.rectangle(vis, (0, 0), (vis.shape[1], 22), (18, 20, 24), -1)
    cv2.putText(vis, summary, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 245), 1, cv2.LINE_AA)
    return vis, summary


# ---------------------------------------------------------------------------
# Pareto Front & Background Async Evolution Session
# ---------------------------------------------------------------------------


def _compute_pareto_front(results: list[IndividualResult]) -> list[IndividualResult]:
    """Return non-dominated individuals maximizing val_f1/train_f1 and minimizing latency & nodes."""
    valid = [r for r in results if r.fitness > -0.9]
    front: list[IndividualResult] = []
    for cand in valid:
        c_f1 = cand.val_f1
        dominated = False
        for other in valid:
            if other is cand:
                continue
            o_f1 = other.val_f1
            better_or_eq = (
                o_f1 >= c_f1
                and other.avg_ms <= cand.avg_ms
                and other.active_nodes <= cand.active_nodes
            )
            strictly_better = (
                o_f1 > c_f1
                or other.avg_ms < cand.avg_ms
                or other.active_nodes < cand.active_nodes
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(cand)
    front.sort(key=lambda r: (-r.val_f1, r.avg_ms, r.active_nodes))
    return front[:12]


@dataclass
class EvolverSnapshot:
    """Thread-safe snapshot of ``GeneticEvolverSession`` state for UI polling."""

    generation: int
    running: bool
    paused: bool
    history: list[GenerationStats]
    champion: IndividualResult | None
    pareto_front: list[IndividualResult]
    evals_per_sec: float
    status_text: str


class GeneticEvolverSession:
    """Background daemon-thread Typed CGP evolver with parallel population evaluation."""

    def __init__(
        self,
        samples: list[BenchmarkSample],
        cfg: GeneticConfig | None = None,
        seed_graph: VisionGraph | None = None,
    ) -> None:
        self.samples: list[BenchmarkSample] = list(samples)
        self.cfg: GeneticConfig = cfg or GeneticConfig()
        self._seed_graph: VisionGraph | None = seed_graph

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._pause_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._generation: int = 0
        self._running: bool = False
        self._history: list[GenerationStats] = []
        self._champion: IndividualResult | None = None
        self._pareto_front: list[IndividualResult] = []
        self._evals_per_sec: float = 0.0
        self._status_text: str = "Idle"
        self._burst_gens_left: int = 0
        self._burst_mult: float = 2.5

    def start(self, seed_graph: VisionGraph | None = None) -> None:
        """Start background evolution thread (no-op if already running)."""
        with self._lock:
            if self._running:
                return
            if seed_graph is not None:
                self._seed_graph = seed_graph
            self._stop_evt.clear()
            self._pause_evt.clear()
            self._running = True
            self._generation = 0
            self._history.clear()
            self._champion = None
            self._pareto_front.clear()
            self._evals_per_sec = 0.0
            self._status_text = "Initializing population..."
            self._thread = threading.Thread(target=self._run_loop, name="GeneticEvolver", daemon=True)
            self._thread.start()

    def pause(self) -> None:
        self._pause_evt.set()
        with self._lock:
            if self._running:
                self._status_text = f"Paused at gen {self._generation}"

    def resume(self) -> None:
        self._pause_evt.clear()
        with self._lock:
            if self._running:
                self._status_text = f"Running gen {self._generation}"

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_evt.set()
        self._pause_evt.clear()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=timeout)
        with self._lock:
            self._running = False
            self._status_text = f"Stopped at gen {self._generation}"

    def trigger_mutation_burst(self, multiplier: float = 2.5, generations: int = 3) -> None:
        """Temporarily boost mutation rate for ``generations`` generations to escape local optima."""
        with self._lock:
            self._burst_mult = max(1.2, float(multiplier))
            self._burst_gens_left = max(1, int(generations))
            self._status_text = f"Mutation burst ({self._burst_mult:.1f}x) active"

    def snapshot(self) -> EvolverSnapshot:
        """Return a thread-safe snapshot of current evolution state."""
        with self._lock:
            return EvolverSnapshot(
                generation=self._generation,
                running=self._running,
                paused=self._pause_evt.is_set(),
                history=list(self._history),
                champion=self._champion,
                pareto_front=list(self._pareto_front),
                evals_per_sec=self._evals_per_sec,
                status_text=self._status_text,
            )

    def _init_population(self, rng: random.Random) -> list[CGPGenome]:
        pop_size = max(4, int(self.cfg.population_size))
        pop: list[CGPGenome] = []
        if self._seed_graph is not None:
            seed_genome = genome_from_vision_graph(
                self._seed_graph,
                num_nodes=self.cfg.num_nodes,
                target_mode=self.cfg.target_mode,
                classifier_op=self.cfg.classifier_op,
                onnx_path=self.cfg.onnx_path,
                seed=self.cfg.seed,
            )
            pop.append(seed_genome)
            # Add slightly mutated variants of the seed for local exploration
            for _ in range(min(3, pop_size - 1)):
                pop.append(seed_genome.mutate(rng, rate=max(0.12, self.cfg.mutation_rate)))

        while len(pop) < pop_size:
            pop.append(
                CGPGenome.random(
                    rng,
                    num_nodes=self.cfg.num_nodes,
                    target_mode=self.cfg.target_mode,
                    classifier_op=self.cfg.classifier_op,
                    onnx_path=self.cfg.onnx_path,
                )
            )
        return pop

    def _tournament_select(self, ranked: list[IndividualResult], rng: random.Random) -> CGPGenome:
        k = max(2, min(len(ranked), int(self.cfg.tournament_k)))
        contenders = rng.sample(ranked, k)
        return max(contenders, key=lambda r: r.fitness).genome

    def _next_generation(self, ranked: list[IndividualResult], rng: random.Random, mut_rate: float) -> list[CGPGenome]:
        pop_size = max(4, int(self.cfg.population_size))
        elites = max(1, min(pop_size // 2, int(self.cfg.elite_count)))
        next_pop: list[CGPGenome] = [r.genome.clone() for r in ranked[:elites]]

        # Inject 1 fresh random immigrant per generation for diversity
        if len(next_pop) < pop_size:
            next_pop.append(
                CGPGenome.random(
                    rng,
                    num_nodes=self.cfg.num_nodes,
                    target_mode=self.cfg.target_mode,
                    classifier_op=self.cfg.classifier_op,
                    onnx_path=self.cfg.onnx_path,
                )
            )

        while len(next_pop) < pop_size:
            p1 = self._tournament_select(ranked, rng)
            if rng.random() < self.cfg.crossover_rate:
                p2 = self._tournament_select(ranked, rng)
                child = CGPGenome.crossover(p1, p2, rng).mutate(rng, rate=mut_rate)
            else:
                child = p1.mutate(rng, rate=mut_rate)
            next_pop.append(child)
        return next_pop

    def _run_loop(self) -> None:
        rng = random.Random(int(self.cfg.seed))
        population = self._init_population(rng)
        workers = max(1, int(self.cfg.workers))
        max_gens = int(self.cfg.max_generations)

        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while not self._stop_evt.is_set():
                    if self._pause_evt.is_set():
                        time.sleep(0.05)
                        continue

                    t0 = time.perf_counter()
                    futures = [pool.submit(evaluate_genome, g, self.samples, self.cfg) for g in population]
                    results = [f.result() for f in futures]
                    elapsed = max(1e-4, time.perf_counter() - t0)
                    evals_ps = len(results) / elapsed

                    results.sort(key=lambda r: r.fitness, reverse=True)
                    best = results[0]
                    mean_fit = float(sum(r.fitness for r in results) / max(1, len(results)))

                    with self._lock:
                        self._generation += 1
                        gen = self._generation
                        if self._champion is None or best.fitness > self._champion.fitness:
                            self._champion = best
                        # Merge current front with historical champion for a clean Pareto archive
                        archive = list(self._pareto_front) + results[: min(8, len(results))]
                        if self._champion is not None:
                            archive.append(self._champion)
                        self._pareto_front = _compute_pareto_front(archive)
                        self._evals_per_sec = round(evals_ps, 2)
                        self._history.append(
                            GenerationStats(
                                generation=gen,
                                best_fitness=best.fitness,
                                mean_fitness=round(mean_fit, 5),
                                best_train_f1=best.train_f1,
                                best_val_f1=best.val_f1,
                                best_mean_iou=best.mean_iou,
                                best_avg_ms=best.avg_ms,
                                best_active_nodes=best.active_nodes,
                                evals_per_sec=self._evals_per_sec,
                            )
                        )
                        if self._burst_gens_left > 0:
                            eff_mut = min(0.85, self.cfg.mutation_rate * self._burst_mult)
                            self._burst_gens_left -= 1
                            burst_tag = " [BURST]"
                        else:
                            eff_mut = self.cfg.mutation_rate
                            burst_tag = ""
                        self._status_text = (
                            f"Gen {gen}{burst_tag} | Best Fit={self._champion.fitness:.3f} "
                            f"F1={self._champion.train_f1:.2f}/{self._champion.val_f1:.2f} "
                            f"({self._champion.avg_ms:.1f}ms, {self._champion.active_nodes} nodes)"
                        )

                    if max_gens > 0 and gen >= max_gens:
                        break
                    population = self._next_generation(results, rng, eff_mut)
        except Exception as exc:
            with self._lock:
                self._status_text = f"Error: {str(exc)[:80]}"
        finally:
            with self._lock:
                self._running = False
                if not self._status_text.startswith("Error:") and not self._status_text.startswith("Stopped"):
                    self._status_text = f"Done ({self._generation} gens) | " + self._status_text


__all__ = [
    "IMAGE_OPS",
    "MASK_GEN_OPS",
    "CONTOUR_GEN_OPS",
    "CONTOUR_FILTER_OPS",
    "PARAM_SPECS",
    "CGPNodeGene",
    "CGPGenome",
    "genome_from_vision_graph",
    "BenchmarkSample",
    "build_synthetic_benchmark_pack",
    "build_3d_benchmark_pack",
    "build_cached_maze_benchmark",
    "GeneticConfig",
    "IndividualResult",
    "GenerationStats",
    "EvolverSnapshot",
    "evaluate_genome",
    "render_champion_preview",
    "GeneticEvolverSession",
]
