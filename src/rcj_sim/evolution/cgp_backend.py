"""Staged Typed ROI CGP + NSGA-II Multi-Objective Evolution Backend (zero UI imports).

Key algorithmic upgrades over flat random CGP:
  1. Staged Typed ROI DAG (Preprocess -> Segment/Mask -> Optional Dual-Branch Fusion
     -> Morph/Refine -> Contours -> Ellipse/Symmetry ROI) guarantees every random
     individual produces a meaningful binary mask for ``find_contours``.
  2. NSGA-II non-dominated sorting + crowding distance selection preserves diversity
     across the (ROI Quality, -Latency, -Nodes) Pareto front.
  3. Adaptive mutation rate automatically heats up on stagnation and cools on progress.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import random
from typing import Any

from ..vision.genetic_evolver import (
    PARAM_SPECS,
    _enforce_paired_bounds,
    _mutate_params,
    _random_params,
)
from ..vision.graph import VisionGraph
from ..vision.nodes import NODE_REGISTRY
from .contracts import Candidate, EvalMetrics, EvolutionBackend, EvolutionConfig, GenerationReport

# Typed stage operator pools (filtered dynamically against NODE_REGISTRY)
_PREPROCESS_CANDIDATES = (
    "grayscale",
    "clahe",
    "blur",
    "sharpen",
    "normalize",
    "gamma",
    "hist_eq",
    "invert",
    "channel_split",
    "color_convert",
)
_SEGMENT_CANDIDATES = (
    "adaptive_thresh",
    "threshold",
    "hsv_range",
    "lab_range",
    "canny",
    "sobel_laplacian",
)
_REFINE_CANDIDATES = (
    "morphology",
    "fill_holes",
    "blob_filter",
    "not_gate",
)
_FUSION_CANDIDATES = ("or_gate", "and_gate")

PREPROCESS_OPS: list[str] = [op for op in _PREPROCESS_CANDIDATES if op in NODE_REGISTRY]
SEGMENT_OPS: list[str] = [op for op in _SEGMENT_CANDIDATES if op in NODE_REGISTRY]
REFINE_OPS: list[str] = [op for op in _REFINE_CANDIDATES if op in NODE_REGISTRY]
FUSION_OPS: list[str] = [op for op in _FUSION_CANDIDATES if op in NODE_REGISTRY]


@dataclass
class StageGene:
    op: str
    in_idx: int
    params: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> StageGene:
        return StageGene(op=self.op, in_idx=int(self.in_idx), params=copy.deepcopy(self.params))


@dataclass
class StagedROIGenome:
    """Staged Typed CGP Genome for ROI discovery and End-to-End victim detection."""

    prep_genes: list[StageGene]           # Stage 1: image -> image (0 = source, 1..i = prev prep)
    seg_genes: list[StageGene]            # Stage 2: prep/source -> binary mask
    use_dual_fusion: bool = False         # Optional: fuse two seg branches via or_gate/and_gate
    fusion_op: str = "or_gate"
    seg_primary_idx: int = 0              # Index into seg_genes
    seg_secondary_idx: int = 0            # Second index into seg_genes (when use_dual_fusion=True)
    refine_genes: list[StageGene] = field(default_factory=list)  # Stage 3: mask -> mask
    refine_out_idx: int = 0               # 0 = mask_in, 1..len(refine_genes) = refine gene
    contour_params: dict[str, Any] = field(default_factory=dict)
    use_convex_hull: bool = False
    roi_filter_op: str = "ellipse_filter"
    roi_params: dict[str, Any] = field(default_factory=dict)
    target_mode: str = "roi_finder"
    classifier_op: str = "onnx_classifier"
    classifier_params: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> StagedROIGenome:
        return StagedROIGenome(
            prep_genes=[g.clone() for g in self.prep_genes],
            seg_genes=[g.clone() for g in self.seg_genes],
            use_dual_fusion=bool(self.use_dual_fusion),
            fusion_op=str(self.fusion_op),
            seg_primary_idx=int(self.seg_primary_idx),
            seg_secondary_idx=int(self.seg_secondary_idx),
            refine_genes=[g.clone() for g in self.refine_genes],
            refine_out_idx=int(self.refine_out_idx),
            contour_params=copy.deepcopy(self.contour_params),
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
        *,
        num_nodes: int = 12,
        target_mode: str = "roi_finder",
        classifier_op: str = "onnx_classifier",
        onnx_path: str = "models/smiley_32x32.onnx",
    ) -> StagedROIGenome:
        n_prep = max(2, num_nodes // 2)
        n_seg = max(2, num_nodes // 4)
        n_ref = max(2, num_nodes - n_prep - n_seg)

        prep_pool = PREPROCESS_OPS or ["grayscale", "blur", "clahe"]
        seg_pool = SEGMENT_OPS or ["adaptive_thresh", "threshold", "canny"]
        ref_pool = REFINE_OPS or ["morphology"]

        prep_genes = [
            StageGene(op=rng.choice(prep_pool), in_idx=rng.randint(0, i), params=_random_params(op_c, rng))
            for i in range(n_prep)
            for op_c in [rng.choice(prep_pool)]
        ]
        # Fix op/params match cleanly
        prep_genes = []
        for i in range(n_prep):
            op = rng.choice(prep_pool)
            prep_genes.append(StageGene(op=op, in_idx=rng.randint(0, i), params=_random_params(op, rng)))

        seg_genes: list[StageGene] = []
        for _ in range(n_seg):
            op = rng.choice(seg_pool)
            seg_genes.append(StageGene(op=op, in_idx=rng.randint(0, n_prep), params=_random_params(op, rng)))

        refine_genes: list[StageGene] = []
        for i in range(n_ref):
            op = rng.choice(ref_pool)
            refine_genes.append(StageGene(op=op, in_idx=rng.randint(0, i), params=_random_params(op, rng)))

        roi_op = rng.choice(["ellipse_filter", "symmetry_score"]) if "symmetry_score" in NODE_REGISTRY else "ellipse_filter"
        clf_params = _random_params(classifier_op, rng) if classifier_op in NODE_REGISTRY else {}
        if classifier_op == "onnx_classifier":
            clf_params["model_path"] = onnx_path
            clf_params["temporal_votes"] = 1
        elif classifier_op == "cognitive_rings":
            clf_params["only_when_cognitive"] = False

        return cls(
            prep_genes=prep_genes,
            seg_genes=seg_genes,
            use_dual_fusion=(n_seg >= 2 and bool(FUSION_OPS) and rng.random() < 0.30),
            fusion_op=rng.choice(FUSION_OPS) if FUSION_OPS else "or_gate",
            seg_primary_idx=rng.randrange(n_seg),
            seg_secondary_idx=rng.randrange(n_seg),
            refine_genes=refine_genes,
            refine_out_idx=rng.randint(0, n_ref),
            contour_params=_random_params("find_contours", rng),
            use_convex_hull=(rng.random() < 0.20),
            roi_filter_op=roi_op,
            roi_params=_random_params(roi_op, rng),
            target_mode=target_mode,
            classifier_op=classifier_op,
            classifier_params=clf_params,
        )

    def _trace_active(self) -> tuple[list[int], list[int], list[int]]:
        """Trace active (prep_indices, seg_indices, refine_indices) reaching the ROI head."""
        active_ref: set[int] = set()
        if self.refine_out_idx > 0 and self.refine_genes:
            stack = [min(len(self.refine_genes) - 1, self.refine_out_idx - 1)]
            while stack:
                idx = stack.pop()
                if idx in active_ref:
                    continue
                active_ref.add(idx)
                inp = self.refine_genes[idx].in_idx
                if inp > 0:
                    stack.append(min(idx - 1, inp - 1))

        seg_ids = [max(0, min(len(self.seg_genes) - 1, self.seg_primary_idx))]
        if self.use_dual_fusion and len(self.seg_genes) >= 2:
            s2 = max(0, min(len(self.seg_genes) - 1, self.seg_secondary_idx))
            if s2 != seg_ids[0]:
                seg_ids.append(s2)

        active_prep: set[int] = set()
        p_stack: list[int] = []
        for s_idx in seg_ids:
            inp = self.seg_genes[s_idx].in_idx
            if inp > 0 and self.prep_genes:
                p_stack.append(min(len(self.prep_genes) - 1, inp - 1))
        while p_stack:
            idx = p_stack.pop()
            if idx in active_prep:
                continue
            active_prep.add(idx)
            inp = self.prep_genes[idx].in_idx
            if inp > 0:
                p_stack.append(min(idx - 1, inp - 1))

        return sorted(active_prep), sorted(seg_ids), sorted(active_ref)

    def active_ops(self) -> list[str]:
        a_prep, a_seg, a_ref = self._trace_active()
        ops = [self.prep_genes[i].op for i in a_prep]
        ops.extend(self.seg_genes[i].op for i in a_seg)
        if self.use_dual_fusion and len(a_seg) >= 2:
            ops.append(self.fusion_op)
        ops.extend(self.refine_genes[i].op for i in a_ref)
        ops.append("find_contours")
        if self.use_convex_hull:
            ops.append("convex_hull")
        ops.append(self.roi_filter_op)
        if self.target_mode == "end_to_end":
            ops.append(self.classifier_op)
        return ops

    def to_vision_graph(self) -> VisionGraph:
        """Compile only the active staged DAG into a clean left-to-right ``VisionGraph``."""
        g = VisionGraph()
        step_x = 240.0
        col = 0
        src = g.add_node("source", (20.0, 140.0))
        col += 1

        a_prep, a_seg, a_ref = self._trace_active()

        # Stage 1: Preprocess
        prep_nodes: dict[int, Any] = {}
        for idx in a_prep:
            gene = self.prep_genes[idx]
            nd = g.add_node(gene.op, (20.0 + col * step_x, 140.0))
            nd.params.update(copy.deepcopy(gene.params))
            src_nd = src if gene.in_idx == 0 else prep_nodes.get(gene.in_idx - 1, src)
            g.add_link(src_nd.outputs[0].id, nd.inputs[0].id)
            prep_nodes[idx] = nd
            col += 1

        # Stage 2: Segmentation (+ optional dual-branch fusion)
        seg_nodes: dict[int, Any] = {}
        for row_i, s_idx in enumerate(a_seg):
            gene = self.seg_genes[s_idx]
            nd = g.add_node(gene.op, (20.0 + col * step_x, 90.0 + row_i * 150.0))
            nd.params.update(copy.deepcopy(gene.params))
            src_nd = src if gene.in_idx == 0 else prep_nodes.get(gene.in_idx - 1, src)
            g.add_link(src_nd.outputs[0].id, nd.inputs[0].id)
            seg_nodes[s_idx] = nd
        col += 1

        if self.use_dual_fusion and len(a_seg) >= 2 and self.fusion_op in NODE_REGISTRY:
            fuse_nd = g.add_node(self.fusion_op, (20.0 + col * step_x, 140.0))
            g.add_link(seg_nodes[a_seg[0]].outputs[0].id, fuse_nd.inputs[0].id)
            g.add_link(seg_nodes[a_seg[1]].outputs[0].id, fuse_nd.inputs[1].id)
            mask_nd = fuse_nd
            col += 1
        else:
            mask_nd = seg_nodes[a_seg[0]]

        # Stage 3: Mask Refine
        ref_nodes: dict[int, Any] = {}
        for r_idx in a_ref:
            gene = self.refine_genes[r_idx]
            nd = g.add_node(gene.op, (20.0 + col * step_x, 140.0))
            nd.params.update(copy.deepcopy(gene.params))
            src_nd = mask_nd if gene.in_idx == 0 else ref_nodes.get(gene.in_idx - 1, mask_nd)
            g.add_link(src_nd.outputs[0].id, nd.inputs[0].id)
            ref_nodes[r_idx] = nd
            col += 1
        final_mask = ref_nodes[a_ref[-1]] if a_ref else mask_nd

        # Stage 4: Contours + Optional Convex Hull + Ellipse/Symmetry ROI Filter
        fc_nd = g.add_node("find_contours", (20.0 + col * step_x, 140.0))
        fc_nd.params.update(copy.deepcopy(self.contour_params))
        g.add_link(final_mask.outputs[0].id, fc_nd.inputs[0].id)
        contours_nd = fc_nd
        col += 1

        if self.use_convex_hull and "convex_hull" in NODE_REGISTRY:
            hull_nd = g.add_node("convex_hull", (20.0 + col * step_x, 140.0))
            g.add_link(contours_nd.outputs[0].id, hull_nd.inputs[0].id)
            contours_nd = hull_nd
            col += 1

        roi_op = self.roi_filter_op if self.roi_filter_op in NODE_REGISTRY else "ellipse_filter"
        roi_nd = g.add_node(roi_op, (20.0 + col * step_x, 140.0))
        roi_nd.params.update(copy.deepcopy(self.roi_params))
        g.add_link(contours_nd.outputs[0].id, roi_nd.inputs[0].id)
        if len(roi_nd.inputs) >= 2:
            g.add_link(src.outputs[0].id, roi_nd.inputs[1].id)
        col += 1

        # Optional End-to-End Classifier Tail
        tail_img_nd = roi_nd
        if self.target_mode == "end_to_end" and self.classifier_op in NODE_REGISTRY:
            clf_nd = g.add_node(self.classifier_op, (20.0 + col * step_x, 140.0))
            clf_nd.params.update(copy.deepcopy(self.classifier_params))
            if self.classifier_op == "onnx_classifier":
                g.add_link(src.outputs[0].id, clf_nd.inputs[0].id)
                if len(clf_nd.inputs) >= 2 and len(roi_nd.outputs) >= 2:
                    g.add_link(roi_nd.outputs[1].id, clf_nd.inputs[1].id)
            elif self.classifier_op == "cognitive_rings":
                g.add_link(src.outputs[0].id, clf_nd.inputs[0].id)
                if len(clf_nd.inputs) >= 2 and len(roi_nd.outputs) >= 2:
                    g.add_link(roi_nd.outputs[1].id, clf_nd.inputs[1].id)
            else:
                g.add_link(roi_nd.outputs[0].id, clf_nd.inputs[0].id)
            tail_img_nd = clf_nd
            col += 1

        out_nd = g.add_node("output", (20.0 + col * step_x, 140.0))
        g.add_link(tail_img_nd.outputs[0].id, out_nd.inputs[0].id)
        g.needs_pos_init = True
        return g

    def mutate(self, rng: random.Random, rate: float = 0.22) -> StagedROIGenome:
        child = self.clone()
        r = max(0.03, min(0.90, float(rate)))

        for i, g in enumerate(child.prep_genes):
            if rng.random() < r * 0.40 and PREPROCESS_OPS:
                g.op = rng.choice(PREPROCESS_OPS)
                g.in_idx = rng.randint(0, i)
                g.params = _random_params(g.op, rng)
            else:
                if rng.random() < r * 0.55:
                    g.in_idx = rng.randint(0, i)
                g.params = _mutate_params(g.op, g.params, rng, r)

        n_prep = len(child.prep_genes)
        for g in child.seg_genes:
            if rng.random() < r * 0.40 and SEGMENT_OPS:
                g.op = rng.choice(SEGMENT_OPS)
                g.in_idx = rng.randint(0, n_prep)
                g.params = _random_params(g.op, rng)
            else:
                if rng.random() < r * 0.55:
                    g.in_idx = rng.randint(0, n_prep)
                g.params = _mutate_params(g.op, g.params, rng, r)

        if len(child.seg_genes) >= 2 and rng.random() < r * 0.30:
            child.use_dual_fusion = not child.use_dual_fusion
        if FUSION_OPS and rng.random() < r * 0.25:
            child.fusion_op = rng.choice(FUSION_OPS)
        if child.seg_genes and rng.random() < r * 0.45:
            child.seg_primary_idx = rng.randrange(len(child.seg_genes))
        if child.seg_genes and rng.random() < r * 0.45:
            child.seg_secondary_idx = rng.randrange(len(child.seg_genes))

        for i, g in enumerate(child.refine_genes):
            if rng.random() < r * 0.35 and REFINE_OPS:
                g.op = rng.choice(REFINE_OPS)
                g.in_idx = rng.randint(0, i)
                g.params = _random_params(g.op, rng)
            else:
                if rng.random() < r * 0.50:
                    g.in_idx = rng.randint(0, i)
                g.params = _mutate_params(g.op, g.params, rng, r)
        if rng.random() < r * 0.45:
            child.refine_out_idx = rng.randint(0, len(child.refine_genes))

        child.contour_params = _mutate_params("find_contours", child.contour_params, rng, r)
        if rng.random() < r * 0.20:
            child.use_convex_hull = not child.use_convex_hull
        if rng.random() < r * 0.18 and "symmetry_score" in NODE_REGISTRY:
            child.roi_filter_op = "symmetry_score" if child.roi_filter_op == "ellipse_filter" else "ellipse_filter"
            child.roi_params = _random_params(child.roi_filter_op, rng)
        else:
            child.roi_params = _mutate_params(child.roi_filter_op, child.roi_params, rng, r)

        if child.target_mode == "end_to_end":
            child.classifier_params = _mutate_params(child.classifier_op, child.classifier_params, rng, r)
            if child.classifier_op == "onnx_classifier":
                child.classifier_params["temporal_votes"] = 1
            elif child.classifier_op == "cognitive_rings":
                child.classifier_params["only_when_cognitive"] = False
        return child

    @classmethod
    def crossover(cls, a: StagedROIGenome, b: StagedROIGenome, rng: random.Random) -> StagedROIGenome:
        child = a.clone() if rng.random() < 0.5 else b.clone()
        # Stage-level uniform crossover (preserves functional blocks!)
        if rng.random() < 0.5:
            child.prep_genes = [g.clone() for g in b.prep_genes]
        if rng.random() < 0.5:
            child.seg_genes = [g.clone() for g in b.seg_genes]
            child.seg_primary_idx = min(len(child.seg_genes) - 1, b.seg_primary_idx)
            child.seg_secondary_idx = min(len(child.seg_genes) - 1, b.seg_secondary_idx)
            child.use_dual_fusion = b.use_dual_fusion
            child.fusion_op = b.fusion_op
        if rng.random() < 0.5:
            child.refine_genes = [g.clone() for g in b.refine_genes]
            child.refine_out_idx = min(len(child.refine_genes), b.refine_out_idx)
        if rng.random() < 0.5:
            child.roi_filter_op = b.roi_filter_op
            child.roi_params = copy.deepcopy(b.roi_params)
        # Re-clamp prep references in seg_genes
        n_prep = len(child.prep_genes)
        for sg in child.seg_genes:
            sg.in_idx = max(0, min(n_prep, sg.in_idx))
        return child


# ---------------------------------------------------------------------------
# NSGA-II Multi-Objective Sorting & Crowding Distance
# ---------------------------------------------------------------------------

def _dominates(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def compute_pareto_front(candidates: list[Candidate]) -> list[Candidate]:
    valid = [c for c in candidates if c.metrics is not None and c.metrics.error is None]
    if not valid:
        return []
    front: list[Candidate] = []
    seen_sigs: set[tuple[tuple[str, ...], float]] = set()
    for c in valid:
        assert c.metrics is not None
        obj_c = c.metrics.objectives
        if any(_dominates(o.metrics.objectives, obj_c) for o in valid if o is not c and o.metrics is not None):
            continue
        sig = (tuple(c.active_ops), round(c.metrics.train_f1, 3))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        front.append(c)
    front.sort(key=lambda c: c.metrics.train_f1 if c.metrics else 0.0, reverse=True)
    return front[:32]


def _nsga2_rank_and_select(pool: list[Candidate], k: int) -> list[Candidate]:
    """Select top-k candidates using NSGA-II non-dominated fronts + crowding distance."""
    valid = [c for c in pool if c.metrics is not None]
    if len(valid) <= k:
        return list(valid)

    objs = [c.metrics.objectives for c in valid]  # type: ignore[union-attr]
    n = len(valid)
    dom_sets: list[list[int]] = [[] for _ in range(n)]
    dom_counts = [0] * n
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(objs[p], objs[q]):
                dom_sets[p].append(q)
            elif _dominates(objs[q], objs[p]):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            fronts[0].append(p)

    fi = 0
    while fi < len(fronts) and fronts[fi]:
        nxt: list[int] = []
        for p in fronts[fi]:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    nxt.append(q)
        if nxt:
            fronts.append(nxt)
        fi += 1

    selected: list[Candidate] = []
    for front in fronts:
        if len(selected) + len(front) <= k:
            selected.extend(valid[i] for i in front)
        else:
            # Crowding distance on the boundary front
            crowd = {i: 0.0 for i in front}
            for m_idx in range(3):
                front_sorted = sorted(front, key=lambda idx: objs[idx][m_idx])
                crowd[front_sorted[0]] = math.inf
                crowd[front_sorted[-1]] = math.inf
                lo = objs[front_sorted[0]][m_idx]
                hi = objs[front_sorted[-1]][m_idx]
                span = hi - lo
                if span > 1e-9:
                    for pos in range(1, len(front_sorted) - 1):
                        prev_v = objs[front_sorted[pos - 1]][m_idx]
                        next_v = objs[front_sorted[pos + 1]][m_idx]
                        crowd[front_sorted[pos]] += (next_v - prev_v) / span
            need = k - len(selected)
            chosen = sorted(front, key=lambda idx: (crowd[idx], valid[idx].metrics.fitness if valid[idx].metrics else -1.0), reverse=True)[:need]
            selected.extend(valid[i] for i in chosen)
            break
    return selected


# ---------------------------------------------------------------------------
# Concrete EvolutionBackend: "cgp_nsga2"
# ---------------------------------------------------------------------------

class StagedCGPNSGA2Backend(EvolutionBackend):
    """Staged Typed ROI CGP with NSGA-II crowding selection & adaptive mutation."""

    name = "cgp_nsga2"
    display_name = "Staged ROI CGP + NSGA-II"
    description = (
        "Typed Preprocess->Segment->Morph->ROI Cartesian Genetic Programming with "
        "NSGA-II multi-objective crowding selection and adaptive mutation."
    )

    def __init__(self) -> None:
        self._cfg = EvolutionConfig()
        self._rng = random.Random(42)
        self._gen = 0
        self._next_id = 1
        self._pending: list[Candidate] = []
        self._parents: list[Candidate] = []
        self._last_pop: list[Candidate] = []
        self._best: Candidate | None = None
        self._pareto: list[Candidate] = []
        self._stagnant_gens = 0
        self._cur_mut_rate = 0.22
        self._burst_gens = 0
        self._burst_mult = 1.0

    def _make_candidate(self, genome: StagedROIGenome) -> Candidate:
        cid = self._next_id
        self._next_id += 1
        return Candidate(
            candidate_id=cid,
            payload=genome,
            graph=genome.to_vision_graph(),
            active_ops=genome.active_ops(),
        )

    def initialize(
        self,
        cfg: EvolutionConfig,
        seed_graph: VisionGraph | None = None,
    ) -> None:
        self._cfg = cfg
        self._rng = random.Random(cfg.seed)
        self._gen = 0
        self._next_id = 1
        self._parents = []
        self._last_pop = []
        self._best = None
        self._pareto = []
        self._stagnant_gens = 0
        self._cur_mut_rate = float(cfg.mutation_rate)
        self._burst_gens = 0
        self._burst_mult = 1.0

        self._pending = [
            self._make_candidate(
                StagedROIGenome.random(
                    self._rng,
                    num_nodes=cfg.num_nodes,
                    target_mode=cfg.target_mode,
                    classifier_op=cfg.classifier_op,
                    onnx_path=cfg.onnx_path,
                )
            )
            for _ in range(max(4, int(cfg.population_size)))
        ]

    def ask(self) -> list[Candidate]:
        return list(self._pending)

    def tell(
        self,
        candidates: list[Candidate],
        metrics: list[EvalMetrics],
        elapsed_s: float,
    ) -> GenerationReport:
        self._gen += 1
        prev_best_fit = self._best.metrics.fitness if (self._best and self._best.metrics) else -1e9

        for c, m in zip(candidates, metrics):
            c.metrics = m
            if self._best is None or (self._best.metrics is not None and m.fitness > self._best.metrics.fitness):
                self._best = c

        self._last_pop = list(candidates)
        combined = self._parents + candidates
        self._pareto = compute_pareto_front(self._pareto + candidates)

        # Adaptive mutation: heat up on stagnation, cool down on improvement
        cur_best_fit = self._best.metrics.fitness if (self._best and self._best.metrics) else -1e9
        if cur_best_fit > prev_best_fit + 1e-4:
            self._stagnant_gens = 0
            self._cur_mut_rate = max(self._cfg.mutation_rate, self._cur_mut_rate * 0.85)
        else:
            self._stagnant_gens += 1
            if self._stagnant_gens >= 3:
                self._cur_mut_rate = min(0.65, self._cur_mut_rate * 1.25)
                self._stagnant_gens = 0

        eff_mut = self._cur_mut_rate
        if self._burst_gens > 0:
            eff_mut = min(0.85, eff_mut * self._burst_mult)
            self._burst_gens -= 1

        # NSGA-II selection of survivor pool
        pop_n = max(4, int(self._cfg.population_size))
        self._parents = _nsga2_rank_and_select(combined, pop_n)

        # Build next generation: Elites + Offspring (NSGA-II parents + crossover/mutation) + 1 fresh immigrant
        elites_n = max(1, min(int(self._cfg.elite_count), len(self._parents)))
        by_fit = sorted(self._parents, key=lambda c: c.metrics.fitness if c.metrics else -1e9, reverse=True)
        next_gen: list[Candidate] = [self._make_candidate(c.payload.clone()) for c in by_fit[:elites_n]]

        # 1 fresh random immigrant per gen to prevent genetic collapse
        if len(next_gen) < pop_n:
            next_gen.append(
                self._make_candidate(
                    StagedROIGenome.random(
                        self._rng,
                        num_nodes=self._cfg.num_nodes,
                        target_mode=self._cfg.target_mode,
                        classifier_op=self._cfg.classifier_op,
                        onnx_path=self._cfg.onnx_path,
                    )
                )
            )

        while len(next_gen) < pop_n:
            p1 = self._rng.choice(self._parents)
            if self._rng.random() < self._cfg.crossover_rate and len(self._parents) >= 2:
                p2 = self._rng.choice(self._parents)
                child_g = StagedROIGenome.crossover(p1.payload, p2.payload, self._rng).mutate(self._rng, eff_mut)
            else:
                child_g = p1.payload.mutate(self._rng, eff_mut)
            next_gen.append(self._make_candidate(child_g))

        self._pending = next_gen

        fits = [m.fitness for m in metrics]
        f1s = [m.train_f1 for m in metrics]
        bm = (self._best.metrics if self._best and self._best.metrics else metrics[0])
        return GenerationReport(
            generation=self._gen,
            best_fitness=bm.fitness,
            mean_fitness=sum(fits) / max(1, len(fits)),
            best_f1=bm.train_f1,
            mean_f1=sum(f1s) / max(1, len(f1s)),
            best_val_f1=bm.val_f1,
            best_iou=bm.mean_iou,
            best_ms=bm.avg_ms,
            best_nodes=bm.active_nodes,
            mutation_rate=round(eff_mut, 3),
            pareto_size=len(self._pareto),
            elapsed_s=elapsed_s,
        )

    def champion(self) -> Candidate | None:
        return self._best

    def pareto_front(self) -> list[Candidate]:
        return list(self._pareto)

    def current_population(self) -> list[Candidate]:
        return list(self._last_pop)

    def trigger_mutation_burst(self, multiplier: float = 2.5, generations: int = 3) -> None:
        self._burst_mult = max(1.0, float(multiplier))
        self._burst_gens = max(1, int(generations))
