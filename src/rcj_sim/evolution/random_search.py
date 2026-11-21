"""Minimal reference EvolutionBackend: Pure Random Search (template for custom backends)."""

from __future__ import annotations

import random

from ..vision.graph import VisionGraph
from .cgp_backend import StagedROIGenome, compute_pareto_front
from .contracts import Candidate, EvalMetrics, EvolutionBackend, EvolutionConfig, GenerationReport


class RandomSearchBackend(EvolutionBackend):
    """Lightweight 50-line reference backend showing how to plug in any custom optimizer."""

    name = "random_baseline"
    display_name = "Random Search (Baseline)"
    description = "Samples independent staged ROI CGP pipelines each generation for benchmarking."

    def __init__(self) -> None:
        self._cfg = EvolutionConfig()
        self._rng = random.Random(42)
        self._gen = 0
        self._next_id = 1
        self._best: Candidate | None = None
        self._archive: list[Candidate] = []
        self._last_pop: list[Candidate] = []

    def initialize(
        self,
        cfg: EvolutionConfig,
        seed_graph: VisionGraph | None = None,
    ) -> None:
        self._cfg = cfg
        self._rng = random.Random(cfg.seed)
        self._gen = 0
        self._next_id = 1
        self._best = None
        self._archive = []
        self._last_pop = []

    def ask(self) -> list[Candidate]:
        out: list[Candidate] = []
        for _ in range(max(2, self._cfg.population_size)):
            genome = StagedROIGenome.random(
                self._rng,
                num_nodes=self._cfg.num_nodes,
                target_mode=self._cfg.target_mode,
                classifier_op=self._cfg.classifier_op,
                onnx_path=self._cfg.onnx_path,
            )
            cid = self._next_id
            self._next_id += 1
            out.append(
                Candidate(
                    candidate_id=cid,
                    payload=genome,
                    graph=genome.to_vision_graph(),
                    active_ops=genome.active_ops(),
                )
            )
        return out

    def tell(
        self,
        candidates: list[Candidate],
        metrics: list[EvalMetrics],
        elapsed_s: float,
    ) -> GenerationReport:
        self._gen += 1
        for c, m in zip(candidates, metrics):
            c.metrics = m
            if self._best is None or (self._best.metrics is not None and m.fitness > self._best.metrics.fitness):
                self._best = c
        self._last_pop = list(candidates)
        self._archive = compute_pareto_front(self._archive + candidates)

        fits = [m.fitness for m in metrics]
        f1s = [m.train_f1 for m in metrics]
        best_c = self._best or candidates[0]
        bm = best_c.metrics or metrics[0]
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
            mutation_rate=1.0,
            pareto_size=len(self._archive),
            elapsed_s=elapsed_s,
        )

    def champion(self) -> Candidate | None:
        return self._best

    def pareto_front(self) -> list[Candidate]:
        return list(self._archive)

    def current_population(self) -> list[Candidate]:
        return list(self._last_pop)
