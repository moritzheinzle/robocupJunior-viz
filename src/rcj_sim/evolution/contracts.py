"""UI-free contracts & protocols for pluggable Vision Evolution Backends.

To replace or add a new optimization algorithm (CGP, NSGA-II, CMA-ES, Optuna,
PyGAD, RL, etc.), implement :class:`EvolutionBackend` (an Ask-Tell interface)
and register it via :func:`rcj_sim.evolution.register_backend`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..vision.graph import VisionGraph


@dataclass
class BenchmarkSample:
    """Single labeled benchmark frame for vision pipeline evaluation."""

    bgr: np.ndarray
    gt_bbox: tuple[int, int, int, int] | None  # (x1, y1, x2, y2) or None for negative
    gt_label: str  # "happy" | "sad" | "neutral" | "cognitive" | "negative"
    is_holdout: bool = False
    meta: str = ""


@dataclass
class EvalMetrics:
    """Standardized multi-objective evaluation outcome for one candidate."""

    fitness: float
    train_f1: float
    val_f1: float
    mean_iou: float
    precision: float
    recall: float
    avg_fp_per_frame: float
    avg_ms: float
    active_nodes: int
    error: str | None = None

    @property
    def objectives(self) -> tuple[float, float, float]:
        """Objectives to MAXIMIZE for Pareto / NSGA-II sorting: (quality, -latency_ms, -nodes)."""
        quality = 0.65 * self.train_f1 + 0.35 * self.mean_iou
        return (quality, -self.avg_ms, -float(self.active_nodes))


@dataclass
class Candidate:
    """Opaque candidate produced by an :class:`EvolutionBackend`.

    Backends may store any genome representation in ``payload`` as long as
    they can compile it into a ``VisionGraph`` and list its active ops.
    """

    candidate_id: int
    payload: Any
    graph: VisionGraph
    active_ops: list[str]
    metrics: EvalMetrics | None = None


@dataclass
class EvolutionConfig:
    """Backend-agnostic configuration for an evolution run."""

    backend_name: str = "cgp_nsga2"
    target_mode: str = "roi_finder"  # "roi_finder" | "end_to_end"
    population_size: int = 24
    max_generations: int = 60
    num_nodes: int = 12
    elite_count: int = 4
    mutation_rate: float = 0.22
    crossover_rate: float = 0.55
    latency_weight: float = 0.008
    complexity_weight: float = 0.005
    fp_penalty_weight: float = 0.08
    iou_threshold: float = 0.35
    classifier_op: str = "onnx_classifier"
    onnx_path: str = "models/smiley_32x32.onnx"
    workers: int = 4
    seed: int = 42
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationReport:
    """Per-generation telemetry consumed by charts/CLI/loggers."""

    generation: int
    best_fitness: float
    mean_fitness: float
    best_f1: float
    mean_f1: float
    best_val_f1: float
    best_iou: float
    best_ms: float
    best_nodes: int
    mutation_rate: float
    pareto_size: int
    elapsed_s: float


@dataclass
class EvolutionSnapshot:
    """Immutable, thread-safe UI/CLI snapshot of an :class:`EvolutionRunner`."""

    backend_name: str
    running: bool
    paused: bool
    generation: int
    max_generations: int
    evals_total: int
    evals_per_sec: float
    champion: Candidate | None
    pareto_front: list[Candidate]
    population: list[Candidate]
    history: list[GenerationReport]
    status_text: str


@runtime_checkable
class FitnessEvaluator(Protocol):
    """Evaluates a :class:`Candidate` on a list of :class:`BenchmarkSample`s."""

    def evaluate(
        self,
        candidate: Candidate,
        samples: list[BenchmarkSample],
        cfg: EvolutionConfig,
    ) -> EvalMetrics:
        ...


class EvolutionBackend(ABC):
    """Ask-Tell interface for any replaceable Vision Pipeline Optimizer.

    Lifecycle driven by :class:`EvolutionRunner` (or your own headless script):
      1. ``initialize(cfg, seed_graph=...)``
      2. Loop per generation:
           ``candidates = backend.ask()``
           ``metrics = [evaluator.evaluate(c, samples, cfg) for c in candidates]``
           ``report = backend.tell(candidates, metrics, elapsed_s)``
      3. Inspect ``backend.champion()`` and ``backend.pareto_front()``.
    """

    name: str = "unnamed"
    display_name: str = "Unnamed Backend"
    description: str = ""

    @abstractmethod
    def initialize(
        self,
        cfg: EvolutionConfig,
        seed_graph: VisionGraph | None = None,
    ) -> None:
        """Reset internal state and prepare Generation 0."""

    @abstractmethod
    def ask(self) -> list[Candidate]:
        """Return the batch of unevaluated candidates for the current generation."""

    @abstractmethod
    def tell(
        self,
        candidates: list[Candidate],
        metrics: list[EvalMetrics],
        elapsed_s: float,
    ) -> GenerationReport:
        """Ingest evaluation metrics, advance selection/variation, and return stats."""

    @abstractmethod
    def champion(self) -> Candidate | None:
        """Return the highest-fitness candidate found so far."""

    @abstractmethod
    def pareto_front(self) -> list[Candidate]:
        """Return the non-dominated Pareto front (quality vs. latency vs. nodes)."""

    def current_population(self) -> list[Candidate]:
        """Return the most recently evaluated population (for scatter plots)."""
        return self.pareto_front()

    def trigger_mutation_burst(self, multiplier: float = 2.5, generations: int = 3) -> None:
        """Optional hook to temporarily increase exploration."""
        return None
