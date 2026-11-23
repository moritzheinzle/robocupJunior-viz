"""Pluggable, UI-free Vision Pipeline Evolution Backend package.

Public Registry API:
  - ``register_backend(name, cls)``
  - ``get_backend(name) -> EvolutionBackend``
  - ``list_backends() -> list[tuple[str, str, str]]``
"""

from __future__ import annotations

from typing import Callable

from ..vision.genetic_evolver import (
    build_3d_benchmark_pack,
    build_cached_maze_benchmark,
    build_synthetic_benchmark_pack,
    drain_benchmark,
    iter_build_3d_benchmark_pack,
    iter_build_cached_maze_benchmark,
    iter_build_synthetic_benchmark_pack,
)
from .cgp_backend import StagedCGPNSGA2Backend, StagedROIGenome, compute_pareto_front
from .contracts import (
    BenchmarkSample,
    Candidate,
    EvalMetrics,
    EvolutionBackend,
    EvolutionConfig,
    EvolutionSnapshot,
    FitnessEvaluator,
    GenerationReport,
)
from .evaluator import ShapedVisionEvaluator, bbox_iou, render_candidate_preview
from .random_search import RandomSearchBackend
from .runner import EvolutionRunner

_BACKEND_REGISTRY: dict[str, type[EvolutionBackend]] = {}


def register_backend(
    name: str,
    backend_cls: type[EvolutionBackend] | None = None,
) -> Callable[[type[EvolutionBackend]], type[EvolutionBackend]] | type[EvolutionBackend]:
    """Register an :class:`EvolutionBackend` subclass by name (usable as decorator or call)."""
    def _wrap(cls: type[EvolutionBackend]) -> type[EvolutionBackend]:
        cls.name = name
        _BACKEND_REGISTRY[name] = cls
        return cls

    if backend_cls is not None:
        return _wrap(backend_cls)
    return _wrap


def get_backend(name: str) -> EvolutionBackend:
    """Instantiate a registered backend by name."""
    cls = _BACKEND_REGISTRY.get(name)
    if cls is None:
        avail = ", ".join(sorted(_BACKEND_REGISTRY))
        raise KeyError(f"Unknown evolution backend '{name}'. Available: {avail}")
    return cls()


def list_backends() -> list[tuple[str, str, str]]:
    """Return ``[(name, display_name, description), ...]`` for all registered backends."""
    return [
        (name, cls.display_name, cls.description)
        for name, cls in _BACKEND_REGISTRY.items()
    ]


# Register built-in backends
register_backend("cgp_nsga2", StagedCGPNSGA2Backend)
register_backend("random_baseline", RandomSearchBackend)

__all__ = [
    "BenchmarkSample",
    "Candidate",
    "EvalMetrics",
    "EvolutionBackend",
    "EvolutionConfig",
    "EvolutionRunner",
    "EvolutionSnapshot",
    "FitnessEvaluator",
    "GenerationReport",
    "RandomSearchBackend",
    "ShapedVisionEvaluator",
    "StagedCGPNSGA2Backend",
    "StagedROIGenome",
    "bbox_iou",
    "build_3d_benchmark_pack",
    "build_cached_maze_benchmark",
    "build_synthetic_benchmark_pack",
    "compute_pareto_front",
    "drain_benchmark",
    "get_backend",
    "iter_build_3d_benchmark_pack",
    "iter_build_cached_maze_benchmark",
    "iter_build_synthetic_benchmark_pack",
    "list_backends",
    "register_backend",
    "render_candidate_preview",
]
