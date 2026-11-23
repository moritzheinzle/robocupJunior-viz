"""Tests for the decoupled, pluggable rcj_sim.evolution backend architecture."""

from __future__ import annotations

import random
import subprocess
import sys
import time

from rcj_sim.evolution import (
    Candidate,
    EvalMetrics,
    EvolutionBackend,
    EvolutionConfig,
    EvolutionRunner,
    GenerationReport,
    StagedROIGenome,
    build_synthetic_benchmark_pack,
    compute_pareto_front,
    get_backend,
    list_backends,
    register_backend,
    render_candidate_preview,
)
from rcj_sim.vision.cpp_export import export_graph_to_cpp
from rcj_sim.vision.graph import VisionGraph


def test_evolution_backend_has_zero_ui_or_torch_imports() -> None:
    """Backend package must remain 100% decoupled from any UI toolkit and lazy on PyTorch."""
    code = (
        "import sys; "
        "import rcj_sim.evolution; "
        "assert not [m for m in sys.modules if m.split('.')[0] in ('tkinter', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'dearpygui', 'pygame')], 'evolution backend imported a UI toolkit'; "
        "assert 'torch' not in sys.modules, 'evolution backend eagerly imported torch'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_staged_cgp_nsga2_and_random_baseline_backends() -> None:
    names = [n for n, _, _ in list_backends()]
    assert "cgp_nsga2" in names
    assert "random_baseline" in names

    samples = build_synthetic_benchmark_pack(num_samples=12, holdout_frac=0.25, seed=9)
    for bname in ("cgp_nsga2", "random_baseline"):
        cfg = EvolutionConfig(
            backend_name=bname,
            target_mode="roi_finder",
            population_size=8,
            max_generations=3,
            num_nodes=10,
            workers=2,
            seed=13,
        )
        runner = EvolutionRunner(backend=get_backend(bname), samples=samples, cfg=cfg)
        runner.start()
        try:
            deadline = time.perf_counter() + 15.0
            while time.perf_counter() < deadline:
                snap = runner.snapshot()
                if not snap.running and snap.generation >= 3:
                    break
                time.sleep(0.05)
            snap = runner.snapshot()
            assert snap.generation >= 3
            assert snap.champion is not None
            assert snap.champion.metrics is not None
            assert len(snap.pareto_front) >= 1
            assert len(snap.history) >= 3

            prev_bgr, info = render_candidate_preview(snap.champion, samples[0])
            assert prev_bgr.shape == samples[0].bgr.shape
            assert "IoU" in info

            cpp = export_graph_to_cpp(snap.champion.graph)
            assert "class VisionPipeline" in cpp
            assert "// fallback" not in cpp
        finally:
            runner.stop()


def test_custom_dropin_backend_registration() -> None:
    @register_backend("test_dummy_opt")
    class _DummyBackend(EvolutionBackend):
        display_name = "Dummy Test Optimizer"
        description = "Verifies pluggable backend registration."

        def initialize(self, cfg: EvolutionConfig, seed_graph: VisionGraph | None = None) -> None:
            self._rng = random.Random(cfg.seed)
            self._gen = 0
            self._best: Candidate | None = None
            self._pareto: list[Candidate] = []

        def ask(self) -> list[Candidate]:
            g = StagedROIGenome.random(self._rng, num_nodes=8)
            return [Candidate(1, g, g.to_vision_graph(), g.active_ops())]

        def tell(self, candidates: list[Candidate], metrics: list[EvalMetrics], elapsed_s: float) -> GenerationReport:
            self._gen += 1
            candidates[0].metrics = metrics[0]
            self._best = candidates[0]
            self._pareto = compute_pareto_front(self._pareto + candidates)
            m = metrics[0]
            return GenerationReport(
                generation=self._gen,
                best_fitness=m.fitness,
                mean_fitness=m.fitness,
                best_f1=m.train_f1,
                mean_f1=m.train_f1,
                best_val_f1=m.val_f1,
                best_iou=m.mean_iou,
                best_ms=m.avg_ms,
                best_nodes=m.active_nodes,
                mutation_rate=0.0,
                pareto_size=len(self._pareto),
                elapsed_s=elapsed_s,
            )

        def champion(self) -> Candidate | None:
            return self._best

        def pareto_front(self) -> list[Candidate]:
            return list(self._pareto)

    assert any(n == "test_dummy_opt" for n, _, _ in list_backends())
    samples = build_synthetic_benchmark_pack(num_samples=6, seed=3)
    cfg = EvolutionConfig(backend_name="test_dummy_opt", population_size=1, max_generations=2, workers=1)
    runner = EvolutionRunner(backend=get_backend("test_dummy_opt"), samples=samples, cfg=cfg)
    runner.start()
    try:
        deadline = time.perf_counter() + 10.0
        while time.perf_counter() < deadline and runner.snapshot().running:
            time.sleep(0.02)
        snap = runner.snapshot()
        assert snap.generation == 2
        assert snap.champion is not None
    finally:
        runner.stop()


def test_iter_synthetic_benchmark_matches_blocking_builder() -> None:
    from rcj_sim.evolution import (
        build_synthetic_benchmark_pack,
        drain_benchmark,
        iter_build_synthetic_benchmark_pack,
    )

    gen = iter_build_synthetic_benchmark_pack(num_samples=8, holdout_frac=0.25, seed=5)
    steps = []
    while True:
        try:
            steps.append(next(gen))
        except StopIteration as stop:
            samples = stop.value
            break
    assert [round(f, 3) for f, _ in steps][-1] == 1.0 and len(steps) == 8
    ref = build_synthetic_benchmark_pack(num_samples=8, holdout_frac=0.25, seed=5)
    assert [(s.meta, s.gt_bbox, s.is_holdout) for s in samples] == [(s.meta, s.gt_bbox, s.is_holdout) for s in ref]
    assert all((a.bgr == b.bgr).all() for a, b in zip(samples, ref))
    assert drain_benchmark(iter_build_synthetic_benchmark_pack(num_samples=8, holdout_frac=0.25, seed=6))[0].meta
