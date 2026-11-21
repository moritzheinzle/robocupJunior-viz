"""Unit tests for Typed Cartesian Genetic Programming (CGP) Vision Evolver."""

from __future__ import annotations

import random
import time

from rcj_sim.vision.cpp_export import export_graph_to_cpp
from rcj_sim.vision.genetic_evolver import (
    CGPGenome,
    GeneticConfig,
    GeneticEvolverSession,
    build_synthetic_benchmark_pack,
    evaluate_genome,
    genome_from_vision_graph,
    render_champion_preview,
)
from rcj_sim.vision.presets import build_default_smiley_graph


def test_cgp_genome_compile_mutate_crossover_and_cpp_export() -> None:
    rng = random.Random(123)
    g1 = CGPGenome.random(rng, num_nodes=10, target_mode="roi_finder")
    g2 = CGPGenome.random(rng, num_nodes=10, target_mode="roi_finder")
    child = CGPGenome.crossover(g1, g2, rng).mutate(rng, rate=0.35)

    vg = child.to_vision_graph()
    assert len(vg.nodes) >= 3
    assert len(child.active_ops()) >= 1

    cpp = export_graph_to_cpp(vg)
    assert "class VisionPipeline" in cpp
    assert "// fallback" not in cpp


def test_genetic_evolver_session_roi_and_preview() -> None:
    samples = build_synthetic_benchmark_pack(num_samples=12, holdout_frac=0.25, seed=7)
    assert len(samples) == 12
    assert any(s.is_holdout for s in samples)
    assert any(s.gt_bbox is not None for s in samples)

    seed_g = build_default_smiley_graph()
    seed_genome = genome_from_vision_graph(seed_g, num_nodes=10, target_mode="roi_finder")
    cfg = GeneticConfig(
        target_mode="roi_finder",
        population_size=8,
        max_generations=3,
        num_nodes=10,
        elite_count=2,
        workers=2,
        seed=11,
    )
    res0 = evaluate_genome(seed_genome, samples, cfg)
    assert res0.avg_ms >= 0.0

    sess = GeneticEvolverSession(samples, cfg=cfg, seed_graph=seed_g)
    sess.start()
    try:
        deadline = time.perf_counter() + 15.0
        while time.perf_counter() < deadline:
            snap = sess.snapshot()
            if not snap.running and snap.generation >= 3:
                break
            time.sleep(0.05)
        snap = sess.snapshot()
        assert snap.generation >= 3
        assert snap.champion is not None
        assert len(snap.history) >= 3
        assert len(snap.pareto_front) >= 1

        prev_bgr, info = render_champion_preview(snap.champion.genome, samples[0])
        assert prev_bgr.shape == samples[0].bgr.shape
        assert isinstance(info, str) and len(info) > 0
    finally:
        sess.stop()
