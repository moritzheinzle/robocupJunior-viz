# Pluggable Vision Evolution Backend (`rcj_sim.evolution`)

The Vision Evolution engine is **completely decoupled from Dear ImGui / OpenGL** using a standard **Ask–Tell Optimizer Interface** (`EvolutionBackend` + `FitnessEvaluator` + `EvolutionRunner`).

You can replace the built-in genetic algorithm with **Optuna, CMA-ES, PyGAD, MAP-Elites, Ray Tune, or your own custom ROI optimizer** without modifying a single UI file.

---

## Architecture

```
UI Layer (zero algorithm logic)
  src/rcj_sim/ui/panels/evolve_panel.py
        │  selects backend via list_backends() / get_backend(name)
        │  reads thread-safe EvolutionSnapshot
        ▼
Backend Runner (zero UI imports)
  src/rcj_sim/evolution/runner.py  (EvolutionRunner)
        │  Ask-Tell loop + ThreadPoolExecutor
        ├──► EvolutionBackend (pluggable via @register_backend)
        │      • cgp_nsga2        (Staged Typed ROI CGP + NSGA-II + Adaptive Mutation)
        │      • random_baseline  (50-line reference backend)
        │      • <your_backend>   (drop-in custom optimizer)
        └──► FitnessEvaluator (pluggable Protocol)
               • ShapedVisionEvaluator (continuous IoU + F1 - FP - ms - nodes)
```

---

## Why `cgp_nsga2` Beats Naive Flat CGP for ROI Discovery

1. **Staged Typed ROI DAG (`Preprocess → Segment/Mask → Optional Dual-Branch Fusion → Morph/Refine → Contours → Ellipse/Symmetry ROI`)**:
   - Guarantees every random individual feeds a real segmented mask (or fused dual mask via `or_gate`/`and_gate`) into `find_contours`, avoiding wasted evaluations on unthresholded images.
2. **Continuous Shaped ROI Fitness (`ShapedVisionEvaluator`)**:
   - Replaces the zero-gradient binary `IoU >= 0.35` cliff with:
     $$\text{quality} = 0.65 \cdot F_1 + 0.35 \cdot \overline{\text{IoU}}$$
     $$\text{fitness} = \text{quality} - w_{\text{fp}} \cdot \text{FP/frame} - w_{\text{ms}} \cdot \text{avg\_ms} - w_{\text{nodes}} \cdot N_{\text{active}}$$
3. **NSGA-II Non-Dominated Sorting + Crowding Distance**:
   - Optimizes `(quality, -avg_ms, -active_nodes)` simultaneously, preserving both fast CM5-ready pipelines and peak-accuracy pipelines.
4. **Adaptive Mutation + Fresh Immigrants**:
   - Automatically increases mutation rate on stagnation and cools down on improvement.

---

## Replacing the Algorithm (30-Line Drop-In Example)

Implement `EvolutionBackend` from `src/rcj_sim/evolution/contracts.py` and register it with `@register_backend("my_roi_algo")`. It will **automatically appear in the `Optimizer` dropdown** in `Perception → Evolve`.

```python
import random
from rcj_sim.evolution import (
    Candidate,
    EvalMetrics,
    EvolutionBackend,
    EvolutionConfig,
    GenerationReport,
    StagedROIGenome,
    compute_pareto_front,
    register_backend,
)
from rcj_sim.vision.graph import VisionGraph


@register_backend("my_roi_algo")
class MyCustomROIBackend(EvolutionBackend):
    display_name = "My Custom ROI Optimizer"
    description = "Example drop-in backend using custom search logic."

    def initialize(self, cfg: EvolutionConfig, seed_graph: VisionGraph | None = None) -> None:
        self._cfg = cfg
        self._rng = random.Random(cfg.seed)
        self._gen = 0
        self._best: Candidate | None = None
        self._pareto: list[Candidate] = []
        self._pop: list[Candidate] = []

    def ask(self) -> list[Candidate]:
        # Produce candidate VisionGraphs using your own search space or genome
        cands = []
        for idx in range(self._cfg.population_size):
            genome = StagedROIGenome.random(self._rng, num_nodes=self._cfg.num_nodes)
            cands.append(
                Candidate(
                    candidate_id=self._gen * 1000 + idx,
                    payload=genome,
                    graph=genome.to_vision_graph(),
                    active_ops=genome.active_ops(),
                )
            )
        return cands

    def tell(
        self,
        candidates: list[Candidate],
        metrics: list[EvalMetrics],
        elapsed_s: float,
    ) -> GenerationReport:
        self._gen += 1
        for c, m in zip(candidates, metrics):
            c.metrics = m
            if self._best is None or m.fitness > self._best.metrics.fitness:
                self._best = c
        self._pop = candidates
        self._pareto = compute_pareto_front(self._pareto + candidates)
        bm = self._best.metrics
        return GenerationReport(
            generation=self._gen,
            best_fitness=bm.fitness,
            mean_fitness=sum(m.fitness for m in metrics) / len(metrics),
            best_f1=bm.train_f1,
            mean_f1=sum(m.train_f1 for m in metrics) / len(metrics),
            best_val_f1=bm.val_f1,
            best_iou=bm.mean_iou,
            best_ms=bm.avg_ms,
            best_nodes=bm.active_nodes,
            mutation_rate=self._cfg.mutation_rate,
            pareto_size=len(self._pareto),
            elapsed_s=elapsed_s,
        )

    def champion(self) -> Candidate | None:
        return self._best

    def pareto_front(self) -> list[Candidate]:
        return list(self._pareto)
```

---

## Running Headless (No GUI / No OpenGL)

```python
import time
from rcj_sim.evolution import (
    EvolutionConfig,
    EvolutionRunner,
    build_synthetic_benchmark_pack,
    get_backend,
)
from rcj_sim.vision.cpp_export import export_graph_to_cpp

samples = build_synthetic_benchmark_pack(num_samples=24, holdout_frac=0.25, seed=42)
cfg = EvolutionConfig(backend_name="cgp_nsga2", population_size=24, max_generations=30, workers=4)
runner = EvolutionRunner(backend=get_backend(cfg.backend_name), samples=samples, cfg=cfg)

runner.start()
while runner.snapshot().running:
    time.sleep(0.2)

snap = runner.snapshot()
print("Champion:", snap.champion.active_ops, snap.champion.metrics)
cpp_code = export_graph_to_cpp(snap.champion.graph)
```
