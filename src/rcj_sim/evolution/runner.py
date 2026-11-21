"""Thread-safe async runner connecting any EvolutionBackend + FitnessEvaluator (zero UI imports)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
import time

from ..vision.graph import VisionGraph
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
from .evaluator import ShapedVisionEvaluator


class EvolutionRunner:
    """Drives any :class:`EvolutionBackend` in a background thread with parallel CPU evaluation."""

    def __init__(
        self,
        backend: EvolutionBackend,
        samples: list[BenchmarkSample],
        cfg: EvolutionConfig | None = None,
        evaluator: FitnessEvaluator | None = None,
        seed_graph: VisionGraph | None = None,
    ) -> None:
        self.backend = backend
        self.samples = list(samples)
        self.cfg = cfg or EvolutionConfig(backend_name=backend.name)
        self.evaluator: FitnessEvaluator = evaluator or ShapedVisionEvaluator()
        self._seed_graph = seed_graph

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._pause_evt = threading.Event()

        self._running = False
        self._generation = 0
        self._evals_total = 0
        self._start_time = 0.0
        self._history: list[GenerationReport] = []
        self._status = f"Ready ({backend.display_name})"

    def start(self, seed_graph: VisionGraph | None = None) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if seed_graph is not None:
            self._seed_graph = seed_graph
        self._stop_evt.clear()
        self._pause_evt.clear()
        with self._lock:
            self._running = True
            self._generation = 0
            self._evals_total = 0
            self._history.clear()
            self._start_time = time.perf_counter()
            self._status = f"Initializing {self.backend.display_name}..."
        self._thread = threading.Thread(target=self._run_loop, name="EvolutionRunner", daemon=True)
        self._thread.start()

    def pause(self) -> None:
        self._pause_evt.set()
        with self._lock:
            self._status = f"Paused at Gen {self._generation}"

    def resume(self) -> None:
        self._pause_evt.clear()
        with self._lock:
            self._status = f"Resumed at Gen {self._generation}"

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_evt.set()
        self._pause_evt.clear()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        with self._lock:
            self._running = False

    def trigger_mutation_burst(self, multiplier: float = 2.5, generations: int = 3) -> None:
        with self._lock:
            self.backend.trigger_mutation_burst(multiplier=multiplier, generations=generations)
            self._status = f"Mutation burst ({multiplier:.1f}x for {generations} gens)"

    def _run_loop(self) -> None:
        try:
            self.backend.initialize(self.cfg, seed_graph=self._seed_graph)
            max_workers = max(1, int(self.cfg.workers))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for _ in range(max(1, int(self.cfg.max_generations))):
                    if self._stop_evt.is_set():
                        break
                    while self._pause_evt.is_set() and not self._stop_evt.is_set():
                        time.sleep(0.05)
                    if self._stop_evt.is_set():
                        break

                    t_gen = time.perf_counter()
                    with self._lock:
                        candidates = self.backend.ask()

                    def _eval_one(cand: Candidate) -> EvalMetrics:
                        return self.evaluator.evaluate(cand, self.samples, self.cfg)

                    if max_workers == 1 or len(candidates) <= 1:
                        metrics = [_eval_one(c) for c in candidates]
                    else:
                        metrics = list(pool.map(_eval_one, candidates))

                    elapsed = time.perf_counter() - t_gen
                    with self._lock:
                        report = self.backend.tell(candidates, metrics, elapsed)
                        self._generation = report.generation
                        self._evals_total += len(candidates)
                        self._history.append(report)
                        self._status = (
                            f"Gen {report.generation}/{self.cfg.max_generations} | "
                            f"F1={report.best_f1:.3f} IoU={report.best_iou:.2f} | "
                            f"{report.best_ms:.2f}ms ({report.best_nodes} nodes)"
                        )
        except Exception as exc:
            with self._lock:
                self._status = f"Evolution error: {exc}"
        finally:
            with self._lock:
                self._running = False
                if not self._status.startswith("Evolution error"):
                    self._status = f"Finished Gen {self._generation}/{self.cfg.max_generations}"

    def snapshot(self) -> EvolutionSnapshot:
        with self._lock:
            elapsed = max(1e-3, time.perf_counter() - self._start_time) if self._start_time > 0 else 1.0
            eps = self._evals_total / elapsed if self._evals_total > 0 else 0.0
            return EvolutionSnapshot(
                backend_name=self.backend.name,
                running=self._running,
                paused=self._pause_evt.is_set(),
                generation=self._generation,
                max_generations=self.cfg.max_generations,
                evals_total=self._evals_total,
                evals_per_sec=round(eps, 2),
                champion=self.backend.champion(),
                pareto_front=self.backend.pareto_front(),
                population=self.backend.current_population(),
                history=list(self._history),
                status_text=self._status,
            )
