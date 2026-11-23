"""Evolution as a thread job (chunk E3).

:func:`run_evolution` drives any ``EvolutionBackend`` ask/tell loop on the io pool, **not** through ``EvolutionRunner``:
the runner only checks for a stop between generations and evaluates a generation with ``pool.map``, so a cancel would
wait for a whole generation. Here candidates are fed to a small worker pool one at a time, and cancel / stop / pause are
polled between every candidate (an in-flight evaluation, a few ms to tens of ms, is the only thing waited for).

Isolation: the backend and every candidate graph are private to this job (the seed tab graph is a deep copy taken by the
caller, so ``VisionTabs.lock`` is never held while evolving). Nothing here touches GL or the engine thread.

A cancelled or stopped run keeps a usable result: the generations already told stay in the backend, and the candidates
of the interrupted generation that finished evaluating are merged into the champion / Pareto front (``partial``).
Artifacts (``champion.json``, ``pareto.json``, ``summary.json``, best effort ``champion.cpp``) are written on every exit
that got past initialisation, so a cancelled run's partial result is on disk too.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any

from ..evolution import (
    BenchmarkSample,
    Candidate,
    EvalMetrics,
    EvolutionBackend,
    EvolutionConfig,
    GenerationReport,
    ShapedVisionEvaluator,
    compute_pareto_front,
    get_backend,
)
from ..vision.graph import VisionGraph
from .evolve_bench import BenchmarkEntry
from .jobs import JobContext
from .schemas.evolve import (
    CandidateDto,
    CandidateFull,
    CandidateMetrics,
    EvolveConfigDto,
    EvolveDetail,
    EvolveState,
    GenerationDto,
)

log = logging.getLogger(__name__)

MAX_STORED = 600  # candidate graphs kept for actions/preview (champion and the current front are never evicted)
MAX_POPULATION_LISTED = 100
DETAIL_INTERVAL_S = 0.2
POLL_S = 0.05
TERMINAL_STATES = ("finished", "stopped", "cancelled", "failed")


@dataclasses.dataclass
class StoredCandidate:
    id: int
    generation: int
    ops: list[str]
    metrics: EvalMetrics
    graph: dict[str, Any]


def to_evolution_config(c: EvolveConfigDto) -> EvolutionConfig:
    return EvolutionConfig(
        backend_name=c.backend, target_mode=c.target_mode, population_size=c.population_size,
        max_generations=c.max_generations, num_nodes=c.num_nodes, elite_count=c.elite_count,
        mutation_rate=c.mutation_rate, crossover_rate=c.crossover_rate, latency_weight=c.latency_weight,
        complexity_weight=c.complexity_weight, fp_penalty_weight=c.fp_penalty_weight, iou_threshold=c.iou_threshold,
        classifier_op=c.classifier_op, onnx_path=c.onnx_path, workers=c.workers, seed=c.seed,
    )


def _quality(m: EvalMetrics) -> float:
    return round(0.65 * m.train_f1 + 0.35 * m.mean_iou, 4)


class EvolveSession:
    """State of one evolution job, readable from any thread (REST, preview worker, topic publishing)."""

    def __init__(self, job_id: str, cfg_dto: EvolveConfigDto, cfg: EvolutionConfig, bench: BenchmarkEntry,
                 seed_graph: dict[str, Any] | None, name: str = "") -> None:
        self.job_id = job_id
        self.run_id: str | None = None
        self.cfg_dto = cfg_dto
        self.cfg = cfg
        self.bench = bench
        self.samples: list[BenchmarkSample] = bench.samples
        self.seed_graph = seed_graph
        self.name = name
        self.created = time.time()
        self.pause_evt = threading.Event()
        self.stop_evt = threading.Event()
        self.backend_lock = threading.Lock()
        self.backend: EvolutionBackend | None = None
        self._lock = threading.Lock()
        self._state: EvolveState = "starting"
        self._error: str | None = None
        self._partial = False
        self._generation = 0
        self._gen_size = 0
        self._gen_done = 0
        self._evals = 0
        self._t0 = time.perf_counter()
        self._elapsed = 0.0
        self._status = "Starting"
        self._history: list[GenerationDto] = []
        self._champion: CandidateDto | None = None
        self._pareto: list[CandidateDto] = []
        self._population: list[CandidateDto] = []
        self._store: OrderedDict[int, StoredCandidate] = OrderedDict()
        self.version = 0  # bumped whenever the champion / front changed (the preview redraws on it)

    # -- reading -------------------------------------------------------------------------------------------------

    @property
    def state(self) -> EvolveState:
        return self._state

    def terminal(self) -> bool:
        return self._state in TERMINAL_STATES

    def detail(self) -> EvolveDetail:
        with self._lock:
            elapsed = self._elapsed if self.terminal() else time.perf_counter() - self._t0
            return EvolveDetail(
                job_id=self.job_id, run_id=self.run_id, state=self._state, backend=self.cfg.backend_name,
                target_mode=self.cfg.target_mode, benchmark_id=self.bench.id, n_samples=len(self.samples),
                seed=self.cfg.seed, generation=self._generation, max_generations=self.cfg.max_generations,
                gen_size=self._gen_size, gen_done=self._gen_done, evals_total=self._evals,
                evals_per_sec=round(self._evals / max(1e-3, elapsed), 2) if self._evals else 0.0,
                elapsed_s=round(elapsed, 2), status_text=self._status, error=self._error, partial=self._partial,
                history=list(self._history), champion=self._champion, pareto=list(self._pareto),
                population=list(self._population),
            )

    def best_fitness(self) -> float | None:
        with self._lock:
            return self._history[-1].best_fitness if self._history else None

    def champion_id(self) -> int | None:
        with self._lock:
            return self._champion.id if self._champion else None

    def stored(self, cand_id: int | None) -> StoredCandidate | None:
        """A candidate by id (``None`` = the champion)."""
        with self._lock:
            if cand_id is None:
                cand_id = self._champion.id if self._champion else None
            return self._store.get(cand_id) if cand_id is not None else None

    def full(self, cand_id: int | None) -> CandidateFull | None:
        st = self.stored(cand_id)
        if st is None:
            return None
        return CandidateFull(**self._dto(st).model_dump(), graph=copy.deepcopy(st.graph))

    def graph_copy(self, cand_id: int | None) -> tuple[int, VisionGraph, list[str]] | None:
        """A private ``VisionGraph`` of a candidate (safe to evaluate / convert / mutate on any thread)."""
        st = self.stored(cand_id)
        if st is None:
            return None
        return st.id, VisionGraph.from_dict(copy.deepcopy(st.graph)), list(st.ops)

    # -- writing (the evolution thread) ----------------------------------------------------------------------------

    def set_state(self, state: EvolveState, status: str | None = None, error: str | None = None) -> None:
        with self._lock:
            self._state = state
            if status is not None:
                self._status = status
            if error is not None:
                self._error = error
            if state in TERMINAL_STATES:
                self._elapsed = time.perf_counter() - self._t0

    def request_stop(self) -> None:
        """Ask for a graceful stop. Atomic with the state, so it can never overwrite a terminal state."""
        self.stop_evt.set()
        self.pause_evt.clear()
        with self._lock:
            if self._state in ("running", "paused"):
                self._state, self._status = "stopping", "Stopping"

    def set_progress(self, gen_size: int, gen_done: int, evals_total: int, status: str) -> None:
        with self._lock:
            self._gen_size, self._gen_done, self._evals, self._status = gen_size, gen_done, evals_total, status

    def _dto(self, st: StoredCandidate) -> CandidateDto:
        return CandidateDto(id=st.id, generation=st.generation, quality=_quality(st.metrics), ops=list(st.ops),
                            metrics=CandidateMetrics(**dataclasses.asdict(st.metrics)))

    def _remember(self, c: Candidate, generation: int) -> StoredCandidate | None:
        """Store a candidate's graph (called on the evolution thread, when no evaluation of it is running)."""
        if c.metrics is None:
            return None
        st = self._store.get(c.candidate_id)
        if st is None:
            st = StoredCandidate(c.candidate_id, generation, list(c.active_ops), c.metrics, c.graph.to_dict())
            self._store[c.candidate_id] = st
        else:
            st.metrics = c.metrics  # survivors are evaluated again each generation
        return st

    def commit(self, report: GenerationReport | None, champion: Candidate | None, front: list[Candidate],
               population: list[Candidate], generation: int, evals_total: int, *, partial: bool = False) -> None:
        """Publish a told generation (or the merged partial result): converts to DTOs and keeps the graphs."""
        with self._lock:
            champ = self._remember(champion, generation) if champion is not None else None
            fronts = [s for c in front if (s := self._remember(c, generation)) is not None]
            pops = [s for c in sorted((c for c in population if c.metrics is not None),
                                      key=lambda c: c.metrics.fitness, reverse=True)[:MAX_POPULATION_LISTED]  # type: ignore[union-attr]
                    if (s := self._remember(c, generation)) is not None]
            if champ is None and fronts:
                champ = max(fronts, key=lambda s: s.metrics.fitness)
            keep = {s.id for s in fronts} | ({champ.id} if champ else set()) | {s.id for s in pops}
            while len(self._store) > MAX_STORED:
                victim = next((k for k in self._store if k not in keep), None)
                if victim is None:
                    break
                del self._store[victim]
            if report is not None:
                self._history.append(GenerationDto(**dataclasses.asdict(report)))
            self._generation = generation
            self._evals = evals_total
            self._champion = self._dto(champ) if champ else None
            self._pareto = [self._dto(s) for s in fronts]
            self._population = [self._dto(s) for s in pops]
            self._partial = partial
            self.version += 1


def _eval_generation(
    sess: EvolveSession, ctx: JobContext, pool: ThreadPoolExecutor, evaluator: ShapedVisionEvaluator,
    cands: list[Candidate], evals_before: int, publish: Callable[..., None],
) -> tuple[list[tuple[Candidate, EvalMetrics]], bool]:
    """Evaluate ``cands`` with at most ``workers`` in flight; polls cancel/stop/pause before every submit and every
    ``POLL_S``. Returns the finished ``(candidate, metrics)`` pairs (in ask order) and whether it was cut short."""
    n = len(cands)
    results: dict[int, EvalMetrics] = {}
    inflight: dict[Future, int] = {}
    nxt = 0
    workers = max(1, sess.cfg.workers)

    def abort() -> bool:
        return ctx.cancelled.is_set() or sess.stop_evt.is_set()

    def one(c: Candidate) -> EvalMetrics:
        try:
            return evaluator.evaluate(c, sess.samples, sess.cfg)
        except Exception as exc:  # noqa: BLE001 - one bad candidate must not end the run
            return EvalMetrics(-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 999.0, len(c.active_ops), error=str(exc))

    aborted = False
    while nxt < n or inflight:
        if not aborted and abort():
            aborted = True
        paused = sess.pause_evt.is_set()
        if not aborted and not paused:
            while nxt < n and len(inflight) < workers:
                inflight[pool.submit(one, cands[nxt])] = nxt
                nxt += 1
            if sess.state == "paused":
                sess.set_state("running")
                publish(True)
        elif paused and not aborted and not inflight and sess.state == "running":  # "paused" = nothing in flight
            sess.set_state("paused", f"Paused at generation {len(sess._history)} ({len(results)}/{n} evaluated)")
            publish(True)  # forced: nothing else is published while paused
        if aborted and not inflight:
            break
        if not inflight:
            time.sleep(POLL_S)  # paused with nothing running
            continue
        done, _ = wait(list(inflight), timeout=POLL_S, return_when=FIRST_COMPLETED)
        for f in done:
            results[inflight.pop(f)] = f.result()
        if done:
            ctx.progress((len(sess._history) + len(results) / n) / max(1, sess.cfg.max_generations),
                         f"generation {len(sess._history) + 1}/{sess.cfg.max_generations}: {len(results)}/{n} candidates")
            sess.set_progress(n, len(results), evals_before + len(results),
                              f"Generation {len(sess._history) + 1}/{sess.cfg.max_generations}: {len(results)}/{n} evaluated")
            publish()
    return [(cands[i], results[i]) for i in sorted(results)], aborted


def run_evolution(ctx: JobContext, sess: EvolveSession, on_progress: Callable[[], None] = lambda: None) -> dict[str, Any]:
    """The job body (``fn(ctx)`` of a thread job). ``on_progress`` is called after publishing (wakes the preview)."""
    cfg = sess.cfg
    evaluator = ShapedVisionEvaluator()
    last_pub = 0.0

    def publish(force: bool = False) -> None:
        nonlocal last_pub
        now = time.monotonic()
        if force or now - last_pub >= DETAIL_INTERVAL_S:
            last_pub = now
            ctx.detail(sess.detail())

    sess.set_state("running", "Initialising backend")
    backend: EvolutionBackend | None = None
    pool: ThreadPoolExecutor | None = None
    evals = 0
    partial_cands: list[tuple[Candidate, EvalMetrics]] = []
    interrupted = False
    try:
        backend = get_backend(cfg.backend_name)
        seed = VisionGraph.from_dict(copy.deepcopy(sess.seed_graph)) if sess.seed_graph else None
        with sess.backend_lock:
            backend.initialize(cfg, seed_graph=seed)
            sess.backend = backend
        pool = ThreadPoolExecutor(max_workers=max(1, cfg.workers), thread_name_prefix="evolve")
        ctx.log(f"evolution started: {cfg.backend_name} on {len(sess.samples)} samples, seed {cfg.seed}")
        publish(True)
        for _g in range(max(1, cfg.max_generations)):
            if ctx.cancelled.is_set() or sess.stop_evt.is_set():
                interrupted = True
                break
            t_gen = time.perf_counter()
            with sess.backend_lock:
                cands = backend.ask()
            pairs, aborted = _eval_generation(sess, ctx, pool, evaluator, cands, evals, publish)
            if aborted:
                interrupted = True
                partial_cands = pairs
                break
            metrics = [m for _c, m in pairs]
            with sess.backend_lock:
                report = backend.tell(cands, metrics, time.perf_counter() - t_gen)
                champion, front, pop = backend.champion(), backend.pareto_front(), backend.current_population()
            evals += len(cands)
            sess.commit(report, champion, front, pop, report.generation, evals)
            ctx.metric(event="generation", evals_total=evals, **dataclasses.asdict(report))
            ctx.progress(report.generation / max(1, cfg.max_generations),
                         f"generation {report.generation}/{cfg.max_generations}")
            sess.set_progress(0, 0, evals,
                              f"Gen {report.generation}/{cfg.max_generations} | F1 {report.best_f1:.3f} "
                              f"IoU {report.best_iou:.2f} | {report.best_ms:.2f} ms ({report.best_nodes} nodes)")
            publish(True)
            on_progress()
        if interrupted:
            _commit_partial(sess, backend, partial_cands, evals)
        state: EvolveState = "cancelled" if ctx.cancelled.is_set() else "stopped" if interrupted else "finished"
        sess.set_state(state, _final_text(sess, state))
    except BaseException as exc:  # noqa: BLE001
        sess.set_state("failed", f"Evolution error: {exc}", error=f"{type(exc).__name__}: {exc}")
        if backend is not None:  # keep what we have
            try:
                _commit_partial(sess, backend, partial_cands, evals)
            except Exception:  # noqa: BLE001
                log.exception("could not keep the partial result of a failed evolution")
        publish(True)
        _write_artifacts(ctx, sess)
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    summary = _summary(sess)
    _write_artifacts(ctx, sess)
    if ctx.run is not None:
        ctx.run.update(summary=summary)
    publish(True)
    on_progress()
    return summary


def _commit_partial(sess: EvolveSession, backend: EvolutionBackend, pairs: list[tuple[Candidate, EvalMetrics]],
                    evals: int) -> None:
    """Merge the finished candidates of an interrupted generation into the champion / front."""
    for c, m in pairs:
        c.metrics = m
    done = [c for c, m in pairs if not m.error]  # a candidate that crashed is never a result
    with sess.backend_lock:
        front = compute_pareto_front([c for c in backend.pareto_front() if c.metrics is not None] + done)
        best = backend.champion()
    contenders = ([best] if best is not None and best.metrics is not None else []) + done
    champion = max(contenders, key=lambda c: c.metrics.fitness) if contenders else None  # type: ignore[union-attr]
    gen = len(sess._history)
    sess.commit(None, champion, front, done or backend.current_population(), gen, evals + len(pairs),
                partial=bool(done))


def _final_text(sess: EvolveSession, state: str) -> str:
    gens = len(sess._history)
    return {"finished": f"Finished {gens}/{sess.cfg.max_generations} generations",
            "stopped": f"Stopped after {gens} generations", "cancelled": f"Cancelled after {gens} generations"}[state]


def _summary(sess: EvolveSession) -> dict[str, Any]:
    d = sess.detail()
    champ = d.champion
    return {
        "state": d.state, "backend": d.backend, "benchmark_id": d.benchmark_id, "generations": d.generation,
        "evals_total": d.evals_total, "elapsed_s": d.elapsed_s, "partial": d.partial, "seed": d.seed,
        "pareto_size": len(d.pareto), "champion": champ.id if champ else None,
        "best_fitness": champ.metrics.fitness if champ else None, "best_f1": champ.metrics.train_f1 if champ else None,
        "best_val_f1": champ.metrics.val_f1 if champ else None, "best_ms": champ.metrics.avg_ms if champ else None,
        "best_nodes": champ.metrics.active_nodes if champ else None,
    }


def _write_artifacts(ctx: JobContext, sess: EvolveSession) -> None:
    run = ctx.run
    if run is None:
        return
    try:
        d = sess.detail()
        champ = sess.full(None)
        if champ is not None:
            run.write_json("champion.json", {"candidate": champ.model_dump(exclude={"graph"}), "graph": champ.graph})
            try:
                from ..vision.cpp_export import export_graph_to_cpp

                run.add_artifact(export_graph_to_cpp(VisionGraph.from_dict(copy.deepcopy(champ.graph))).encode(),
                                 "champion.cpp")
            except Exception as exc:  # noqa: BLE001 - not every evolved op is exportable
                ctx.log(f"champion.cpp not written: {exc}", "warn")
        front = [f for c in d.pareto if (f := sess.full(c.id)) is not None]
        run.write_json("pareto.json", [f.model_dump() for f in front])
        run.write_json("summary.json", _summary(sess))
    except Exception:  # noqa: BLE001
        log.exception("could not write evolve artifacts for run %s", getattr(run, "id", "?"))
