"""Evolve REST (chunk E3). See ``evolve_service.py`` / ``evolve_job.py`` / ``evolve_bench.py`` for the machinery.

* ``GET  /api/evolve/backends``                        pluggable backends, target and benchmark modes
* ``GET/POST /api/evolve/benchmarks``, ``GET/DELETE /api/evolve/benchmarks/{id}``  benchmark cache + build jobs
* ``POST /api/evolve`` -> ``JobInfo`` (thread job + ``evolve`` run); ``GET /api/evolve``, ``GET /api/evolve/{job}``
  (the same ``EvolveDetail`` that streams on topic ``job:<id>``)
* ``POST /api/evolve/{job}/{pause,resume,stop,burst}``; hard cancel is ``POST /api/jobs/{id}/cancel``
* ``GET /api/evolve/{job}/candidates/{k}`` and ``POST .../{to-vision,cpp,save}`` (``k`` = candidate id or ``champion``)
* ``GET/PUT /api/evolve/{job}/preview`` + the binary stream ``evolve.preview:<job>``

Everything that takes the tab lock, the disk or a graph conversion runs on the shared io pool.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TypeVar

from fastapi import FastAPI, HTTPException, Response

from ..evolution import list_backends
from ..vision.cpp_export import export_graph_to_cpp
from ..vision.graph import save_vision_graph
from ..vision.graph_edit import GraphError, validate_graph_dict
from .engine import Engine
from .evolve_bench import (
    BenchmarkEntry,
    BenchmarkTooLarge,
    benchmark_key,
    make_gl_job,
    make_synthetic_job,
    needs_gl,
    scene_signature,
)
from .evolve_job import EvolveSession, to_evolution_config
from .evolve_service import EvolveBusy
from .jobs import JobInfo, JobSpec
from .paths import PathNotAllowed, resolve_allowed
from .schemas.evolve import (
    BenchmarkBuild,
    BenchmarkInfo,
    BenchmarkList,
    BenchmarkMode,
    BenchmarkRequest,
    BurstBody,
    CandidateFull,
    EvolveBackendInfo,
    EvolveBackendList,
    EvolveConfigDto,
    EvolveDetail,
    EvolveSessionList,
    EvolveSessionSummary,
    EvolveStart,
    PreviewSelect,
    PreviewState,
    SaveCandidateBody,
    ToVisionBody,
)
from .schemas.common import DeleteResult
from .schemas.vision import PresetSaved, TabDetail
from .vision_api import PIPELINES_DIR, _clean_name
from .vision_tabs import KIND_TO_MODE, MAX_TABS, StaleRevision, TabNotFound, VisionTabs

T = TypeVar("T")

TARGET_MODES = ["roi_finder", "end_to_end"]


def register_evolve(app: FastAPI, engine: Engine, tabs: VisionTabs, allowed_roots: Callable[[], Iterable[Path]]) -> None:
    svc = engine.evolve
    app.state.evolve = svc

    async def io(fn: Callable[[], T]) -> T:
        try:
            return await asyncio.get_running_loop().run_in_executor(engine.jobs.io_pool(), fn)
        except TabNotFound as exc:
            raise HTTPException(404, f"no tab {exc.args[0]!r}") from None
        except StaleRevision as exc:
            raise HTTPException(409, str(exc)) from None
        except GraphError as exc:
            raise HTTPException(422, detail=exc.errors) from None

    def session(job_id: str) -> EvolveSession:
        sess = svc.get(job_id)
        if sess is None:
            raise HTTPException(404, f"no evolution {job_id!r}")
        return sess

    def cand_id(k: str) -> int | None:
        if k == "champion":
            return None
        try:
            return int(k)
        except ValueError:
            raise HTTPException(422, f"candidate must be an id or 'champion', got {k!r}") from None

    def need_cand(sess: EvolveSession, k: str):
        got = sess.graph_copy(cand_id(k))
        if got is None:
            raise HTTPException(404, "no such candidate" if k != "champion" else "no champion yet")
        return got

    # -- backends ----------------------------------------------------------------------------------------------

    @app.get("/api/evolve/backends", response_model=EvolveBackendList)
    def backends() -> EvolveBackendList:
        return EvolveBackendList(
            backends=[EvolveBackendInfo(name=n, display_name=d, description=desc) for n, d, desc in list_backends()],
            target_modes=TARGET_MODES,
            benchmark_modes=[m.value for m in BenchmarkMode],
        )

    # -- benchmarks --------------------------------------------------------------------------------------------

    def bench_info(key: str) -> BenchmarkInfo | None:
        e = svc.cache.peek(key)
        if e is not None:
            return e.info()
        job_id = svc.building.get(key)
        if job_id is not None:
            req = svc.building_req.get(key)
            if req is not None:
                return BenchmarkInfo(id=key, state="building", mode=req.mode, config=req, job_id=job_id)
        return None

    @app.get("/api/evolve/benchmarks", response_model=BenchmarkList)
    def list_benchmarks() -> BenchmarkList:
        """Cached benchmarks (most recently used last) and the cache bounds; sample lists are left out here."""
        items = [e.info().model_copy(update={"samples": []}) for e in svc.cache.entries()]
        return BenchmarkList(benchmarks=items, cache_bytes=svc.cache.total_bytes(), cache_max_bytes=svc.cache.max_bytes,
                             cache_max_entries=svc.cache.max_entries)

    @app.post("/api/evolve/benchmarks", response_model=BenchmarkBuild)
    async def build_benchmark(body: BenchmarkRequest) -> BenchmarkBuild:
        """Build (or reuse) a labelled benchmark. The id is a content key, known before the build finishes: poll
        ``GET /api/evolve/benchmarks/{id}`` or watch the returned job. ``synthetic`` is a thread job, the 3D modes are
        GL-slice jobs on the engine (they hold the ``scene`` resource)."""
        sig = ""
        if needs_gl(body.mode):
            try:
                sig = await asyncio.wrap_future(engine.call(scene_signature))
            except RuntimeError as exc:
                raise HTTPException(503, str(exc)) from None
        key = benchmark_key(body, sig)
        with svc.lock:
            if not body.force and svc.cache.peek(key) is not None:
                return BenchmarkBuild(benchmark_id=key, cached=True)
            running = svc.building.get(key)
            if running is not None:
                return BenchmarkBuild(benchmark_id=key, cached=False, job=engine.jobs.info(running))

            def done(entry: BenchmarkEntry) -> None:
                try:
                    svc.cache.put(entry)
                except BenchmarkTooLarge as exc:
                    raise ValueError(str(exc)) from None

            gl = needs_gl(body.mode)
            spec = JobSpec(
                kind="evolve.benchmark",
                title=f"Evolve benchmark: {body.mode.value}, {body.num_samples} samples",
                params=body.model_dump(mode="json"),
                executor="gl" if gl else "thread",
                resources={"scene"} if gl else set(),
            )
            fn = make_gl_job(body, key, done) if gl else make_synthetic_job(body, key, done)
            info = engine.jobs.submit(spec, fn)
            svc.building[key] = info.id
            svc.building_req[key] = body
        return BenchmarkBuild(benchmark_id=key, cached=False, job=info)

    @app.get("/api/evolve/benchmarks/{benchmark_id}", response_model=BenchmarkInfo)
    def get_benchmark(benchmark_id: str) -> BenchmarkInfo:
        info = bench_info(benchmark_id)
        if info is None:
            raise HTTPException(404, f"no benchmark {benchmark_id!r} (never built, or evicted from the cache)")
        return info

    @app.delete("/api/evolve/benchmarks/{benchmark_id}", response_model=DeleteResult)
    def delete_benchmark(benchmark_id: str) -> DeleteResult:
        if not svc.cache.delete(benchmark_id):
            raise HTTPException(404, f"no cached benchmark {benchmark_id!r}")
        return DeleteResult(id=benchmark_id)

    # -- evolution ---------------------------------------------------------------------------------------------

    def check_config(cfg: EvolveConfigDto) -> EvolveConfigDto:
        names = [n for n, _d, _s in list_backends()]
        if cfg.backend not in names:
            raise HTTPException(422, f"unknown backend {cfg.backend!r}; available: {', '.join(names)}")
        root = engine.root_dir
        try:
            model = resolve_allowed(cfg.onnx_path, [root / "models"], base=root)
        except PathNotAllowed as exc:
            raise HTTPException(422, f"onnx_path: {exc}") from None
        if cfg.target_mode == "end_to_end" and not model.is_file():
            raise HTTPException(422, f"onnx_path: no model at {cfg.onnx_path!r} (end_to_end needs a classifier)")
        rel = model.relative_to(root.resolve()).as_posix() if model.is_relative_to(root.resolve()) else str(model)
        return cfg.model_copy(update={"onnx_path": rel})

    @app.post("/api/evolve", response_model=JobInfo)
    async def start_evolve(body: EvolveStart) -> JobInfo:
        """Start an evolution on a cached benchmark: a thread job that records an ``evolve`` run (per-generation
        metrics, champion/Pareto artifacts) and streams its state as ``EvolveDetail`` on topic ``job:<id>``. Only one
        evolution runs at a time (409). The seed tab's graph is copied once; the tab is never locked while evolving."""
        cfg = check_config(body.config)
        entry = svc.cache.get(body.benchmark_id)
        if entry is None:
            raise HTTPException(404, f"no benchmark {body.benchmark_id!r}; build one with POST /api/evolve/benchmarks")

        def work() -> JobInfo:
            seed = None
            if body.seed_tab is not None:
                with tabs.lock:
                    seed = copy.deepcopy(tabs.get(body.seed_tab).graph.to_dict())
            ecfg = to_evolution_config(cfg)
            sess = EvolveSession("", cfg, ecfg, entry, seed, body.name or "")
            title = f"Evolve {cfg.backend} ({cfg.max_generations} gens, pop {cfg.population_size}, {len(entry.samples)} samples)"
            config = {**cfg.model_dump(mode="json"), "benchmark_id": entry.id, "seed_tab": body.seed_tab}
            inputs = {"benchmark_id": entry.id, "benchmark": entry.config.model_dump(mode="json"),
                      "samples": len(entry.samples), "seed_tab": body.seed_tab}
            try:
                return svc.start(body, sess, title, config, inputs)
            except EvolveBusy as exc:
                raise HTTPException(409, str(exc)) from None

        return await io(work)

    @app.get("/api/evolve", response_model=EvolveSessionList)
    def list_sessions() -> EvolveSessionList:
        out = []
        for s in svc.sessions():
            d = s.detail()
            out.append(EvolveSessionSummary(job_id=s.job_id, run_id=s.run_id, state=d.state, backend=d.backend,
                                            benchmark_id=d.benchmark_id, generation=d.generation,
                                            max_generations=d.max_generations, best_fitness=s.best_fitness(),
                                            stream_preview=f"evolve.preview:{s.job_id}"))
        return EvolveSessionList(sessions=out)

    @app.get("/api/evolve/{job_id}", response_model=EvolveDetail)
    def get_evolve(job_id: str) -> EvolveDetail:
        return session(job_id).detail()

    def live(job_id: str) -> EvolveSession:
        sess = session(job_id)
        if sess.terminal():
            raise HTTPException(409, f"evolution {job_id} already ended ({sess.state})")
        return sess

    @app.post("/api/evolve/{job_id}/pause", response_model=EvolveDetail)
    def pause(job_id: str) -> EvolveDetail:
        """Hold before the next candidate (in-flight candidates finish)."""
        sess = live(job_id)
        sess.pause_evt.set()
        return sess.detail()

    @app.post("/api/evolve/{job_id}/resume", response_model=EvolveDetail)
    def resume(job_id: str) -> EvolveDetail:
        sess = live(job_id)
        sess.pause_evt.clear()
        return sess.detail()

    @app.post("/api/evolve/{job_id}/stop", response_model=EvolveDetail)
    def stop(job_id: str) -> EvolveDetail:
        """Graceful early finish: stops before the next candidate, keeps the partial result and ends the job as
        ``succeeded`` with state ``stopped``. (``POST /api/jobs/{id}/cancel`` ends it as ``cancelled``; the partial
        result is kept as well.)"""
        sess = live(job_id)
        sess.request_stop()
        return sess.detail()

    @app.post("/api/evolve/{job_id}/burst", response_model=EvolveDetail)
    def burst(job_id: str, body: BurstBody | None = None) -> EvolveDetail:
        """Temporarily raise the mutation rate (backends without the hook ignore it)."""
        sess = live(job_id)
        b = body or BurstBody()
        with sess.backend_lock:
            if sess.backend is None:
                raise HTTPException(409, "the backend is not initialised yet")
            sess.backend.trigger_mutation_burst(multiplier=b.multiplier, generations=b.generations)
        return sess.detail()

    # -- candidates --------------------------------------------------------------------------------------------

    @app.get("/api/evolve/{job_id}/candidates/{k}", response_model=CandidateFull)
    def get_candidate(job_id: str, k: str) -> CandidateFull:
        """One candidate with its graph document (``k`` = id or ``champion``)."""
        full = session(job_id).full(cand_id(k))
        if full is None:
            raise HTTPException(404, "no such candidate" if k != "champion" else "no champion yet")
        return full

    def tab_detail(tab_id: str) -> TabDetail:
        d = tabs.detail(tab_id)
        reason = engine.vision.sources.get(d.source.kind)
        d.source_status = "unknown source" if reason is None else (reason.unavailable() or "")
        return d

    @app.post("/api/evolve/{job_id}/candidates/{k}/to-vision", response_model=TabDetail)
    async def to_vision(job_id: str, k: str, body: ToVisionBody | None = None) -> TabDetail:
        """Candidate -> Vision tab. Default: a **new** tab (409 when ``MAX_TABS`` tabs are open). ``mode=replace``
        overwrites ``target_tab`` and requires ``target_tab`` and ``base_rev``; it goes through the validated graph PUT
        path, so a stale ``base_rev`` is a 409 and an invalid graph a 422 that leaves the tab untouched."""
        body = body or ToVisionBody()
        sess = session(job_id)
        cid, graph, _ops = need_cand(sess, k)
        st = sess.stored(cid)

        def work() -> TabDetail:
            if body.mode == "new_tab":
                if body.target_tab is not None or body.base_rev is not None:
                    raise HTTPException(422, "target_tab/base_rev only apply to mode=replace")
                if len(tabs.ids()) >= MAX_TABS:
                    raise HTTPException(409, f"{MAX_TABS} tabs are open; close one or replace an existing tab")
                lenient = validate_graph_dict(graph.to_dict(), None, check_params=False)  # like an import: loads as-is
                lenient.set_source_mode(KIND_TO_MODE["sim.left"])  # evolved graphs say "studio", often empty: show a live cam
                name = body.name or f"Evolved g{st.generation if st else 0} #{cid}"
                try:
                    tab = tabs.add(name, graph=lenient)
                except GraphError as exc:  # lost a race for the last free slot
                    raise HTTPException(409, "; ".join(exc.errors)) from None
                return tab_detail(tab.id)
            if body.target_tab is None or body.base_rev is None:
                raise HTTPException(422, "mode=replace needs target_tab and base_rev (replacing is never implicit)")
            with tabs.lock:
                kind = tabs.get(body.target_tab).source.kind
            if kind in KIND_TO_MODE:  # the tab keeps its source, as a preset load into a tab does
                graph.set_source_mode(KIND_TO_MODE[kind])
            tabs.put_graph(body.target_tab, graph.to_dict(), body.base_rev)
            if body.name:
                tabs.update(body.target_tab, name=body.name)
            return tab_detail(body.target_tab)

        return await io(work)

    @app.post("/api/evolve/{job_id}/candidates/{k}/cpp")
    async def candidate_cpp(job_id: str, k: str) -> Response:
        """The candidate as standalone C++20 (``export_graph_to_cpp``)."""
        cid, graph, _ops = need_cand(session(job_id), k)

        def work() -> str:
            return export_graph_to_cpp(graph)

        code = await io(work)
        return Response(code, media_type="text/x-c++src; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="evolved_{job_id}_{cid}.cpp"'})

    @app.post("/api/evolve/{job_id}/candidates/{k}/save", response_model=PresetSaved)
    async def save_candidate(job_id: str, k: str, body: SaveCandidateBody) -> PresetSaved:
        """Write the graph to ``assets/vision_pipelines/<name>.json`` (the legacy desktop UI file format). 409 when the file
        exists and ``overwrite`` is false."""
        _cid, graph, _ops = need_cand(session(job_id), k)

        def work() -> PresetSaved:
            try:
                name = _clean_name(body.name)
                p = resolve_allowed(str(engine.root_dir.joinpath(*PIPELINES_DIR) / f"{name}.json"), allowed_roots())
            except PathNotAllowed as exc:
                raise HTTPException(403, str(exc)) from None
            if p.exists() and not body.overwrite:
                raise HTTPException(409, f"{p.name} exists; pass overwrite=true to replace it")
            save_vision_graph(graph, p)
            return PresetSaved(name=p.stem, path=str(p.relative_to(engine.root_dir.resolve())))

        return await io(work)

    # -- preview -----------------------------------------------------------------------------------------------

    @app.get("/api/evolve/{job_id}/preview", response_model=PreviewState)
    def get_preview(job_id: str) -> PreviewState:
        st = svc.preview_state(session(job_id).job_id)
        if st is None:
            raise HTTPException(404, f"no evolution {job_id!r}")
        return st

    @app.put("/api/evolve/{job_id}/preview", response_model=PreviewState)
    def put_preview(job_id: str, body: PreviewSelect) -> PreviewState:
        """Select the candidate (omit for the champion, which the preview then follows) and benchmark sample shown on
        the ``evolve.preview:<job>`` stream."""
        session(job_id)
        try:
            st = svc.select_preview(job_id, body.cand, body.sample)
        except IndexError as exc:
            raise HTTPException(422, str(exc)) from None
        except KeyError:
            raise HTTPException(404, f"no candidate {body.cand}") from None
        if st is None:
            raise HTTPException(404, f"no evolution {job_id!r}")
        return st
