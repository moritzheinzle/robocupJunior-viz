"""Benchmark: pipelines x mazes x lighting presets as ONE cancellable GL-slice job that records a ``benchmark`` run.

The job holds the ``scene`` resource and loads every maze privately: the live maze, renderer, rig and robot are never
touched. Per maze it builds one eval scene (``build_eval_scene``), then per lighting preset runs one eval session with
all pipelines (``start_eval_session`` / ``step_eval_session``, in budgeted slices like ``eval_job``). Scoring is the
eval scorer's; ``core/benchmark.py`` only reshapes it. Result: ``artifacts/benchmark.json`` (``BenchmarkResult``),
one ``cell`` metric row per finished cell, read back through ``GET /api/benchmark/{run_id}``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from ..core.benchmark import LIGHTING_PRESETS, aggregate, cell_from_result, lighting_for
from ..core.maze_evaluator import (
    EvalCombo,
    build_eval_scene,
    drain_gl_errors,
    release_eval_scene,
    start_eval_session,
    step_eval_session,
)
from ..core.maze_schema import MazeData, load_maze
from .engine import Engine
from .eval_job import STEP_BUDGET_MS, ComboError, resolve_combos
from .jobs import JobContext, JobInfo, JobSpec, RunSpec
from .paths import PathNotAllowed, resolve_allowed
from .runs import RunStore
from .schemas.benchmark import (
    MAX_CELLS,
    BenchmarkOptions,
    MatrixBenchmarkRequest,
    BenchmarkResult,
    LightingPresetInfo,
    MAX_LIGHTING,
    MAX_MAZES,
    MAX_PIPELINES,
)
from .settings import SettingsStore
from .vision_tabs import VisionTabs


def validate_matrix(n_pipelines: int, n_mazes: int, n_lighting: int) -> int:
    """Number of cells (evaluations); raises ``ValueError`` with a user-facing message when the matrix is too big."""
    cells = n_pipelines * n_mazes * n_lighting
    if cells > MAX_CELLS:
        raise ValueError(
            f"{n_pipelines} pipelines x {n_mazes} mazes x {n_lighting} lighting = {cells} cells, the limit is {MAX_CELLS}; "
            "select fewer pipelines, mazes or lighting presets"
        )
    return cells


def make_benchmark_job(combos: list[EvalCombo], mazes: list[tuple[str, MazeData]], lighting_ids: list[str], req: MatrixBenchmarkRequest):
    def benchmark_job(ctx: JobContext, app: Any):
        run = ctx.run
        sessions = len(mazes) * len(lighting_ids)
        n = len(combos)
        cells: list[dict[str, Any]] = []
        if run is not None:
            run.update(inputs={"mazes": [m for m, _ in mazes], "lighting": lighting_ids, "pipelines": [c.name for c in combos]})
        fisheye = copy.deepcopy(app.fisheye)
        done_sessions = 0
        for maze_id, maze in mazes:
            ctx.progress(done_sessions / sessions, f"Building scene: {maze.name}")
            yield
            drain_gl_errors()
            renderer, rig, aabbs = build_eval_scene(app.ctx, maze)
            try:
                yield
                for lid in lighting_ids:
                    sess = start_eval_session(
                        maze=maze,
                        combos=copy.deepcopy(combos),
                        renderer=renderer,
                        rig=rig,
                        wall_aabbs=aabbs,
                        lighting=lighting_for(lid),
                        fisheye=copy.deepcopy(fisheye),
                        max_sim_s=req.max_sim_s,
                        cam_hz=req.cam_hz,
                    )
                    seen: set[str] = set()
                    while not sess.done:
                        step_eval_session(sess, budget_ms=STEP_BUDGET_MS)
                        for res in sess.results:
                            if res.combo_name not in seen:
                                seen.add(res.combo_name)
                                cell = cell_from_result(res, maze_id, lid)
                                cells.append(cell)
                                ctx.metric(event="cell", **{k: v for k, v in cell.items() if k != "victims"})
                        idx = min(sess.combo_idx, n - 1)
                        part = (len(seen) + (sess.active_step / max(1, sess.total_steps) if len(seen) < n else 0.0)) / n
                        ctx.progress(
                            (done_sessions + part) / sessions,
                            f"{maze.name} / {LIGHTING_PRESETS[lid][0]}: {combos[idx].name} ({len(cells)}/{sessions * n})",
                        )
                        ctx.check_cancelled()
                        yield
                    done_sessions += 1
            finally:
                release_eval_scene(app.ctx, renderer, rig)
        leaderboard = aggregate(cells)
        result = BenchmarkResult(
            run_id=run.id if run is not None else "",
            pipelines=[c.name for c in combos],
            mazes=[m for m, _ in mazes],
            lighting=lighting_ids,
            max_sim_s=req.max_sim_s,
            leaderboard=leaderboard,
            cells=cells,
        ).model_dump(mode="json")
        if run is not None:
            run.write_json("benchmark.json", result)
        best = leaderboard[0] if leaderboard else None
        return {
            "cells": len(cells),
            "best": best["pipeline"] if best else None,
            "best_f1": best["f1"]["mean"] if best else None,
            "ranking": [{"pipeline": a["pipeline"], "f1": a["f1"]["mean"]} for a in leaderboard],
        }

    return benchmark_job


def register_benchmark(
    app: FastAPI,
    engine: Engine,
    runs: RunStore,
    settings: SettingsStore | None = None,
    tabs: VisionTabs | None = None,
    allowed_roots: Callable[[], Iterable[Path]] | None = None,
) -> None:
    roots = allowed_roots or (lambda: [engine.root_dir / "assets"])

    @app.get("/api/benchmark/options", response_model=BenchmarkOptions)
    def options() -> BenchmarkOptions:
        return BenchmarkOptions(
            lighting=[LightingPresetInfo(id=k, name=v[0], description=v[1]) for k, v in LIGHTING_PRESETS.items()],
            max_cells=MAX_CELLS,
            max_pipelines=MAX_PIPELINES,
            max_mazes=MAX_MAZES,
            max_lighting=MAX_LIGHTING,
        )

    @app.post("/api/benchmark", response_model=JobInfo)
    def start(body: MatrixBenchmarkRequest) -> JobInfo:
        lighting = list(dict.fromkeys(body.lighting))
        for lid in lighting:
            if lid not in LIGHTING_PRESETS:
                raise HTTPException(422, f"unknown lighting preset {lid!r}")
        paths = list(dict.fromkeys(body.mazes))
        try:
            combos = resolve_combos(engine.root_dir, list(dict.fromkeys(body.pipelines)), body.speed, tabs=tabs, roots=roots())
        except KeyError as exc:
            raise HTTPException(422, f"unknown pipeline {exc.args[0]!r}") from None
        except ComboError as exc:
            raise HTTPException(422, str(exc)) from None
        try:
            cells = validate_matrix(len(combos), len(paths), len(lighting))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        mazes: list[tuple[str, MazeData]] = []
        for p in paths:
            try:
                mazes.append((p, load_maze(resolve_allowed(p, roots(), base=engine.root_dir))))
            except PathNotAllowed as exc:
                raise HTTPException(422, str(exc)) from None
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                raise HTTPException(422, f"cannot load maze {p!r}: {exc}") from None
        config = {**body.model_dump(), "pipelines": [c.name for c in combos], "sources": [{"combo": c.name, **c.source} for c in combos], "cells": cells}
        spec = JobSpec(
            kind="benchmark",
            title=f"Benchmark ({cells} cells)",
            params=config,
            executor="gl",
            resources={"scene"},
            run=RunSpec(kind="benchmark", name=f"Benchmark ({len(combos)} pipelines)", config=config),
        )
        return engine.jobs.submit(spec, make_benchmark_job(combos, mazes, lighting, body))

    @app.get("/api/benchmark/{run_id}", response_model=BenchmarkResult)
    def result(run_id: str) -> BenchmarkResult:
        try:
            run_dir = runs.run_dir(run_id)
        except KeyError:
            raise HTTPException(404, f"unknown run {run_id!r}") from None
        path = run_dir / "artifacts" / "benchmark.json"
        if not path.is_file():
            raise HTTPException(404, f"run {run_id} has no benchmark result (still running, cancelled or failed)")
        return BenchmarkResult.model_validate_json(path.read_text(encoding="utf-8"))
