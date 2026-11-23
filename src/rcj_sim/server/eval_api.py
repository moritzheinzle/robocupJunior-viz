"""REST routes for maze evaluation: combo discovery, start (a GL-slice job that records an ``eval`` run) and
loading a run's replay into the live arena. Results are read through the runs API
(``GET /api/runs/{id}``, ``/metrics``, ``/artifacts/{path}``)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from fastapi import FastAPI, HTTPException

from ..core.app_context import AppContext
from .arena_api import install_replay
from .engine import Engine
from .eval_job import (
    ComboError,
    EvalLive,
    check_ref,
    combo_info,
    extra_combo_infos,
    list_combos,
    make_eval_job,
    read_replay_npz,
    resolve_combos,
    slugify,
)
from .jobs import JobInfo, JobSpec, RunSpec
from .runs import RunStore
from .schemas.arena import ReplayStatus
from .schemas.eval import ComboCheck, EvalComboInfo, EvalCombosResponse, EvalMap, EvalRequest, ReplayFromRun
from .settings import SettingsStore
from .vision_tabs import VisionTabs


def register_eval(
    app: FastAPI,
    engine: Engine,
    runs: RunStore,
    settings: SettingsStore | None = None,
    tabs: VisionTabs | None = None,
    allowed_roots: Callable[[], Iterable[Path]] | None = None,
) -> None:
    live = EvalLive()
    roots = allowed_roots or (lambda: [engine.root_dir / "assets"])

    @app.get("/api/eval/combos", response_model=EvalCombosResponse)
    def eval_combos() -> EvalCombosResponse:
        combos = list_combos(engine.root_dir)
        if settings is not None:
            refs = settings.get().eval.extra_combos
            combos += extra_combo_infos(refs, engine.root_dir, roots(), tabs)
        return EvalCombosResponse(combos=[EvalComboInfo(**c) for c in combos])

    @app.post("/api/eval/combos/check", response_model=EvalComboInfo)
    def check_combo(body: ComboCheck) -> EvalComboInfo:
        """Validate a `file:<path>` (allowed roots only) or `tab:<id>` reference before it is added to the list."""
        try:
            cid, combo = check_ref(body.ref, engine.root_dir, roots(), tabs)
        except ComboError as exc:
            raise HTTPException(422, str(exc)) from None
        return EvalComboInfo(**combo_info(cid, combo))

    @app.get("/api/eval/live", response_model=EvalMap | None)
    def eval_live() -> EvalMap | None:
        """The running evaluation's live SLAM map (refreshed about 2x/s), or null when none runs."""
        return live.latest()

    @app.post("/api/eval", response_model=JobInfo)
    def start_eval(body: EvalRequest) -> JobInfo:
        try:
            combos = resolve_combos(engine.root_dir, body.combos, body.speed, tabs=tabs, roots=roots())
        except KeyError as exc:
            raise HTTPException(422, f"unknown combo {exc.args[0]!r}") from None
        except ComboError as exc:
            raise HTTPException(422, str(exc)) from None
        config = {**body.model_dump(), "names": [c.name for c in combos], "sources": [{"combo": c.name, **c.source} for c in combos]}
        spec = JobSpec(
            kind="eval",
            title=f"Maze evaluation ({len(combos)} pipeline{'s' if len(combos) != 1 else ''})",
            params=config,
            executor="gl",
            resources={"scene"},  # serialized against maze.load & co (a busy resource queues the job, no 409)
            run=RunSpec(kind="eval", name="Maze evaluation", config=config),
        )
        fn = make_eval_job(combos, body.max_sim_s, body.speed, body.cam_hz, live)
        return engine.jobs.submit(spec, fn)

    @app.post("/api/arena/replay/from-run", response_model=ReplayStatus)
    def replay_from_run(body: ReplayFromRun) -> ReplayStatus:
        try:
            run_dir = runs.run_dir(body.run_id)
        except KeyError:
            raise HTTPException(404, f"unknown run {body.run_id!r}") from None
        path = run_dir / "artifacts" / "combos" / slugify(body.combo) / "replay.npz"
        if not path.is_file():
            raise HTTPException(404, f"run {body.run_id} has no replay for {body.combo!r}")
        try:
            frames = read_replay_npz(path)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(422, f"unreadable replay: {exc}") from None
        if not frames:
            raise HTTPException(422, "replay is empty")

        def f(a: AppContext) -> ReplayStatus:
            return install_replay(engine, a, frames, body.play)

        try:
            return engine.call(f).result(15.0)
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from None
