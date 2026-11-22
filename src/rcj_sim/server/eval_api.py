"""REST routes for maze evaluation: combo discovery, start (a GL-slice job that records an ``eval`` run) and
loading a run's replay into the live arena. Results are read through the runs API
(``GET /api/runs/{id}``, ``/metrics``, ``/artifacts/{path}``)."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from ..core.app_context import AppContext
from .arena_api import install_replay
from .engine import Engine
from .eval_job import list_combos, make_eval_job, read_replay_npz, resolve_combos, slugify
from .jobs import JobInfo, JobSpec, RunSpec
from .runs import RunStore
from .schemas.arena import ReplayStatus
from .schemas.eval import EvalComboInfo, EvalCombosResponse, EvalRequest, ReplayFromRun


def register_eval(app: FastAPI, engine: Engine, runs: RunStore) -> None:
    @app.get("/api/eval/combos", response_model=EvalCombosResponse)
    def eval_combos() -> EvalCombosResponse:
        return EvalCombosResponse(combos=[EvalComboInfo(**c) for c in list_combos(engine.root_dir)])

    @app.post("/api/eval", response_model=JobInfo)
    def start_eval(body: EvalRequest) -> JobInfo:
        try:
            combos = resolve_combos(engine.root_dir, body.combos, body.speed)
        except KeyError as exc:
            raise HTTPException(422, f"unknown combo {exc.args[0]!r}") from None
        config = {**body.model_dump(), "names": [c.name for c in combos]}
        spec = JobSpec(
            kind="eval",
            title=f"Maze evaluation ({len(combos)} pipeline{'s' if len(combos) != 1 else ''})",
            params=config,
            executor="gl",
            run=RunSpec(kind="eval", name="Maze evaluation", config=config),
        )
        fn = make_eval_job(combos, body.max_sim_s, body.speed, body.cam_hz)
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
