"""FastAPI application factory."""

from __future__ import annotations

import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .. import __version__
from .engine import ROOT_DIR, Engine
from .jobs import JobInfo, JobSpec
from .jobs_api import register_jobs
from .live_api_service import DEFAULT_LIVE_API_PORT, LiveApiService
from .robot_api import register_robot
from .robot_service import RobotService
from .runs import RunStore, git_info
from .runs_api import register_runs
from .spa import WEB_DIST, register_spa
from .schemas.meta import BackendStats, GlInfo, Meta
from .stats import StatsSampler
from .schemas.ws import WsSchema, ws_schema_example
from .arena_api import register_arena
from .data_api import register_data
from .data_generate import register_data_generate
from .datasets_api import register_datasets
from .benchmark_api import register_benchmark
from .eval_api import register_eval
from .eval_debug_api import register_eval_debug
from .evolve_api import register_evolve
from .tester_api import register_tester
from .train_api import register_train
from .train_wizard import register_train_wizard
from .maze_api import register_maze
from .arena_apply import install_arena_settings
from .auth import AuthGuard, register_auth
from .settings import SettingsStore
from .settings_api import register_settings
from .vision_api import register_vision
from .vision_tabs import VisionTabs
from .ws import register_ws


@lru_cache(maxsize=1)
def git_sha() -> str:
    return git_info().sha


def create_app(
    engine: Engine,
    *,
    manage_engine: bool = False,
    state_dir: Path | None = None,
    runs_dir: Path | None = None,
    live_api: bool = False,
    live_api_port: int = DEFAULT_LIVE_API_PORT,
    token: str | None = None,
    dev: bool = False,
    web_dist: Path | None = None,
    file_roots: list[Path] | None = None,
    robot_ssh: Any = None,
    robot_scp: Any = None,
    robot_http: Any = None,
) -> FastAPI:
    """Build the app around ``engine``. With ``manage_engine`` the app starts/stops it in its lifespan.

    ``robot_ssh`` replaces the real ``ssh`` transport of the streamer actions and ``robot_scp`` the ``scp`` transport of the deploy job, ``robot_http`` the HTTP client factory used for calibration capture/push and
    the power action (tests inject fakes).
    """

    # No state dir: settings stay in memory. No runs dir: a throwaway temp dir (never writes into the repo).
    settings = SettingsStore(state_dir / "settings.json" if state_dir else None, engine.topics)
    runs = RunStore(runs_dir or Path(tempfile.mkdtemp(prefix="rcj-runs-")), engine.topics)
    runs.mark_interrupted()
    install_arena_settings(engine, settings)
    tabs = VisionTabs(state_dir / "vision_tabs.json" if state_dir else None, engine.topics, wake=engine.wake)

    def run_factory(spec: JobSpec, _info: JobInfo) -> Any:
        r = spec.run
        if r is None:
            return None
        return runs.create(r.kind, r.name or spec.title, config=r.config or spec.params, parents=r.parents, inputs=r.inputs)

    engine.jobs.run_factory = run_factory
    calib_root = state_dir / "calib_boards" if state_dir else None  # None: a throwaway temp dir
    robot = RobotService(engine, settings, ssh=robot_ssh, scp=robot_scp, http_factory=robot_http, calib_root=calib_root)

    engine.vision.attach_robot(robot)  # the CM5 Vision sources; selecting one never connects the robot
    live = LiveApiService(engine, port=live_api_port) if live_api else None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if manage_engine and not engine.running:
            engine.start()
        if live is not None:
            live.start()  # a bind failure is logged and reported in ``live.error``; the web server keeps running
        try:
            yield
        finally:
            if live is not None:
                live.stop()  # before the engine stops: no handler outlives the loop it feeds
            debug_view.shutdown()  # frees its private GL scene while the engine still runs
            robot.close()  # pollers first: they push into the engine's stream hub
            if manage_engine:
                engine.stop()
            settings.close()
            tabs.close()

    auth = AuthGuard(token)
    app = FastAPI(title="rcj-sim-web", version=__version__, lifespan=lifespan)
    if auth.enabled:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=[],
            allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    else:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    app.state.engine = engine
    app.state.state_dir = state_dir
    app.state.runs_dir = runs_dir
    app.state.settings = settings
    app.state.runs = runs
    app.state.robot = robot
    app.state.auth = auth
    app.state.live_api = live_api
    app.state.live_api_service = live
    app.state.token = token

    sampler = StatsSampler()

    @app.get("/api/meta", response_model=Meta)
    def meta() -> Meta:
        return Meta(
            version=__version__,
            git_sha=git_sha(),
            gl=GlInfo(**engine.gl_info.as_dict()),
            gl_backend=engine.gl_info.backend,
            maze=str(engine.maze_path),
            dev=dev,
        )

    @app.get("/api/stats", response_model=BackendStats)
    def stats() -> BackendStats:
        return sampler.sample(engine, runs)

    @app.get("/api/_schema/ws", response_model=WsSchema)
    def ws_schema() -> WsSchema:
        """Documentation endpoint: never called by the app, it only exists to put the WS models into OpenAPI."""
        raise NotImplementedError("Documentation-only schema route")

    register_auth(app, auth)
    register_ws(app, engine, settings, auth=auth)
    register_jobs(app, engine, dev=dev)
    register_settings(app, settings)

    def allowed_roots() -> list[Path]:
        root = engine.root_dir
        roots = [root / "assets", root / "configs", root / "models", *(file_roots or [])]
        roots += [p for p in (state_dir, runs_dir) if p is not None]
        return roots

    register_arena(app, engine, settings, allowed_roots, runs=runs)
    register_data(app, engine, settings)
    register_data_generate(app, engine, settings, tabs)
    dataset_store = register_datasets(app, engine)
    register_train(app, engine, settings, runs)
    tester_svc = register_tester(app, engine, runs, dataset_store)
    register_train_wizard(app, engine, settings, runs, dataset_store, tester_svc)
    register_vision(app, engine, tabs, allowed_roots, dataset_store)
    register_evolve(app, engine, tabs, allowed_roots)
    register_maze(app, engine, settings, state_dir, allowed_roots)
    register_runs(app, runs, lambda: engine.jobs.io_pool())
    register_eval(app, engine, runs, settings, tabs, allowed_roots)
    register_benchmark(app, engine, runs, settings, tabs, allowed_roots)
    debug_view = register_eval_debug(app, engine, runs)
    app.state.eval_debug = debug_view
    register_robot(app, robot, engine, runs, tabs)
    register_spa(app, web_dist if web_dist is not None else WEB_DIST)
    return app
