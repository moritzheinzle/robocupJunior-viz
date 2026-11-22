"""FastAPI application factory."""

from __future__ import annotations

import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from .. import __version__
from .engine import ROOT_DIR, Engine
from .jobs_api import register_jobs
from .ws import register_ws


@lru_cache(maxsize=1)
def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def create_app(
    engine: Engine,
    *,
    manage_engine: bool = False,
    state_dir: Path | None = None,
    runs_dir: Path | None = None,
    live_api: bool = False,
    token: str | None = None,
    dev: bool = False,
) -> FastAPI:
    """Build the app around ``engine``. With ``manage_engine`` the app starts/stops it in its lifespan."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if manage_engine and not engine.running:
            engine.start()
        try:
            yield
        finally:
            if manage_engine:
                engine.stop()

    app = FastAPI(title="rcj-sim-web", version=__version__, lifespan=lifespan)
    app.state.engine = engine
    app.state.state_dir = state_dir
    app.state.runs_dir = runs_dir
    # TODO(P0.x): --live-api exposes the legacy HTTP API and --token guards the server; no-ops for now.
    app.state.live_api = live_api
    app.state.token = token

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {
            "version": __version__,
            "git_sha": git_sha(),
            "gl": engine.gl_info.as_dict(),
            "gl_backend": engine.gl_info.backend,
            "maze": str(engine.maze_path),
        }

    register_ws(app, engine)
    register_jobs(app, engine, dev=dev)
    return app
