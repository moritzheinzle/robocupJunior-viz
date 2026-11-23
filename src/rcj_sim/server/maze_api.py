"""Maze service + REST (chunk B1): list/load/edit/export/generate mazes without blocking the engine thread.

Loading or applying a maze is a ``thread`` job holding the ``scene`` resource: parse + validate +
``AppContext.prepare_scene`` run on the io pool, then only ``upload_scene`` (GPU buffers/textures + swap) runs on
the engine thread. After the swap ``maze.changed`` is published on the ``events`` topic as
``{kind: "maze.changed", maze_rev, name, path, cols, rows, levels, victims}`` and the arena streams re-render
(the render signature is invalidated by ``upload_scene``). Job results are readable at ``GET /api/maze/jobs/{id}``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, TypeVar

from fastapi import FastAPI, HTTPException

from ..core.app_context import AppContext
from ..core.maze_generator import generate_rcjmaze_2027, maze_data_to_rcjmaze_2027, save_rcjmaze_json
from ..core.maze_rules import validate_maze
from ..core.maze_schema import MazeData, load_maze, maze_data_to_v1_dict, maze_format, maze_from_dict
from .engine import Engine
from .jobs import JobContext, JobInfo, JobSpec
from .maze_convert import doc_to_maze, generator_config, issue_dto, maze_to_doc
from .paths import PathNotAllowed, resolve_allowed
from .schemas.maze import (
    IssueDto,
    MazeApplyResponse,
    MazeDoc,
    MazeExport,
    MazeExportResult,
    MazeGenerate,
    MazeInfo,
    MazeIssues,
    MazeJobResult,
    MazeList,
    MazePath,
    MazePut,
    MazeState,
    MazeValidate,
)
from .settings import SettingsStore

T = TypeVar("T")
CALL_TIMEOUT_S = 15.0
UPLOAD_TIMEOUT_S = 60.0
TOPIC = "events"


def _looks_like_maze(data: Any) -> bool:
    return isinstance(data, dict) and (
        ("format_version" in data and "environment" in data) or ("grid" in data and "tiles" in data)
    )


class MazeService:
    def __init__(
        self, engine: Engine, settings: SettingsStore, state_dir: Path | None, roots: Callable[[], list[Path]]
    ) -> None:
        self.engine = engine
        self.settings = settings
        self.user_dir = (state_dir / "mazes") if state_dir else None
        self.roots = roots
        self.current_path: str | None = str(self.rel(engine.maze_path)) if getattr(engine, "maze_path", None) else None
        self._info_cache: dict[tuple[str, int, int], MazeInfo] = {}

    # -- paths -----------------------------------------------------------------------------------

    def rel(self, p: Path) -> str:
        root = self.engine.root_dir.resolve()
        try:
            return str(p.resolve().relative_to(root))
        except ValueError:
            return str(p.resolve())

    def resolve(self, path: str, *, for_write: bool = False) -> Path:
        base = (self.user_dir if for_write and self.user_dir else None) or self.engine.root_dir
        try:
            return resolve_allowed(path, self.roots(), base=base)
        except PathNotAllowed as exc:
            raise HTTPException(403, str(exc)) from None

    # -- listing ---------------------------------------------------------------------------------

    def _info(self, p: Path, source: str) -> MazeInfo | None:
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
        hit = self._info_cache.get(key)
        if hit is not None:
            return hit
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not _looks_like_maze(data):
            return None
        info = MazeInfo(path=self.rel(p), name=p.stem, source=source, format=maze_format(data), size_bytes=st.st_size)  # type: ignore[arg-type]
        try:
            m = maze_from_dict(data)
            info.name = m.name
            info.cols, info.rows = m.cols, m.rows
            info.levels = m.max_level + 1
            info.victims = len(m.victims)
        except Exception as exc:  # noqa: BLE001
            info.error = f"{type(exc).__name__}: {exc}"
        self._info_cache[key] = info
        return info

    def list_mazes(self) -> list[MazeInfo]:
        out: list[MazeInfo] = []
        for src, d in (("assets", self.engine.root_dir / "assets"), ("user", self.user_dir)):
            if d is None or not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.is_file() and (p.suffix == ".json" or p.suffix == ".rcjmaze"):
                    info = self._info(p, src)
                    if info is not None:
                        out.append(info)
        return out

    # -- apply (prepare on the io pool, upload on the engine thread) -------------------------------

    def apply_fn(self, get_maze: Callable[[JobContext], MazeData], path: str | None, *, persist: bool) -> Callable[..., Any]:
        def fn(ctx: JobContext) -> dict[str, Any]:
            ctx.progress(0.05, "parsing")
            maze = get_maze(ctx)
            ctx.check_cancelled()
            return self.apply_maze(ctx, maze, path, persist=persist)

        return fn

    def apply_maze(self, ctx: JobContext, maze: MazeData, path: str | None, *, persist: bool) -> dict[str, Any]:
        issues = [issue_dto(i) for i in validate_maze(maze)]
        wall_i, alu_i, floor_i = self.settings.get().arena.scene.indices()
        presets = dict(floor_preset_idx=floor_i, wall_preset_idx=wall_i, alu_preset_idx=alu_i)
        app: AppContext = ctx.on_gl(lambda a: a).result(CALL_TIMEOUT_S)
        ctx.progress(0.15, "preparing meshes and textures")
        prep = app.prepare_scene(maze, **presets)
        ctx.check_cancelled()
        ctx.progress(0.8, "uploading")

        def upload(a: AppContext) -> tuple[int, float]:
            t0 = time.perf_counter()
            a.upload_scene(prep, reset_robot=True, **presets)
            self.engine.replay_playing = False
            self.engine.replay_idx = 0
            rev = self.engine.arena.note_maze(a.maze)
            self.engine.maze_status = f"Loaded: {maze.name}"
            return rev, (time.perf_counter() - t0) * 1000.0

        rev, upload_ms = ctx.on_gl(upload).result(UPLOAD_TIMEOUT_S)
        self.current_path = path
        ctx.log(f"maze {maze.name!r} uploaded in {upload_ms:.1f} ms (rev {rev})")
        self.engine.topics.publish(
            TOPIC,
            {
                "kind": "maze.changed", "maze_rev": rev, "name": maze.name, "path": path,
                "cols": maze.cols, "rows": maze.rows, "levels": maze.max_level + 1, "victims": len(maze.victims),
            },
            retain=False, coalesce=False,
        )
        if persist and path:
            try:
                self.settings.apply_patch({"arena": {"last_maze": path}})
            except Exception:  # noqa: BLE001
                ctx.log("could not persist arena.last_maze", "warning")
        self.engine.wake()
        return {"maze_rev": rev, "issues": issues, "applied": True, "upload_ms": upload_ms, "doc": None}


def register_maze(
    app: FastAPI, engine: Engine, settings: SettingsStore, state_dir: Path | None, roots: Callable[[], list[Path]]
) -> MazeService:
    svc = MazeService(engine, settings, state_dir, roots)
    jobs = engine.jobs

    def call(fn: Callable[[AppContext], T]) -> T:
        try:
            return engine.call(fn).result(CALL_TIMEOUT_S)
        except FutureTimeout:
            raise HTTPException(504, "engine did not answer in time") from None
        except RuntimeError as exc:
            if "not running" in str(exc) or "stopped" in str(exc):
                raise HTTPException(503, str(exc)) from None
            raise

    def to_maze(doc: MazeDoc) -> MazeData:
        try:
            return doc_to_maze(doc)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(422, f"invalid maze document: {exc}") from None

    def submit(kind: str, title: str, fn: Callable[..., Any], params: dict[str, Any]) -> JobInfo:
        return jobs.submit(JobSpec(kind=kind, title=title, params=params, resources={"scene"}), fn)

    @app.get("/api/mazes", response_model=MazeList)
    def list_mazes() -> MazeList:
        return MazeList(mazes=svc.list_mazes(), current=svc.current_path)

    @app.get("/api/maze", response_model=MazeState)
    def get_maze() -> MazeState:
        """The maze that is live in the arena as an editable :class:`MazeDoc`."""
        maze, rev = call(lambda a: (a.maze, engine.arena.note_maze(a.maze)))
        return MazeState(maze_rev=rev, path=svc.current_path, doc=maze_to_doc(maze))

    @app.post("/api/maze/load", response_model=JobInfo)
    def load(body: MazePath) -> JobInfo:
        p = svc.resolve(body.path)
        if not p.is_file():
            raise HTTPException(404, f"{body.path}: not found")
        rel = svc.rel(p)

        def get(_ctx: JobContext) -> MazeData:
            try:
                return load_maze(p)
            except Exception as exc:  # bad JSON / schema
                raise ValueError(f"{body.path}: {exc}") from exc

        return submit("maze.load", f"Load maze {p.name}", svc.apply_fn(get, rel, persist=True), {"path": rel})

    @app.put("/api/maze", response_model=MazeApplyResponse)
    def put_maze(body: MazePut) -> MazeApplyResponse:
        """Apply an edited document: validates (issues are returned, errors do not block) and rebuilds the arena."""
        maze = to_maze(body.doc)
        issues = [issue_dto(i) for i in validate_maze(maze)]
        if not body.rebuild:
            return MazeApplyResponse(issues=issues)
        job = submit("maze.apply", f"Apply maze {maze.name}", svc.apply_fn(lambda _c: maze, None, persist=False), {})
        return MazeApplyResponse(job=job, issues=issues)

    @app.post("/api/maze/validate", response_model=MazeIssues)
    def validate(body: MazeValidate) -> MazeIssues:
        return MazeIssues(issues=[issue_dto(i) for i in validate_maze(to_maze(body.doc))])

    @app.post("/api/maze/export", response_model=MazeExportResult)
    def export(body: MazeExport) -> MazeExportResult:
        maze = to_maze(body.doc) if body.doc is not None else call(lambda a: a.maze)
        p = svc.resolve(body.path, for_write=True)
        data = maze_data_to_rcjmaze_2027(maze) if body.format == "2027" else maze_data_to_v1_dict(maze)
        try:
            save_rcjmaze_json(data, p)
        except OSError as exc:
            raise HTTPException(500, f"{body.path}: {exc}") from None
        return MazeExportResult(
            path=svc.rel(p), format=body.format, issues=[issue_dto(i) for i in validate_maze(maze)]
        )

    @app.post("/api/maze/generate", response_model=JobInfo)
    def generate(body: MazeGenerate) -> JobInfo:
        """Generate on the io pool. The result (``GET /api/maze/jobs/{id}``) carries the new :class:`MazeDoc` and its
        issues; with ``load`` the maze is also uploaded to the arena (and ``maze.changed`` is published)."""
        cfg = generator_config(body.config)

        def fn(ctx: JobContext) -> dict[str, Any]:
            ctx.progress(0.05, "generating")
            maze = maze_from_dict(generate_rcjmaze_2027(cfg))
            ctx.check_cancelled()
            doc = maze_to_doc(maze)
            if body.load:
                res = svc.apply_maze(ctx, maze, None, persist=False)
            else:
                res = {"maze_rev": None, "issues": [issue_dto(i) for i in validate_maze(maze)], "applied": False,
                       "upload_ms": None}
            res["doc"] = doc
            return res

        spec = JobSpec(
            kind="maze.generate", title=f"Generate maze {cfg.width}x{cfg.height} (seed {cfg.seed})",
            params=body.model_dump(), resources={"scene"} if body.load else set(),
        )
        return jobs.submit(spec, fn)

    @app.get("/api/maze/jobs/{job_id}", response_model=MazeJobResult)
    def job_result(job_id: str) -> MazeJobResult:
        try:
            info = jobs.info(job_id)
        except KeyError:
            raise HTTPException(404, f"unknown job {job_id!r}") from None
        res = jobs.result(job_id) if info.state == "succeeded" else None
        res = res or {}
        return MazeJobResult(
            job=info, maze_rev=res.get("maze_rev"), doc=res.get("doc"), issues=res.get("issues", []),
            applied=bool(res.get("applied")), upload_ms=res.get("upload_ms"),
        )

    return svc


__all__ = ["MazeService", "register_maze", "IssueDto"]
