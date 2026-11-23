"""REST routes for the runs store."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from concurrent.futures import Executor
from typing import TypeVar

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, field_validator

from . import runs_query as rq
from .runs import RunRecord, RunStore
from .schemas.common import DeleteResult, RunMetricsResponse
from .schemas.vision_events import VisionEventsResponse
from .vision_events import load_run_vision_events
from .schemas.runs import (
    ArtifactInfo,
    CompareMetrics,
    CompareRequest,
    CompareResult,
    CompareRun,
    ConfigDiffEntry,
    MetricsInfo,
    RunDetail,
    RunListItem,
    RunPage,
    RunRef,
)

T = TypeVar("T")

MAX_COMPARE = 4
MAX_TAGS = 32
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


class RunPatch(BaseModel):
    """Editable metadata. Names are 1-200 chars, tags 1-40 chars (max 32, deduplicated), notes up to 20000 chars."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    tags: list[str] | None = None
    notes: str | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip()
        if not v or len(v) > 200 or _CTRL.search(v) or "\n" in v:
            raise ValueError("name must be 1-200 characters on a single line")
        return v

    @field_validator("tags")
    @classmethod
    def _tags(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        out: list[str] = []
        for t in v:
            t = t.strip()
            if not t or len(t) > 40 or _CTRL.search(t) or "\n" in t:
                raise ValueError("tags must be 1-40 characters on a single line")
            if t not in out:
                out.append(t)
        if len(out) > MAX_TAGS:
            raise ValueError(f"at most {MAX_TAGS} tags")
        return out

    @field_validator("notes")
    @classmethod
    def _notes(cls, v: str | None) -> str | None:
        if v is not None and (len(v) > 20000 or "\x00" in v):
            raise ValueError("notes must be at most 20000 characters")
        return v


def _item(r: RunRecord) -> RunListItem:
    return RunListItem(id=r.id, kind=r.kind, name=r.name, status=r.status, created=r.created, ended=r.ended,
                       tags=r.tags, parents=r.parents, summary=r.summary)


def _ref(r: RunRecord) -> RunRef:
    return RunRef(id=r.id, kind=r.kind, name=r.name, status=r.status, created=r.created)


def _encode_cursor(c: tuple[float, str]) -> str:
    return f"{c[0]!r}|{c[1]}"


def _decode_cursor(s: str) -> tuple[float, str]:
    try:
        created, rid = s.split("|", 1)
        return float(created), rid
    except ValueError:
        raise HTTPException(422, "invalid cursor") from None


def register_runs(app: FastAPI, store: RunStore, io_pool: Callable[[], Executor] | None = None) -> None:
    """``io_pool`` supplies the executor for file reads (the engine's shared io pool); default: the loop's."""

    async def io(fn: Callable[[], T]) -> T:
        return await asyncio.get_running_loop().run_in_executor(io_pool() if io_pool else None, fn)

    def _get(run_id: str) -> RunRecord:
        try:
            return store.get(run_id)
        except KeyError:
            raise HTTPException(404, f"unknown run {run_id!r}") from None

    @app.get("/api/runs", response_model=list[RunRecord])
    def list_runs(kind: str | None = None, tag: str | None = None, q: str | None = None, status: str | None = None) -> list[RunRecord]:
        """Every matching run, newest first, in full. Prefer ``/api/runs/page`` for a long history."""
        recs = store.list(kind=kind, tag=tag, q=q)
        return [r for r in recs if r.status == status] if status else recs

    @app.get("/api/runs/page", response_model=RunPage)
    def list_runs_page(
        kind: str | None = None,
        tag: str | None = None,
        status: str | None = None,
        q: str | None = None,
        limit: int = Query(50, ge=1, le=500),
        cursor: str | None = None,
    ) -> RunPage:
        """Lightweight, newest-first page straight from the in-memory index (no metrics are read)."""
        items, total, nxt = store.query(
            kind=kind, tag=tag, status=status, q=q, limit=limit, cursor=_decode_cursor(cursor) if cursor else None
        )
        return RunPage(items=[_item(r) for r in items], total=total, next_cursor=_encode_cursor(nxt) if nxt else None)

    @app.post("/api/runs/compare", response_model=CompareResult)
    async def compare_runs(req: CompareRequest) -> CompareResult:
        """Config diff (dotted paths) and metrics aligned on one x for 2-4 distinct runs."""
        if len(req.ids) < 2 or len(req.ids) > MAX_COMPARE:
            raise HTTPException(422, f"compare needs 2 to {MAX_COMPARE} runs, got {len(req.ids)}")
        if len(set(req.ids)) != len(req.ids):
            raise HTTPException(422, "duplicate run ids in compare request")
        recs = {rid: _get(rid) for rid in req.ids}
        dirs = {rid: store.run_dir(rid) for rid in req.ids}
        metrics = await io(lambda: rq.aligned_metrics(dirs, req.x, req.event, req.max_points))
        return CompareResult(
            runs=[CompareRun(**_ref(r).model_dump(exclude={"kind"}), kind=r.kind, summary=r.summary) for r in recs.values()],
            config_diff=[ConfigDiffEntry(**e) for e in rq.config_diff({rid: r.config for rid, r in recs.items()})],
            metrics=CompareMetrics(**metrics),
        )

    @app.get("/api/runs/{run_id}", response_model=RunDetail)
    async def get_run(run_id: str) -> RunDetail:
        rec = _get(run_id)
        d = store.run_dir(run_id)
        (arts, truncated), info = await io(lambda: (rq.list_artifacts(d / "artifacts"), rq.metrics_info(d)))
        known = {r.id: r for r in store.parents_of(run_id)}
        parents = [_ref(known[p]) if p in known else RunRef(id=p, missing=True) for p in rec.parents]
        return RunDetail(
            **rec.model_dump(),
            artifacts=[ArtifactInfo(**a) for a in arts],
            artifacts_truncated=truncated,
            parent_runs=parents,
            children=[_ref(c) for c in store.children_of(run_id)],
            metrics_info=MetricsInfo(**info),
        )

    @app.patch("/api/runs/{run_id}", response_model=RunRecord)
    def patch_run(run_id: str, patch: RunPatch) -> RunRecord:
        _get(run_id)
        return store.update(run_id, **patch.model_dump(exclude_none=True))

    @app.delete("/api/runs/{run_id}", response_model=DeleteResult)
    def delete_run(run_id: str, force: bool = False) -> DeleteResult:
        """Delete a finished run. 409 while it runs, and 409 listing ``dependents`` (child runs) unless ``force=true``."""
        _get(run_id)
        kids = [c.id for c in store.children_of(run_id)]
        if kids and not force:
            raise HTTPException(409, {"message": "run has dependent runs; retry with force=true to delete anyway", "dependents": kids})
        try:
            store.delete(run_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        return DeleteResult(id=run_id, dependents=kids)

    @app.get("/api/runs/{run_id}/metrics", response_model=RunMetricsResponse)
    async def run_metrics(run_id: str, since: int = 0) -> RunMetricsResponse:
        """Metric lines after line offset ``since``; pass ``next`` back as ``since`` to poll incrementally."""
        _get(run_id)
        rows, nxt = await io(lambda: store.metrics(run_id, max(0, since)))
        return RunMetricsResponse(id=run_id, metrics=rows, next=nxt)

    @app.get("/api/runs/{run_id}/artifacts/{path:path}", response_class=FileResponse, responses={200: {"content": {"application/octet-stream": {}}}})
    async def run_artifact(run_id: str, path: str) -> FileResponse:
        """Serve one file of ``runs/<id>/artifacts/`` with Range support (streamed in chunks, never loaded whole).

        The path may not leave that directory (``..``, absolute, backslashes, symlink escapes -> 404). HTML, SVG,
        JS and XML are sent as attachments; every response carries ``nosniff`` and a sandbox CSP."""
        rec = _get(run_id)
        art_dir = store.run_dir(run_id) / "artifacts"
        try:
            p = await io(lambda: rq.resolve_artifact(art_dir, path))
        except rq.BadArtifactPath:
            raise HTTPException(404, "no such artifact") from None
        if p is None:
            raise HTTPException(404, "no such artifact")
        headers = {
            "Cache-Control": "private, no-cache" if rec.status == "running" else "private, max-age=3600",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox; default-src 'none'",
        }
        name = path.rsplit("/", 1)[-1]
        return FileResponse(
            p, media_type=rq.media_type(path), headers=headers, filename=name if rq.is_active_content(path) else None,
            content_disposition_type="attachment",
        )

    @app.get("/api/runs/{run_id}/vision-events", response_model=VisionEventsResponse)
    async def run_vision_events(run_id: str) -> VisionEventsResponse:
        _get(run_id)
        rdir = store.run_dir(run_id)
        events = await io(lambda: load_run_vision_events(rdir))
        return VisionEventsResponse(recording=False, run_id=run_id, events=events)

    @app.get("/api/runs/{run_id}/vision-events/{event_id}/image", response_class=FileResponse)
    async def run_vision_event_image(run_id: str, event_id: str) -> FileResponse:
        _get(run_id)
        safe_id = "".join(c for c in event_id if c.isalnum() or c in ("-", "_"))
        img_path = store.run_dir(run_id) / "vision_events" / f"{safe_id}.jpg"
        if not img_path.is_file():
            raise HTTPException(404, "no such vision event image")
        return FileResponse(img_path, media_type="image/jpeg")
