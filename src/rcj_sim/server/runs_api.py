"""REST routes for the runs store."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from .runs import RunRecord, RunStore
from .schemas.common import DeleteResult, RunMetricsResponse


class RunPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    tags: list[str] | None = None
    notes: str | None = None


def register_runs(app: FastAPI, store: RunStore) -> None:
    def _get(run_id: str) -> RunRecord:
        try:
            return store.get(run_id)
        except KeyError:
            raise HTTPException(404, f"unknown run {run_id!r}") from None

    @app.get("/api/runs", response_model=list[RunRecord])
    def list_runs(kind: str | None = None, tag: str | None = None, q: str | None = None) -> list[RunRecord]:
        return store.list(kind=kind, tag=tag, q=q)

    @app.get("/api/runs/{run_id}", response_model=RunRecord)
    def get_run(run_id: str) -> RunRecord:
        return _get(run_id)

    @app.patch("/api/runs/{run_id}", response_model=RunRecord)
    def patch_run(run_id: str, patch: RunPatch) -> RunRecord:
        _get(run_id)
        return store.update(run_id, **patch.model_dump(exclude_none=True))

    @app.delete("/api/runs/{run_id}", response_model=DeleteResult)
    def delete_run(run_id: str) -> DeleteResult:
        _get(run_id)
        try:
            store.delete(run_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        return DeleteResult(id=run_id)

    @app.get("/api/runs/{run_id}/metrics", response_model=RunMetricsResponse)
    def run_metrics(run_id: str, since: int = 0) -> RunMetricsResponse:
        """Metric lines after line offset ``since``; pass ``next`` back as ``since`` to poll incrementally."""
        _get(run_id)
        rows, nxt = store.metrics(run_id, max(0, since))
        return RunMetricsResponse(id=run_id, metrics=rows, next=nxt)

    @app.get("/api/runs/{run_id}/artifacts/{path:path}", response_class=FileResponse, responses={200: {"content": {"application/octet-stream": {}}}})
    def run_artifact(run_id: str, path: str) -> FileResponse:
        """Serve one file from ``runs/<id>/artifacts/`` (the path may not leave that directory)."""
        _get(run_id)
        root = (store.run_dir(run_id) / "artifacts").resolve()
        if not path or "\x00" in path:
            raise HTTPException(404, "no such artifact")
        p = (root / path).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            raise HTTPException(404, "no such artifact")
        return FileResponse(p, headers={"Cache-Control": "private, max-age=3600"})
