"""REST routes for the job manager (and the ``--dev`` demo job launcher)."""

from __future__ import annotations

from typing import Any

from fastapi import Body, FastAPI, HTTPException

from .engine import Engine
from .jobs import JobInfo


def register_jobs(app: FastAPI, engine: Engine, *, dev: bool = False) -> None:
    jobs = engine.jobs

    def _ctx(job_id: str):
        try:
            return jobs.get_ctx(job_id)
        except KeyError:
            raise HTTPException(404, f"unknown job {job_id!r}") from None

    @app.get("/api/jobs", response_model=list[JobInfo])
    def list_jobs() -> list[JobInfo]:
        return jobs.list()

    @app.get("/api/jobs/{job_id}", response_model=JobInfo)
    def get_job(job_id: str) -> JobInfo:
        _ctx(job_id)
        return jobs.info(job_id)

    @app.post("/api/jobs/{job_id}/cancel", response_model=JobInfo)
    def cancel_job(job_id: str) -> JobInfo:
        _ctx(job_id)
        jobs.cancel(job_id)
        return jobs.info(job_id)

    @app.get("/api/jobs/{job_id}/log")
    def job_log(job_id: str, since: int = 0) -> dict[str, Any]:
        lines = _ctx(job_id).log_since(since)
        return {"id": job_id, "lines": lines, "last_seq": lines[-1]["seq"] if lines else since}

    if dev:
        from .jobs_demo import demo_spec

        @app.post("/api/dev/jobs/{kind}", response_model=JobInfo)
        def dev_job(kind: str, params: dict[str, Any] | None = Body(default=None)) -> JobInfo:
            try:
                spec, fn = demo_spec(kind, params)
            except KeyError:
                raise HTTPException(404, f"unknown demo job kind {kind!r}") from None
            return jobs.submit(spec, fn)
