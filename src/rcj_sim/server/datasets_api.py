"""Dataset explorer REST (chunk C3) on top of ``dataset/explorer.py``.

Everything that touches files runs on the shared io pool (``engine.jobs.io_pool()``). The grid draws from atlas PNGs
(``/atlas``: up to 1024 thumbnails per request, ETag + Cache-Control) instead of one request per thumbnail.
Mutations publish ``{kind: "datasets.changed", name, op}`` on the ``events`` topic; so does every finished
generation job (``dataset.*`` kinds).
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import asdict
from typing import Any, TypeVar

import cv2
from fastapi import FastAPI, HTTPException, Query, Request, Response

from ..dataset.explorer import (
    Dataset,
    DatasetError,
    DatasetNotFound,
    DatasetStore,
    StaleRevision,
    atlas_png,
)
from .engine import Engine
from .jobs import JobInfo, JobSpec
from .schemas.data import DatasetInfo, DeleteBody, MutationResult, RelabelBody, SamplePage, SampleRow

T = TypeVar("T")
MAX_PAGE = 1000
MAX_ATLAS = 1024
IMMUTABLE = "private, max-age=31536000, immutable"
REVALIDATE = "private, no-cache"


def _summary_dict(s: Any) -> dict[str, Any]:
    d = asdict(s)
    d["size"] = list(d["size"]) if d["size"] else None
    return d


def _info(ds: Dataset) -> DatasetInfo:
    return DatasetInfo(**_summary_dict(ds.summary()))


def _classes(cls: str | None) -> list[str] | None:
    return [c for c in cls.split(",") if c] if cls else None


def register_datasets(app: FastAPI, engine: Engine) -> DatasetStore:
    store = DatasetStore(engine.root_dir / "datasets")

    async def io(fn: Callable[[], T]) -> T:
        try:
            return await asyncio.get_running_loop().run_in_executor(engine.jobs.io_pool(), fn)
        except DatasetNotFound as exc:
            raise HTTPException(404, str(exc)) from None
        except StaleRevision as exc:
            raise HTTPException(409, str(exc)) from None
        except DatasetError as exc:
            raise HTTPException(422, str(exc)) from None

    def changed(name: str, op: str) -> None:
        engine.topics.publish("events", {"kind": "datasets.changed", "name": name, "op": op}, retain=False, coalesce=False)

    def on_job_finished(info: JobInfo, spec: JobSpec, _result: Any) -> None:
        if info.kind.startswith("dataset.") and info.state == "succeeded":
            from pathlib import Path

            name = Path(str(spec.params.get("out_dir", ""))).name
            if name:
                store.forget(name)
                changed(name, "generated")

    engine.jobs.finish_listeners.append(on_job_finished)

    @app.get("/api/datasets", response_model=list[DatasetInfo])
    async def list_datasets() -> list[DatasetInfo]:
        """Directories under ``datasets/`` that hold a ``metadata.jsonl`` or ``dataset.npz``."""
        return await io(lambda: [DatasetInfo(**_summary_dict(s)) for s in store.list()])

    @app.get("/api/datasets/{name}", response_model=DatasetInfo)
    async def get_dataset(name: str) -> DatasetInfo:
        return await io(lambda: _info(store.get(name)))

    @app.get("/api/datasets/{name}/samples", response_model=SamplePage)
    async def list_samples(
        name: str,
        offset: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=MAX_PAGE),
        label: str | None = Query(None, alias="class", description="class filter, comma separated"),
        q: str | None = None,
    ) -> SamplePage:
        """Metadata rows of the samples matching the filter (``id`` = position in the dataset)."""

        def work() -> SamplePage:
            ds = store.get(name)
            ids = ds.select(_classes(label), q)
            rows = [
                SampleRow(id=i, file=str(ds.records[i]["file"]), label=str(ds.records[i]["label"]), meta=ds.records[i])
                for i in ids[offset : offset + limit]
            ]
            return SamplePage(name=name, rev=ds.rev, total=len(ids), offset=offset, limit=limit, samples=rows)

        return await io(work)

    @app.get("/api/datasets/{name}/atlas", response_class=Response, responses={200: {"content": {"image/png": {}}}})
    async def atlas(
        request: Request,
        name: str,
        offset: int = Query(0, ge=0),
        limit: int = Query(256, ge=1, le=MAX_ATLAS),
        size: int = Query(64, ge=8, le=256, description="thumbnail cell size in px"),
        cols: int = Query(16, ge=1, le=64),
        label: str | None = Query(None, alias="class"),
        q: str | None = None,
        rev: str | None = Query(None, description="the dataset rev the client holds: makes the response immutable"),
    ) -> Response:
        """A PNG atlas of the filtered samples ``[offset, offset+limit)``, ``cols`` per row, cells of ``size`` px
        (row-major; ids come from ``/samples`` with the same filter). Cacheable: the ETag is derived from the dataset
        ``rev`` and the query; pass ``rev`` to get a far-future ``Cache-Control``."""

        def work() -> Response:
            ds = store.get(name)
            etag = '"' + hashlib.sha1(f"{ds.rev}|{name}|{offset}|{limit}|{size}|{cols}|{label}|{q}".encode()).hexdigest()[:20] + '"'
            cache = IMMUTABLE if rev == ds.rev else REVALIDATE
            if request.headers.get("if-none-match") == etag:
                return Response(status_code=304, headers={"ETag": etag, "Cache-Control": cache})
            ids = ds.select(_classes(label), q)
            page = ids[offset : offset + limit]
            png, w, h = atlas_png([ds.image(i) for i in page], size, cols)
            return Response(
                png,
                media_type="image/png",
                headers={
                    "ETag": etag,
                    "Cache-Control": cache,
                    "X-Dataset-Rev": ds.rev,
                    "X-Atlas-Count": str(len(page)),
                    "X-Atlas-Total": str(len(ids)),
                    "X-Atlas-Cols": str(min(cols, max(len(page), 1))),
                    "X-Atlas-Cell": str(size),
                    "X-Atlas-Size": f"{w}x{h}",
                },
            )

        return await io(work)

    @app.get("/api/datasets/{name}/samples/{sample_id}/image", response_class=Response, responses={200: {"content": {"image/png": {}}}})
    async def sample_image(request: Request, name: str, sample_id: int) -> Response:
        """The full-size sample as PNG at its native resolution."""

        def work() -> Response:
            ds = store.get(name)
            etag = '"' + hashlib.sha1(f"{ds.rev}|{name}|{sample_id}".encode()).hexdigest()[:20] + '"'
            if request.headers.get("if-none-match") == etag:
                return Response(status_code=304, headers={"ETag": etag, "Cache-Control": REVALIDATE})
            ok, buf = cv2.imencode(".png", ds.image(sample_id))
            if not ok:
                raise HTTPException(500, "png encode failed")
            return Response(buf.tobytes(), media_type="image/png", headers={"ETag": etag, "Cache-Control": REVALIDATE})

        return await io(work)

    @app.post("/api/datasets/{name}/relabel", response_model=MutationResult)
    async def relabel(name: str, body: RelabelBody) -> MutationResult:
        """Set ``label`` on the samples ``ids`` (moves their files; metadata and npz are rewritten)."""

        def work() -> MutationResult:
            ds = store.get(name)
            n = ds.relabel(body.ids, body.label, rev=body.rev)
            return MutationResult(changed=n, dataset=_info(ds))

        res = await io(work)
        if res.changed:
            changed(name, "relabel")
        return res

    @app.post("/api/datasets/{name}/delete", response_model=MutationResult)
    async def delete(name: str, body: DeleteBody) -> MutationResult:
        def work() -> MutationResult:
            ds = store.get(name)
            n = ds.delete(body.ids, rev=body.rev)
            return MutationResult(changed=n, dataset=_info(ds))

        res = await io(work)
        changed(name, "delete")
        return res

    return store
