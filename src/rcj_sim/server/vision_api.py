"""Vision section REST (chunk E1): node catalog, tabs, graph PUT, param patch, sources, presets and C++ export.

Frames flow over the ``vision.src:<tab>`` / ``vision.out:<tab>`` streams (see ``vision_streams.py``); live slider
drags use the WebSocket ``patch`` message with ``target: "vision.node"``. Everything that takes the tab lock or the disk
runs on the shared io pool, never on the event loop or the engine thread.
"""

from __future__ import annotations

import asyncio
import copy
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TypeVar

from fastapi import FastAPI, HTTPException, Response

from ..vision.cpp_export import export_graph_to_cpp
from ..vision.graph import VisionGraph, load_vision_graph, save_vision_graph
from ..vision.graph_edit import GraphError, validate_graph_dict
from ..vision.nodes import NODE_REGISTRY
from ..vision.presets import VISION_PRESETS, build_preset_graph
from .engine import Engine
from .paths import PathNotAllowed, resolve_allowed
from .schemas.common import DeleteResult
from .schemas.vision import (
    GraphPut,
    NodeCatalog,
    NodeInfo,
    ParamPatch,
    ParamPatchResult,
    ParamSpecDto,
    PinInfo,
    PresetEntry,
    PresetList,
    PresetLoad,
    PresetSave,
    PresetSaved,
    SourceInfo,
    SourceList,
    TabCreate,
    TabDetail,
    TabList,
    TabUpdate,
)
from .vision_tabs import KIND_TO_MODE, StaleRevision, TabNotFound, VisionTabs

T = TypeVar("T")

PIPELINES_DIR = ("assets", "vision_pipelines")
_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def _clean_name(name: str) -> str:
    base = _NAME_RE.sub("_", name.strip()).strip(" .")
    if base.lower().endswith(".json"):
        base = base[:-5]
    if not base:
        raise HTTPException(422, "invalid name")
    return base


def node_catalog() -> NodeCatalog:
    return NodeCatalog(
        nodes=[
            NodeInfo(
                op=s.op, category=s.category, label=s.label,
                inputs=[PinInfo(name=n, pin_type=t) for n, t in s.inputs],
                outputs=[PinInfo(name=n, pin_type=t) for n, t in s.outputs],
                default_params=dict(s.default_params),
                params_spec={k: ParamSpecDto(**v) for k, v in s.params_spec.items()},
            )
            for s in NODE_REGISTRY.values()
        ]
    )


def register_vision(
    app: FastAPI, engine: Engine, tabs: VisionTabs, allowed_roots: Callable[[], Iterable[Path]], dataset_store: object = None
) -> None:
    engine.vision.attach(tabs, dataset_store)
    app.state.vision = tabs

    async def io(fn: Callable[[], T]) -> T:
        try:
            return await asyncio.get_running_loop().run_in_executor(engine.jobs.io_pool(), fn)
        except TabNotFound as exc:
            raise HTTPException(404, f"no tab {exc.args[0]!r}") from None
        except StaleRevision as exc:
            raise HTTPException(409, str(exc)) from None
        except GraphError as exc:
            raise HTTPException(422, detail=exc.errors) from None

    def detail(tab_id: str) -> TabDetail:
        d = tabs.detail(tab_id)
        reason = engine.vision.sources.get(d.source.kind)
        d.source_status = "unknown source" if reason is None else (reason.unavailable() or "")
        return d

    def pipelines_dir() -> Path:
        return engine.root_dir.joinpath(*PIPELINES_DIR)

    def resolve(name: str, *, must_exist: bool) -> Path:
        try:
            p = resolve_allowed(str(pipelines_dir() / f"{_clean_name(name)}.json"), allowed_roots())
        except PathNotAllowed as exc:
            raise HTTPException(403, str(exc)) from None
        if must_exist and not p.is_file():
            raise HTTPException(404, f"no pipeline {name!r}")
        return p

    # -- catalog / sources ----------------------------------------------------------------------------------

    @app.get("/api/vision/nodes", response_model=NodeCatalog)
    def nodes() -> NodeCatalog:
        """Every node op with its pins, default params and ``params_spec`` (type, range, step, enum labels)."""
        return node_catalog()

    @app.get("/api/vision/sources", response_model=SourceList)
    def sources() -> SourceList:
        """Frame sources a tab can use; not-live ones (robot or Live API not connected, stale) say why and what to do."""
        return SourceList(sources=[SourceInfo(**s) for s in engine.vision.sources.listing()])

    # -- tabs --------------------------------------------------------------------------------------------------

    @app.get("/api/vision/tabs", response_model=TabList)
    async def list_tabs() -> TabList:
        return await io(tabs.listing)

    @app.post("/api/vision/tabs", response_model=TabDetail)
    async def create_tab(body: TabCreate | None = None) -> TabDetail:
        """A new tab: a default pipeline, a clone of ``clone_from``, a built-in preset or an imported ``graph``."""
        body = body or TabCreate()

        def work() -> TabDetail:
            given = [x for x in (body.clone_from, body.graph, body.builtin_preset) if x is not None]
            if len(given) > 1:
                raise GraphError("give at most one of clone_from, graph, builtin_preset")
            graph: VisionGraph | None = None
            if body.graph is not None:
                graph = validate_graph_dict(body.graph, None, check_params=False)  # an import loads leniently
            elif body.builtin_preset is not None:
                if body.builtin_preset >= len(VISION_PRESETS):
                    raise GraphError(f"no builtin preset {body.builtin_preset}")
                graph = build_preset_graph(body.builtin_preset)
                graph.set_source_mode(KIND_TO_MODE["sim.left"])  # a new tab starts on the sim camera
            tab = tabs.add(body.name, graph=graph, clone_from=body.clone_from)
            return detail(tab.id)

        return await io(work)

    @app.get("/api/vision/tabs/{tab_id}", response_model=TabDetail)
    async def get_tab(tab_id: str) -> TabDetail:
        return await io(lambda: detail(tab_id))

    @app.delete("/api/vision/tabs/{tab_id}", response_model=DeleteResult)
    async def delete_tab(tab_id: str) -> DeleteResult:
        def work() -> DeleteResult:
            try:
                tabs.remove(tab_id)
            except GraphError as exc:  # the last tab stays
                raise HTTPException(409, str(exc)) from None
            return DeleteResult(id=tab_id)

        return await io(work)

    @app.patch("/api/vision/tabs/{tab_id}", response_model=TabDetail)
    async def update_tab(tab_id: str, body: TabUpdate) -> TabDetail:
        """Rename, change the source, pick the inspected node (``clear_inspect`` unsets it) or make the tab active."""

        def work() -> TabDetail:
            if body.source is not None and engine.vision.sources.get(body.source.kind) is None:
                raise GraphError(f"unknown source {body.source.kind!r}")
            tabs.update(tab_id, name=body.name, source=body.source, inspect_node=body.inspect_node,
                        clear_inspect=body.clear_inspect, active=body.active)
            return detail(tab_id)

        return await io(work)

    @app.put("/api/vision/tabs/{tab_id}/graph", response_model=TabDetail)
    async def put_graph(tab_id: str, body: GraphPut) -> TabDetail:
        """Replace the graph. 422 lists every problem (cycle, dangling link, unknown op, invalid *changed* param);
        params without a spec and unchanged legacy values are kept as they are. ``base_rev`` guards against stale edits."""

        def work() -> TabDetail:
            tabs.put_graph(tab_id, copy.deepcopy(body.graph), body.base_rev)
            return detail(tab_id)

        return await io(work)

    @app.patch("/api/vision/tabs/{tab_id}/nodes/{node_id}/params", response_model=ParamPatchResult)
    async def patch_param(tab_id: str, node_id: int, body: ParamPatch) -> ParamPatchResult:
        """Set one spec'd param (validated; a stale legacy key that overrides it is dropped). The WebSocket variant is
        ``patch {target:"vision.node"}`` for live drags."""
        return await io(lambda: ParamPatchResult(**tabs.patch_param(tab_id, node_id, body.key, body.value)))

    @app.post("/api/vision/tabs/{tab_id}/cpp")
    async def export_cpp(tab_id: str) -> Response:
        """The graph as standalone C++20 (``export_graph_to_cpp``), as a downloadable ``.cpp``."""

        def work() -> tuple[str, str]:
            with tabs.lock:
                tab = tabs.get(tab_id)
                graph = VisionGraph.from_dict(copy.deepcopy(tab.graph.to_dict()))
                name = tab.name
            return export_graph_to_cpp(graph), name

        code, name = await io(work)
        fname = (_NAME_RE.sub("_", name).strip(" .") or "pipeline") + ".cpp"
        return Response(code, media_type="text/x-c++src; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{fname}"'})

    # -- presets -----------------------------------------------------------------------------------------------

    @app.get("/api/vision/presets", response_model=PresetList)
    async def list_presets() -> PresetList:
        """Built-in presets plus the pipeline files in ``assets/vision_pipelines``."""

        def work() -> PresetList:
            out = [PresetEntry(kind="builtin", name=n, index=i) for i, n in enumerate(VISION_PRESETS)]
            d = pipelines_dir()
            if d.is_dir():
                out += [PresetEntry(kind="file", name=p.stem) for p in sorted(d.glob("*.json"))]
            return PresetList(presets=out)

        return await io(work)

    @app.post("/api/vision/tabs/{tab_id}/preset/load", response_model=TabDetail)
    async def load_preset(tab_id: str, body: PresetLoad) -> TabDetail:
        """Replace the tab's graph with a built-in preset or a saved pipeline (loaded as-is, no value validation)."""
        if (body.builtin is None) == (body.file is None):
            raise HTTPException(422, "give exactly one of builtin, file")

        def work() -> TabDetail:
            if body.builtin is not None:
                if body.builtin >= len(VISION_PRESETS):
                    raise GraphError(f"no builtin preset {body.builtin}")
                graph = build_preset_graph(body.builtin)
            else:
                import json

                p = resolve(str(body.file), must_exist=True)
                try:
                    graph = validate_graph_dict(json.loads(p.read_text(encoding="utf-8")), None, check_params=False)
                except ValueError as exc:
                    raise GraphError(f"{p.name}: {exc}") from None
            tabs.load_graph(tab_id, graph, adopt_source=body.file is not None)
            return detail(tab_id)

        return await io(work)

    @app.post("/api/vision/tabs/{tab_id}/preset/save", response_model=PresetSaved)
    async def save_preset(tab_id: str, body: PresetSave) -> PresetSaved:
        """Write the tab's graph to ``assets/vision_pipelines/<name>.json`` (the legacy desktop UI file format)."""

        def work() -> PresetSaved:
            p = resolve(body.name, must_exist=False)
            with tabs.lock:
                graph = VisionGraph.from_dict(copy.deepcopy(tabs.get(tab_id).graph.to_dict()))
            save_vision_graph(graph, p)
            return PresetSaved(name=p.stem, path=str(p.relative_to(engine.root_dir.resolve())))

        return await io(work)
