"""Server-side Vision tabs: graphs plus their source, with debounced atomic autosave (chunk E1).

One :class:`VisionTabs` per app. All graph reads and writes happen under ``lock`` (an RLock): REST handlers take it
directly, the evaluation worker holds it while a tab renders, and the WebSocket ``patch`` path never does: it only
validates and queues (:meth:`queue_param`), and the worker applies the queue with :meth:`drain_pending` before its next
evaluation. That keeps the asyncio loop and the engine thread free of graph work.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..vision.graph import VisionGraph
from ..vision.graph_edit import GraphError, apply_param_patch, effective_params, plan_param_patch, validate_graph_dict
from ..vision.presets import build_default_smiley_graph
from .schemas.vision import TabDetail, TabList, TabSource, TabSummary
from .topics import TopicBus

log = logging.getLogger(__name__)

FILE_VERSION = 1
DEBOUNCE_S = 0.5
TOPIC_TABS = "vision.tabs"
MAX_TABS = 12

# graph "source" node source_mode (the legacy desktop UI Vision Lab codes) <-> tab source kind
KIND_TO_MODE = {"studio": 0, "sim.dual": 1, "sim.left": 2, "sim.right": 3, "cm5": 4, "external.right": 5, "external.dual": 6}
MODE_TO_KIND = {0: "studio", 1: "sim.dual", 2: "sim.left", 3: "sim.right", 4: "cm5", 5: "external.right", 6: "external.dual"}

Listener = Callable[[str, str | None], None]  # (event, tab id): added | removed | changed | active


class TabNotFound(KeyError):
    pass


class StaleRevision(ValueError):
    pass


@dataclass
class Tab:
    id: str
    name: str
    graph: VisionGraph
    source: TabSource = field(default_factory=TabSource)
    inspect_node: int | None = None
    rev: int = 1

    def stream_keys(self) -> tuple[str, str]:
        return f"vision.src:{self.id}", f"vision.out:{self.id}"


def _default_tab(tab_id: str, name: str) -> Tab:
    return Tab(tab_id, name, build_default_smiley_graph())


class VisionTabs:
    def __init__(
        self,
        path: Path | None,
        topics: TopicBus | None = None,
        *,
        wake: Callable[[], None] | None = None,
        debounce_s: float = DEBOUNCE_S,
    ) -> None:
        self.path = path
        self.topics = topics
        self.debounce_s = debounce_s
        self._wake = wake or (lambda: None)
        self.lock = threading.RLock()
        self._tabs: dict[str, Tab] = {}
        self.active = ""
        self._next = 1
        self._listeners: list[Listener] = []
        self._pending: dict[tuple[str, int, str], Any] = {}
        self._plock = threading.Lock()
        self._cond = threading.Condition(threading.Lock())
        self._dirty_at: float | None = None
        self._thread: threading.Thread | None = None
        self._closed = False
        self.writes = 0
        self._load()
        if not self._tabs:
            self._new_locked("Proto 1")
        if self.active not in self._tabs:
            self.active = next(iter(self._tabs))
        if topics is not None:
            topics.set_provider(TOPIC_TABS, lambda _name: self.listing().model_dump(mode="json"))

    # -- persistence -------------------------------------------------------------------------------

    def _load(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or not isinstance(doc.get("tabs"), list):
                raise ValueError("not a vision tabs document")
        except (OSError, ValueError) as exc:
            log.warning("vision tabs file %s is unusable (%s); starting with a default tab", self.path, exc)
            return
        for t in doc["tabs"]:
            try:
                graph = validate_graph_dict(t["graph"], None, check_params=False)  # lenient: legacy values load as-is
                inspect = t.get("inspect_node")
                tab = Tab(str(t["id"]), str(t.get("name", t["id"])), graph, TabSource(**t.get("source", {})),
                          inspect if inspect in graph.nodes else None, int(t.get("rev", 1)))
            except (KeyError, TypeError, ValueError) as exc:
                log.warning("skipping unreadable vision tab in %s: %s", self.path, exc)
                continue
            self._tabs[tab.id] = tab
        self.active = str(doc.get("active", ""))
        try:
            stored_next = int(doc.get("next_id", 1))
        except (TypeError, ValueError):
            stored_next = 1  # tab ids stay unique through the max below
        self._next = max(stored_next, 1 + max((int(i[1:]) for i in self._tabs if i[1:].isdigit()), default=0))

    def _doc(self) -> dict[str, Any]:
        return {
            "version": FILE_VERSION,
            "active": self.active,
            "next_id": self._next,
            "tabs": [
                {"id": t.id, "name": t.name, "source": t.source.model_dump(), "inspect_node": t.inspect_node,
                 "rev": t.rev, "graph": t.graph.to_dict()}
                for t in self._tabs.values()
            ],
        }

    def _mark_dirty(self) -> None:
        if self.path is None:
            return
        with self._cond:
            self._dirty_at = time.monotonic()
            self._cond.notify_all()
            if self._thread is None and not self._closed:
                self._thread = threading.Thread(target=self._run, name="vision-tabs-io", daemon=True)
                self._thread.start()

    def _run(self) -> None:
        while True:
            with self._cond:
                if self._closed:
                    return
                if self._dirty_at is None:
                    self._cond.wait()
                    continue
                wait = self._dirty_at + self.debounce_s - time.monotonic()
                if wait > 0:
                    self._cond.wait(wait)
                    continue
            self.flush()

    def flush(self) -> None:
        """Write now if there are unsaved changes (atomic: tmp file + replace)."""
        if self.path is None:
            return
        with self.lock:
            with self._cond:
                if self._dirty_at is None:
                    return
                self._dirty_at = None
            data = json.dumps(self._doc(), indent=1)
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(data + "\n", encoding="utf-8")
            os.replace(tmp, self.path)
            self.writes += 1
        except OSError:
            log.exception("could not write vision tabs to %s", self.path)
            with self._cond:
                self._dirty_at = time.monotonic()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            t = self._thread
        if t is not None:
            t.join(2.0)
        self.flush()

    # -- listeners / topic ---------------------------------------------------------------------------

    def add_listener(self, fn: Listener) -> None:
        with self.lock:
            self._listeners.append(fn)
            for tid in list(self._tabs):
                fn("added", tid)

    def _emit(self, event: str, tab_id: str | None) -> None:
        for fn in list(self._listeners):
            try:
                fn(event, tab_id)
            except Exception:
                log.exception("vision tab listener failed")
        if self.topics is not None and event in ("added", "removed", "active", "meta"):
            self.topics.publish(TOPIC_TABS, self.listing().model_dump(mode="json"))
        self._wake()

    def _touch(self, tab: Tab, event: str = "changed") -> None:
        tab.rev += 1
        self._mark_dirty()
        self._emit(event, tab.id)

    # -- reading ---------------------------------------------------------------------------------------

    def ids(self) -> list[str]:
        return list(self._tabs)

    def get(self, tab_id: str) -> Tab:
        tab = self._tabs.get(tab_id)
        if tab is None:
            raise TabNotFound(tab_id)
        return tab

    def summary(self, tab: Tab) -> TabSummary:
        return TabSummary(id=tab.id, name=tab.name, rev=tab.rev, source=tab.source, inspect_node=tab.inspect_node,
                          nodes=len(tab.graph.nodes), links=len(tab.graph.links))

    def listing(self) -> TabList:
        with self.lock:
            return TabList(active=self.active, tabs=[self.summary(t) for t in self._tabs.values()])

    def detail(self, tab_id: str) -> TabDetail:
        with self.lock:
            tab = self.get(tab_id)
            eff = {str(n.id): e for n in tab.graph.nodes.values() if (e := effective_params(n))}
            src_key, out_key = tab.stream_keys()
            return TabDetail(**self.summary(tab).model_dump(), graph=copy.deepcopy(tab.graph.to_dict()),
                             effective_params=eff, stream_src=src_key, stream_out=out_key)

    # -- tabs --------------------------------------------------------------------------------------------

    def _new_locked(self, name: str | None, graph: VisionGraph | None = None, source: TabSource | None = None) -> Tab:
        tid = f"t{self._next}"
        self._next += 1
        tab = _default_tab(tid, name or f"Proto {self._next - 1}")
        if graph is not None:
            tab.graph = graph
            kind = MODE_TO_KIND.get(graph.get_source_mode())
            if kind is not None:
                tab.source = TabSource(kind=kind)
        else:
            tab.graph.set_source_mode(KIND_TO_MODE[tab.source.kind])
        if source is not None:
            tab.source = source
        self._tabs[tid] = tab
        return tab

    def add(self, name: str | None = None, *, graph: VisionGraph | None = None, clone_from: str | None = None) -> Tab:
        with self.lock:
            if len(self._tabs) >= MAX_TABS:
                raise GraphError(f"at most {MAX_TABS} tabs")
            source = None
            if clone_from is not None:
                src_tab = self.get(clone_from)
                graph = VisionGraph.from_dict(copy.deepcopy(src_tab.graph.to_dict()))
                source = src_tab.source.model_copy()
            tab = self._new_locked(name, graph, source)
            self.active = tab.id
            self._mark_dirty()
            self._emit("added", tab.id)
            self._emit("active", tab.id)
            return tab

    def remove(self, tab_id: str) -> None:
        with self.lock:
            self.get(tab_id)
            if len(self._tabs) <= 1:
                raise GraphError("cannot close the last tab")
            del self._tabs[tab_id]
            with self._plock:
                for k in [k for k in self._pending if k[0] == tab_id]:
                    del self._pending[k]
            if self.active == tab_id:
                self.active = next(iter(self._tabs))
            self._mark_dirty()
            self._emit("removed", tab_id)
            self._emit("active", self.active)

    def update(self, tab_id: str, *, name: str | None = None, source: TabSource | None = None,
               inspect_node: int | None = None, clear_inspect: bool = False, active: bool | None = None) -> Tab:
        with self.lock:
            tab = self.get(tab_id)
            if inspect_node is not None and inspect_node not in tab.graph.nodes:
                raise GraphError(f"no node {inspect_node}")
            if name is not None:
                tab.name = name
            if source is not None:
                tab.source = source
                if source.kind in KIND_TO_MODE:
                    tab.graph.set_source_mode(KIND_TO_MODE[source.kind])
            if clear_inspect:
                tab.inspect_node = None
            elif inspect_node is not None:
                tab.inspect_node = inspect_node
            self._touch(tab)
            if name is not None or source is not None:
                self._emit("meta", tab.id)
            if active:
                self.active = tab.id
                self._mark_dirty()
                self._emit("active", tab.id)
            return tab

    # -- graph edits -------------------------------------------------------------------------------------

    def put_graph(self, tab_id: str, data: Any, base_rev: int | None = None) -> Tab:
        """Replace the graph. :class:`GraphError` (cycle, bad structure, invalid changed params) leaves it untouched."""
        with self.lock:
            tab = self.get(tab_id)
            self._drain_locked()  # first: a queued slider value bumps the revision, so a stale PUT cannot overwrite it
            if base_rev is not None and base_rev != tab.rev:
                raise StaleRevision(f"tab {tab_id} is at revision {tab.rev}, not {base_rev}")
            tab.graph = validate_graph_dict(data, tab.graph)
            if tab.inspect_node not in tab.graph.nodes:
                tab.inspect_node = None
            self._touch(tab)
            return tab

    def load_graph(self, tab_id: str, graph: VisionGraph, *, adopt_source: bool) -> Tab:
        """Replace the graph with an already built/loaded one (no value validation). Like the legacy desktop UI Vision Lab, a saved
        file brings its source along (``adopt_source``) while a built-in preset takes the tab's current source."""
        with self.lock:
            tab = self.get(tab_id)
            self._drain_locked()
            tab.graph = graph
            tab.inspect_node = None
            if adopt_source:
                kind = MODE_TO_KIND.get(graph.get_source_mode())
                if kind is not None:
                    tab.source = TabSource(kind=kind)
            elif tab.source.kind in KIND_TO_MODE:
                graph.set_source_mode(KIND_TO_MODE[tab.source.kind])
            self._touch(tab)
            return tab

    def patch_param(self, tab_id: str, node_id: int, key: str, value: Any) -> dict[str, Any]:
        with self.lock:
            tab = self.get(tab_id)
            self._drain_locked()
            out = apply_param_patch(tab.graph, node_id, key, value)
            self._touch(tab)
            out["rev"] = tab.rev
            out["effective_params"] = effective_params(tab.graph.nodes[node_id])
            return out

    def queue_param(self, tab_id: str, node_id: int, key: str, value: Any) -> None:
        """WebSocket path: validate against the spec now (lock free), apply later on the worker. Latest value wins."""
        tab = self.get(tab_id)
        _node, canon, _drop = plan_param_patch(tab.graph, node_id, key, value)
        with self._plock:
            self._pending[(tab_id, node_id, key)] = canon
        self._wake()

    def has_pending(self) -> bool:
        return bool(self._pending)

    def drain_pending(self) -> int:
        with self.lock:
            return self._drain_locked()

    def _drain_locked(self) -> int:
        with self._plock:
            pending, self._pending = self._pending, {}
        n = 0
        touched: dict[str, Tab] = {}
        for (tid, nid, key), value in pending.items():
            tab = self._tabs.get(tid)
            if tab is None:
                continue
            try:
                apply_param_patch(tab.graph, nid, key, value)
            except GraphError as exc:  # the graph was replaced since the value was queued
                log.warning("dropping queued vision patch %s.%s.%s: %s", tid, nid, key, exc)
                continue
            touched[tid] = tab
            n += 1
        for tab in touched.values():
            self._touch(tab)
        return n
