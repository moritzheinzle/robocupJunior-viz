"""Evolve benchmarks (chunk E3): a byte-bounded in-memory LRU cache of built benchmark packs, the content key, and the
build jobs.

* The key is the sha1 of the canonical request (mode, sample count, holdout, seed, drive time) plus, for the 3D modes,
  a signature of what the renders depend on (maze, lighting, lens) and the key version. Change any of them and the id
  changes, so a stale pack is never reused. Identical concurrent requests share one build job.
* The cache lives in memory only (nothing is written to disk, so nothing can leak into git); it is bounded by
  ``max_bytes`` and ``max_entries`` and evicts the least recently used pack. A pack bigger than ``max_bytes`` is refused.
* ``synthetic`` builds on the io pool (thread job). ``pack3d`` / ``maze`` are GL-slice jobs driving the
  ``iter_build_*`` generators on the engine thread inside the per-tick budget; they hold the ``scene`` resource because
  they render through the live renderer and rig.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..vision.genetic_evolver import (
    BenchmarkSample,
    iter_build_3d_benchmark_pack,
    iter_build_cached_maze_benchmark,
    iter_build_synthetic_benchmark_pack,
)
from .jobs import JobContext
from .schemas.evolve import BenchmarkInfo, BenchmarkMode, BenchmarkRequest, BenchmarkSampleInfo

KEY_VERSION = 1
DEFAULT_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_ENTRIES = 8
MAX_LISTED_SAMPLES = 400


@dataclass
class BenchmarkEntry:
    id: str
    config: BenchmarkRequest
    samples: list[BenchmarkSample]
    created: float = field(default_factory=time.time)

    @property
    def nbytes(self) -> int:
        return sum(int(s.bgr.nbytes) for s in self.samples)

    def info(self) -> BenchmarkInfo:
        labels: dict[str, int] = {}
        for s in self.samples:
            labels[s.gt_label] = labels.get(s.gt_label, 0) + 1
        h, w = (self.samples[0].bgr.shape[:2]) if self.samples else (0, 0)
        return BenchmarkInfo(
            id=self.id,
            state="ready",
            mode=self.config.mode,
            config=self.config,
            n_samples=len(self.samples),
            n_holdout=sum(1 for s in self.samples if s.is_holdout),
            n_positive=sum(1 for s in self.samples if s.gt_bbox is not None),
            labels=labels,
            width=int(w),
            height=int(h),
            bytes=self.nbytes,
            created=self.created,
            samples=[
                BenchmarkSampleInfo(
                    index=i, label=s.gt_label, bbox=[int(v) for v in s.gt_bbox] if s.gt_bbox else None,
                    holdout=s.is_holdout, meta=s.meta,
                )
                for i, s in enumerate(self.samples[:MAX_LISTED_SAMPLES])
            ],
        )


class BenchmarkTooLarge(ValueError):
    pass


class BenchmarkCache:
    """Thread-safe LRU of :class:`BenchmarkEntry`, bounded by total pixel bytes and entry count."""

    def __init__(self, max_bytes: int = DEFAULT_MAX_BYTES, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        self.max_bytes = int(max_bytes)
        self.max_entries = int(max_entries)
        self._lock = threading.Lock()
        self._items: OrderedDict[str, BenchmarkEntry] = OrderedDict()

    def get(self, key: str) -> BenchmarkEntry | None:
        with self._lock:
            e = self._items.get(key)
            if e is not None:
                self._items.move_to_end(key)
            return e

    def peek(self, key: str) -> BenchmarkEntry | None:
        with self._lock:
            return self._items.get(key)

    def put(self, entry: BenchmarkEntry) -> list[str]:
        """Insert (most recently used) and evict the oldest entries until the bounds hold; returns evicted ids."""
        if entry.nbytes > self.max_bytes:
            raise BenchmarkTooLarge(f"benchmark needs {entry.nbytes // 2**20} MB, the cache holds {self.max_bytes // 2**20} MB")
        evicted: list[str] = []
        with self._lock:
            self._items[entry.id] = entry
            self._items.move_to_end(entry.id)
            while len(self._items) > self.max_entries or self._bytes() > self.max_bytes:
                old, _ = self._items.popitem(last=False)
                evicted.append(old)
        return evicted

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._items.pop(key, None) is not None

    def entries(self) -> list[BenchmarkEntry]:
        with self._lock:
            return list(self._items.values())

    def total_bytes(self) -> int:
        with self._lock:
            return self._bytes()

    def _bytes(self) -> int:
        return sum(e.nbytes for e in self._items.values())


def needs_gl(mode: BenchmarkMode) -> bool:
    return mode != BenchmarkMode.synthetic


def scene_signature(app: Any) -> str:
    """What the 3D renders depend on: maze content, lighting and lens. Engine thread."""
    maze = app.maze
    tiles = sorted(maze.tiles.items(), key=lambda kv: kv[0])
    blob = repr((maze.name, maze.cols, maze.rows, maze.settings, tiles, maze.victims, maze.spawn,
                 dataclasses.asdict(app.lighting) if dataclasses.is_dataclass(app.lighting) else repr(app.lighting),
                 dataclasses.asdict(app.fisheye) if dataclasses.is_dataclass(app.fisheye) else repr(app.fisheye)))
    return hashlib.sha1(blob.encode()).hexdigest()


def benchmark_key(req: BenchmarkRequest, scene_sig: str = "") -> str:
    """Content key of a benchmark; ``force`` is a request flag, not content."""
    doc: dict[str, Any] = {"v": KEY_VERSION, "mode": req.mode.value, "n": req.num_samples, "holdout": req.holdout_frac,
                           "seed": req.seed}
    if req.mode == BenchmarkMode.maze:
        doc["sim_s"] = req.maze_sim_s
    if needs_gl(req.mode):
        doc["scene"] = scene_sig
    return hashlib.sha1(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]


# -- jobs ------------------------------------------------------------------------------------------------------------


def make_synthetic_job(req: BenchmarkRequest, key: str, done: Callable[[BenchmarkEntry], None]):
    """Thread job ``fn(ctx)``: builds off the engine, polls cancellation between samples."""

    def job(ctx: JobContext) -> dict[str, Any]:
        gen = iter_build_synthetic_benchmark_pack(req.num_samples, req.holdout_frac, req.seed)
        samples: list[BenchmarkSample]
        while True:
            try:
                frac, text = next(gen)
            except StopIteration as stop:
                samples = stop.value
                break
            ctx.progress(frac, text)
            ctx.check_cancelled()
        return _finish(ctx, req, key, samples, done)

    return job


def make_gl_job(req: BenchmarkRequest, key: str, done: Callable[[BenchmarkEntry], None]):
    """GL-slice job ``fn(ctx, app)``: one generator step per slice; the arena re-renders afterwards."""

    def job(ctx: JobContext, app: Any):
        ctx.progress(0.0, "Starting")
        yield
        if req.mode == BenchmarkMode.pack3d:
            gen = iter_build_3d_benchmark_pack(
                maze=app.maze, renderer=app.renderer, rig=app.rig, fisheye=app.fisheye,
                robot_model=app.robot.model_matrix(), wall_aabbs=app.robot.wall_aabbs, lighting=app.lighting,
                num_samples=req.num_samples, holdout_frac=req.holdout_frac, seed=req.seed,
            )
        else:
            gen = iter_build_cached_maze_benchmark(
                maze=app.maze, renderer=app.renderer, rig=app.rig, wall_aabbs=app.robot.wall_aabbs,
                lighting=app.lighting, fisheye=app.fisheye, max_sim_s=req.maze_sim_s, holdout_frac=req.holdout_frac,
            )
        samples: list[BenchmarkSample] = []
        try:
            while True:
                try:
                    frac, text = next(gen)
                except StopIteration as stop:
                    samples = stop.value
                    break
                ctx.progress(frac, text)
                ctx.check_cancelled()
                yield
        finally:
            gen.close()
        return _finish(ctx, req, key, samples, done)

    return job


def _finish(ctx: JobContext, req: BenchmarkRequest, key: str, samples: list[BenchmarkSample],
            done: Callable[[BenchmarkEntry], None]) -> dict[str, Any]:
    if not samples:
        raise ValueError("the benchmark has no samples (does the maze have victims or walls?)")
    entry = BenchmarkEntry(key, req.model_copy(update={"force": False}), samples)
    done(entry)
    ctx.log(f"benchmark {key}: {len(samples)} samples, {entry.nbytes / 2**20:.1f} MB")
    return {"benchmark_id": key, "samples": len(samples), "bytes": entry.nbytes}
