"""Maze evaluation as a GL-slice job that records an ``eval`` run (plan sections 1.1-1.3, chunk A3).

Isolation choice: the job builds its **own** ``PBRRenderer`` + ``DualFisheyeRig`` (``build_eval_scene``) on the engine's
GL context, and ``start_eval_session`` creates a fresh ``RobotController`` per combo. So nothing of the live arena
(its robot, renderer, rig, scene items, textures) is touched and the job needs no ``scene`` resource: the user can keep
driving, orbiting and auto-exploring while the evaluation runs. The cost is one extra scene upload per run and one
extra set of GL framebuffers; both are released when the job ends or is cancelled (``finally``).

Run layout (``runs/<id>/``):

* ``metrics.jsonl``: one ``{"event": "combo", ...}`` row per finished combo (F1, TP/FP/FN, map %, vision ms, speed).
* ``artifacts/combos/<slug>/result.json``: per-combo result + victim matches (no pixels).
* ``artifacts/combos/<slug>/victims/<i>_snap.png`` / ``<i>_ann.png``: detection snapshot and annotated frame.
* ``artifacts/combos/<slug>/replay.npz``: recorded trajectory (arrays ``sim_time_s x y z yaw_rad pitch_rad nav_state``).
* ``artifacts/debug/scene.json`` + ``combos/<slug>/debug/{graph.json,frames.npz,meta.json}``: what the detector debug view
  needs to re-render any evaluated frame (``core/eval_debug.py``; no camera images are stored).
* ``artifacts/summary.json``; the same summary is stored in ``run.json`` (``summary``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.maze_evaluator import (
    EvalCombo,
    EvalResult,
    build_eval_scene,
    default_eval_combos,
    drain_gl_errors,
    discover_pipeline_combos,
    release_eval_scene,
    start_eval_session,
    step_eval_session,
)
from ..core.eval_debug import scene_doc, write_combo_debug, write_scene
from ..core.robot_controller import ReplayFrame
from ..vision.graph import VisionGraph
from .jobs import JobContext
from .paths import PathNotAllowed, resolve_allowed
from .schemas.eval import EvalMap, EvalMapRobot, EvalMapVictim

STEP_BUDGET_MS = 3.0  # per generator slice; one ToF/physics step or one camera render is the granularity
LIVE_MAP_INTERVAL_S = 0.4  # wall-clock throttle of the live SLAM map snapshot
PATH_MIN_STEP_M = 0.04  # a path sample is only kept when the robot moved this far
PATH_MAX_POINTS = 600  # thinned length of the stored path


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:60] or "combo"


def _info(c: EvalCombo, kind: str, enabled: bool) -> dict[str, Any]:
    return {
        "id": slugify(c.name),
        "name": c.name,
        "kind": kind,
        "preset_idx": c.preset_idx,
        "num_rays": c.num_rays,
        "file_path": c.file_path,
        "default_enabled": enabled,
    }


def list_combos(root_dir: Path) -> list[dict[str, Any]]:
    """Discovered pipeline files first (enabled by default), then the built-in presets."""
    files = discover_pipeline_combos(root_dir)
    out = [_info(c, "file", True) for c in files]
    out += [_info(c, "preset", not files) for c in default_eval_combos()]
    return out


class ComboError(ValueError):
    """A `file:` / `tab:` combo reference that cannot be used (outside the allowed roots, unreadable, unknown tab)."""


def graph_hash(graph: VisionGraph) -> str:
    """Short hash of what a graph computes (ops, params, bypass, links); layout (pos, title) is ignored."""
    d = graph.to_dict()
    canon = {
        "nodes": sorted(([n["id"], n["op"], n["params"], n["bypass"]] for n in d["nodes"]), key=lambda x: x[0]),
        "links": sorted([lk["src_node"], lk["src_pin"], lk["dst_node"], lk["dst_pin"]] for lk in d["links"]),
    }
    return hashlib.sha256(json.dumps(canon, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _rel(root_dir: Path, p: Path) -> str:
    try:
        return p.relative_to(root_dir.resolve()).as_posix()
    except ValueError:
        return str(p)


def file_combo(root_dir: Path, path: str, roots: Iterable[Path]) -> tuple[str, EvalCombo]:
    """`file:<path>`: a vision pipeline JSON inside the allowed roots. The graph is loaded (and so snapshotted) now."""
    try:
        p = resolve_allowed(path, roots, base=root_dir)
    except PathNotAllowed as exc:
        raise ComboError(str(exc)) from None
    if p.suffix.lower() != ".json" or not p.is_file():
        raise ComboError(f"{path!r} is not a pipeline .json file")
    try:
        raw = p.read_bytes()
        graph = VisionGraph.from_dict(json.loads(raw))
    except Exception as exc:  # noqa: BLE001
        raise ComboError(f"{path!r} is not a readable vision pipeline: {exc}") from None
    rel = _rel(root_dir, p)
    combo = EvalCombo(
        name=f"File: {p.stem}",
        preset_idx=0,
        custom_graph=graph,
        keep_params=True,
        file_path=str(p),
        source={"kind": "file", "path": rel, "file_sha256": hashlib.sha256(raw).hexdigest()[:16], "graph_hash": graph_hash(graph)},
    )
    return f"file:{rel}", combo


def tab_combo(tabs: Any, tab_id: str) -> tuple[str, EvalCombo]:
    """`tab:<id>`: a deep copy of the Vision tab's graph taken now; later edits of the tab do not reach the run."""
    from .vision_tabs import TabNotFound

    with tabs.lock:
        try:
            tab = tabs.get(tab_id)
        except TabNotFound:
            raise ComboError(f"unknown vision tab {tab_id!r}") from None
        graph = VisionGraph.from_dict(copy.deepcopy(tab.graph.to_dict()))
        name, rev = tab.name, tab.rev
    combo = EvalCombo(
        name=f"Tab: {name}",
        preset_idx=0,
        custom_graph=graph,
        keep_params=True,
        source={"kind": "tab", "tab_id": tab_id, "tab_name": name, "tab_rev": rev, "graph_hash": graph_hash(graph)},
    )
    return f"tab:{tab_id}", combo


def check_ref(ref: str, root_dir: Path, roots: Iterable[Path], tabs: Any) -> tuple[str, EvalCombo]:
    """Resolve one `file:` / `tab:` reference to ``(canonical id, combo)``; raises :class:`ComboError`."""
    kind, _, rest = ref.partition(":")
    rest = rest.strip()
    if kind == "file" and rest:
        return file_combo(root_dir, rest, roots)
    if kind == "tab" and rest:
        if tabs is None:
            raise ComboError("vision tabs are not available")
        return tab_combo(tabs, rest)
    raise ComboError(f"invalid combo reference {ref[:60]!r}")


def resolve_combos(
    root_dir: Path,
    ids: list[str],
    speed: float,
    *,
    tabs: Any = None,
    roots: Iterable[Path] = (),
) -> list[EvalCombo]:
    """Map combo ids to ``EvalCombo``. Slugs name discovered files and presets (``KeyError`` when unknown);
    `file:<path>` / `tab:<id>` are resolved and snapshotted now (:class:`ComboError`). Names are made unique."""
    pool = {slugify(c.name): c for c in discover_pipeline_combos(root_dir) + default_eval_combos()}
    roots = list(roots)
    out: list[EvalCombo] = []
    seen_ids: set[str] = set()
    used: set[str] = set()
    for i in ids:
        if i.startswith(("file:", "tab:")):
            cid, combo = check_ref(i, root_dir, roots, tabs)
        elif i in pool:
            cid, combo = i, pool[i]
            if combo.file_path:
                p = Path(combo.file_path)
                combo = replace(combo, source={"kind": "file", "path": _rel(root_dir, p), "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16]})
            else:
                combo = replace(combo, source={"kind": "preset", "preset_idx": combo.preset_idx, "num_rays": combo.num_rays})
        else:
            raise KeyError(i)
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        name, n = combo.name, 2
        while slugify(name) in used:
            name, n = f"{combo.name} ({n})", n + 1
        used.add(slugify(name))
        out.append(replace(combo, name=name, target_speed=float(speed)))
    return out


def extra_combo_infos(
    refs: list[str], root_dir: Path, roots: Iterable[Path], tabs: Any
) -> list[dict[str, Any]]:
    """Listing rows for the user-added refs of the `eval` settings; refs that no longer resolve are skipped."""
    out: list[dict[str, Any]] = []
    for ref in refs:
        try:
            cid, combo = check_ref(ref, root_dir, roots, tabs)
        except ComboError:
            continue
        out.append(combo_info(cid, combo))
    return out


def combo_info(cid: str, c: EvalCombo) -> dict[str, Any]:
    kind = c.source.get("kind", "file")
    return {
        "id": cid,
        "name": c.name,
        "kind": kind,
        "preset_idx": c.preset_idx,
        "num_rays": c.num_rays,
        "file_path": str(c.source.get("path", "")),
        "default_enabled": False,
        "removable": True,
    }


class EvalLive:
    """Latest live SLAM map of the running eval job. The job only swaps a prebuilt model in (``publish``); readers
    (``GET /api/eval/live``) never touch the engine, so a slow client cannot stall the GL loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._maps: dict[str, EvalMap] = {}

    def publish(self, job_id: str, m: EvalMap) -> None:
        with self._lock:
            self._maps[job_id] = m

    def clear(self, job_id: str) -> None:
        with self._lock:
            self._maps.pop(job_id, None)

    def latest(self) -> EvalMap | None:
        with self._lock:
            return next(reversed(self._maps.values()), None) if self._maps else None


def _wkey(k: tuple[int, int, int]) -> str:
    return f"{k[0]},{k[1]},{k[2]}"


class MapBuilder:
    """Builds `EvalMap` models for one eval run. Ground truth is computed once; ``snapshot`` copies only what the
    robot discovered, so a call costs microseconds and can run on the job slice."""

    def __init__(self, maze: Any, run_id: str, job_id: str) -> None:
        self.maze = maze
        self.run_id, self.job_id = run_id, job_id
        self.tile_m = max(float(maze.settings.tile_size_m), 1e-4)
        self.gt_walls = {
            _wkey(k): sorted(side for side, has in t.walls.items() if has)
            for k, t in maze.tiles.items()
            if any(t.walls.values())
        }
        self.victims_gt = [EvalMapVictim(col=v.col, row=v.row, floor=v.elevation_level, label=str(v.type)) for v in maze.victims]
        self.total_tiles = max(1, len(maze.tiles))

    def _model(self, combo: str, final: bool, visited: Iterable[Any], tof: dict[Any, Iterable[str]], victims: list[dict[str, Any]],
               path: list[list[float]], sim_t: float, robot: EvalMapRobot | None, coverage: float | None) -> EvalMap:
        vis = sorted([int(k[0]), int(k[1]), int(k[2])] for k in visited)
        return EvalMap(
            run_id=self.run_id,
            job_id=self.job_id,
            combo=combo,
            slug=slugify(combo),
            final=final,
            cols=self.maze.cols,
            rows=self.maze.rows,
            floors=self.maze.max_level + 1,
            tile_size_m=self.tile_m,
            sim_time_s=float(sim_t),
            coverage_pct=float(coverage if coverage is not None else 100.0 * len(vis) / self.total_tiles),
            visited=vis,
            gt_walls=self.gt_walls,
            tof_walls={_wkey(k): sorted(v) for k, v in tof.items() if v},
            victims_gt=self.victims_gt,
            victims_mapped=[
                EvalMapVictim(col=int(v["col"]), row=int(v["row"]), floor=int(v.get("floor", 0)), label=str(v.get("label", "")))
                for v in victims
            ],
            path=thin_path(path),
            robot=robot,
        )

    def live(self, combo: str, robot: Any, path: list[list[float]]) -> EvalMap:
        return self._model(
            combo, False, list(robot.visited_tiles), {k: list(v) for k, v in dict(robot.discovered_walls).items()},
            list(robot.mapped_victims), path, robot._sim_time,
            EvalMapRobot(x=float(robot.x), z=float(robot.z), floor=int(robot.current_tile()[2]), yaw_rad=float(robot.yaw_rad)), None,
        )

    def final(self, res: EvalResult, path: list[list[float]]) -> EvalMap:
        return self._model(
            res.combo_name, True, res.visited_tiles, res.discovered_walls, res.mapped_victims, path, res.sim_time_s, None,
            res.coverage_pct,
        )


def thin_path(path: list[list[float]], limit: int = PATH_MAX_POINTS) -> list[list[float]]:
    if len(path) <= limit:
        return [[round(p[0], 3), round(p[1], 3), p[2]] for p in path]
    step = len(path) / limit
    pts = [path[min(len(path) - 1, int(i * step))] for i in range(limit - 1)] + [path[-1]]
    return [[round(p[0], 3), round(p[1], 3), p[2]] for p in pts]


def _write_source(run: Any, c: EvalCombo) -> None:
    """Record what a combo evaluated: its source info, plus the graph snapshot of file and tab combos."""
    if run is None:
        return
    slug = slugify(c.name)
    run.write_json(f"combos/{slug}/source.json", c.source)
    if c.custom_graph is not None:
        run.write_json(f"combos/{slug}/graph.json", c.custom_graph.to_dict())


def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()


def write_replay_npz(frames: list[Any]) -> bytes:
    bio = BytesIO()
    np.savez_compressed(
        bio,
        sim_time_s=np.array([f.sim_time_s for f in frames], dtype=np.float64),
        x=np.array([f.x for f in frames], dtype=np.float32),
        y=np.array([f.y for f in frames], dtype=np.float32),
        z=np.array([f.z for f in frames], dtype=np.float32),
        yaw_rad=np.array([f.yaw_rad for f in frames], dtype=np.float32),
        pitch_rad=np.array([f.pitch_rad for f in frames], dtype=np.float32),
        nav_state=np.array([str(f.nav_state) for f in frames], dtype="U32"),
    )
    return bio.getvalue()


def read_replay_npz(path: Path) -> list[ReplayFrame]:
    with np.load(path, allow_pickle=False) as d:
        n = len(d["sim_time_s"])
        return [
            ReplayFrame(
                sim_time_s=float(d["sim_time_s"][i]),
                x=float(d["x"][i]),
                y=float(d["y"][i]),
                z=float(d["z"][i]),
                yaw_rad=float(d["yaw_rad"][i]),
                pitch_rad=float(d["pitch_rad"][i]),
                nav_state=str(d["nav_state"][i]),
            )
            for i in range(n)
        ]


def _record_result(
    ctx: JobContext,
    res: EvalResult,
    speed: float,
    maps: MapBuilder | None = None,
    path: list[list[float]] | None = None,
    scene_hash: str | None = None,
) -> dict[str, Any]:
    """Write the metrics row + artifacts for one finished combo; returns the metrics row."""
    slug = slugify(res.combo_name)
    run = ctx.run
    victims: list[dict[str, Any]] = []
    for i, vm in enumerate(res.victim_matches):
        snap, ann = vm.get("snapshot_bgr"), vm.get("ann_bgr")
        pose = vm.get("pose")
        entry: dict[str, Any] = {
            "index": i,
            "expected": vm["gt"],
            "detected": vm["detected"],
            "status": vm["status"],
            "conf": float(vm.get("conf") or 0.0),
            "sim_time_s": float(vm.get("sim_time_s") or 0.0),
            "pose": None if pose is None else {"x": float(pose[0]), "y": float(pose[1]), "z": float(pose[2]), "yaw": float(pose[3])},
            "snapshot": None,
            "annotated": None,
        }
        if run is not None:
            if snap is not None:
                entry["snapshot"] = f"combos/{slug}/victims/{i}_snap.png"
                run.add_artifact(_png(snap), entry["snapshot"])
            if ann is not None:
                entry["annotated"] = f"combos/{slug}/victims/{i}_ann.png"
                run.add_artifact(_png(ann), entry["annotated"])
        victims.append(entry)

    row: dict[str, Any] = {
        "event": "combo",
        "combo": res.combo_name,
        "slug": slug,
        "f1": res.f1,
        "precision": res.precision,
        "recall": res.recall,
        "tp": res.tp,
        "fp": res.fp,
        "fn": res.fn,
        "expected": res.victims_expected,
        "map_pct": res.coverage_pct,
        "wall_accuracy_pct": res.wall_accuracy_pct,
        "tiles_visited": res.tiles_visited,
        "total_tiles": res.total_tiles,
        "vision_ms": res.avg_vision_ms,
        "speed": speed,
        "speedup": res.speedup,
        "sim_time_s": res.sim_time_s,
        "wall_time_s": res.wall_time_s,
        "replay_frames": len(res.replay_frames),
        "replay": None,
        "map": None,
    }
    if run is not None and maps is not None:
        row["map"] = f"combos/{slug}/map.json"
        run.write_json(row["map"], maps.final(res, path or []).model_dump(mode="json"))
    if run is not None and res.replay_frames:
        row["replay"] = f"combos/{slug}/replay.npz"
        run.add_artifact(write_replay_npz(res.replay_frames), row["replay"])
    if run is not None and scene_hash is not None:
        write_combo_debug(run, slug, res, scene_hash, speed)
    if run is not None:
        run.write_json(f"combos/{slug}/result.json", {**row, "victims": victims})
    ctx.metric(**row)
    return row


def make_eval_job(combos: list[EvalCombo], max_sim_s: float, speed: float, cam_hz: float, live: EvalLive | None = None):
    """Build the generator ``fn(ctx, app)`` for ``JobManager.submit`` (executor ``gl``)."""

    def eval_job(ctx: JobContext, app: Any):
        maze = app.maze
        run = ctx.run
        if run is not None:
            run.update(inputs={"maze": maze.name, "cols": maze.cols, "rows": maze.rows})
        ctx.progress(0.0, "Building evaluation scene")
        yield
        drain_gl_errors()
        renderer, rig, aabbs = build_eval_scene(app.ctx, maze)
        try:
            yield
            lighting, fisheye = copy.deepcopy(app.lighting), copy.deepcopy(app.fisheye)
            scene_hash: str | None = None
            if run is not None:  # what a debug re-render needs: maze, lighting, lens, render size (no images)
                doc = scene_doc(maze, lighting, fisheye, cam_hz, max_sim_s)
                write_scene(run, doc)
                scene_hash = doc["scene_hash"]
            sess = start_eval_session(
                maze=maze,
                combos=combos,
                renderer=renderer,
                rig=rig,
                wall_aabbs=aabbs,
                lighting=lighting,
                fisheye=fisheye,
                max_sim_s=max_sim_s,
                cam_hz=cam_hz,
            )
            n = len(combos)
            done: set[str] = set()
            rows: list[dict[str, Any]] = []
            maps = MapBuilder(maze, run.id if run is not None else "", ctx.job_id)
            paths: dict[str, list[list[float]]] = {}
            last_pub = 0.0
            for c in combos:
                if c.source:
                    _write_source(run, c)
            while not sess.done:
                step_eval_session(sess, budget_ms=STEP_BUDGET_MS)
                robot = sess.active_robot
                if robot is not None and not sess.done:
                    name = sess.combos[min(sess.combo_idx, n - 1)].name
                    pts = paths.setdefault(name, [])
                    if len(pts) < 6000 and (not pts or math.hypot(robot.x - pts[-1][0], robot.z - pts[-1][1]) >= PATH_MIN_STEP_M):
                        pts.append([float(robot.x), float(robot.z), float(robot.current_tile()[2])])
                    now = time.monotonic()
                    if live is not None and now - last_pub >= LIVE_MAP_INTERVAL_S:
                        last_pub = now
                        live.publish(ctx.job_id, maps.live(name, robot, pts))
                for res in sess.results:
                    if res.combo_name not in done:
                        done.add(res.combo_name)
                        rows.append(_record_result(ctx, res, speed, maps, paths.get(res.combo_name), scene_hash))
                        ctx.log(f"{res.combo_name}: F1 {res.f1:.2f}, map {res.coverage_pct:.0f}%")
                idx = min(sess.combo_idx, n - 1)
                frac = (len(done) + (sess.active_step / max(1, sess.total_steps) if len(done) < n else 0.0)) / n
                ctx.progress(frac, f"{min(len(done) + 1, n)}/{n}: {combos[idx].name}")
                ctx.check_cancelled()
                yield
            rows.sort(key=lambda r: (r["f1"], r["map_pct"], -r["vision_ms"]), reverse=True)
            best = rows[0] if rows else None
            summary = {
                "combos": len(rows),
                "max_sim_s": max_sim_s,
                "speed": speed,
                "cam_hz": cam_hz,
                "sources": [{"combo": c.name, "slug": slugify(c.name), **c.source} for c in combos],
                "best": best["combo"] if best else None,
                "best_f1": best["f1"] if best else None,
                "ranking": [{"combo": r["combo"], "slug": r["slug"], "f1": r["f1"], "map_pct": r["map_pct"]} for r in rows],
            }
            if run is not None:
                run.write_json("summary.json", summary)
            return summary
        finally:
            if live is not None:
                live.clear(ctx.job_id)
            release_eval_scene(app.ctx, renderer, rig)

    return eval_job
