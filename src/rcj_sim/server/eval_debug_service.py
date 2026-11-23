"""Service behind the eval detector debug view (issue #150).

Threading: every GL call (private scene build, camera render, release) runs on the engine thread via ``Engine.call`` or
inside the diagnosis GL job. Graph evaluation and GT projection are CPU work that runs on the request thread (or, in the
diagnosis job, on a small worker pool) against a private copy of the stored graph; the live Vision tabs, the loaded
maze, the robot and the live renderer are never touched.

The private scene (renderer + rig of the *run's* maze) is cached by scene hash (one at a time), released when another
scene is needed, after ``SCENE_IDLE_S`` without use, and at engine shutdown (``Engine.gl_cleanup``).
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.eval_debug import (
    DebugBundle,
    DebugGeometry,
    DebugScene,
    FrameEval,
    GraphRunner,
    NoDebugData,
    has_debug,
    load_bundle,
    read_json,
)
from ..core.eval_diagnosis import VictimDiag, analyze_frame
from ..core.maze_evaluator import _expected_sub_label, is_decoy_victim
from .engine import Engine
from .jobs import JobContext, JobInfo, JobSpec
from .runs import RunStore
from .schemas.eval_debug import (
    CandidateRow,
    DebugComboInfo,
    DebugInfo,
    DetectionDto,
    Diagnosis,
    FalsePositiveRow,
    FrameDetail,
    FrameList,
    FrameRow,
    GtBox,
    NodeRow,
    RoiRow,
    VictimFrameStatus,
    VictimRow,
)

SCENE_IDLE_S = 90.0
RENDER_TIMEOUT_S = 90.0
FRAME_CACHE = 6
RUNNER_CACHE = 4
MAX_CANDIDATES_OUT = 30
DIAG_VERSION = 1
RUN_RE = re.compile(r"^[A-Za-z0-9_-]{1,96}$")
SLUG_RE = re.compile(r"^[a-z0-9-]{1,60}$")


class BadRef(ValueError):
    """Run id or combo slug has an unsafe shape (404 at the API)."""


class Busy(RuntimeError):
    """A scene job holds the GL resource; the message names it."""


class _LRU:
    def __init__(self, size: int) -> None:
        self.size, self._d, self._lock = size, OrderedDict(), threading.Lock()

    def get(self, key: Any) -> Any:
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
        return None

    def put(self, key: Any, value: Any) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


class DebugService:
    def __init__(self, engine: Engine, runs: RunStore) -> None:
        self.engine, self.runs = engine, runs
        self._scene: DebugScene | None = None  # engine thread only
        self._bundles, self._geoms = _LRU(4), _LRU(3)
        self._pairs, self._evals, self._runners = _LRU(FRAME_CACHE), _LRU(FRAME_CACHE), _LRU(RUNNER_CACHE)
        self._lists = _LRU(4)
        self._timer: threading.Timer | None = None
        self._closed = False
        self._diag_jobs: dict[tuple[str, str], str] = {}
        self._lock = threading.Lock()
        engine.gl_cleanup.append(self._release_scene)

    # -- lookup ---------------------------------------------------------------------------------------------

    def art_dir(self, run_id: str) -> Path:
        if not RUN_RE.match(run_id):
            raise BadRef("bad run id")
        try:
            return self.runs.run_dir(run_id) / "artifacts"
        except KeyError:
            raise BadRef("unknown run") from None

    @staticmethod
    def check_slug(slug: str) -> str:
        if not SLUG_RE.match(slug):
            raise BadRef("bad combo")
        return slug

    def _combo_dir(self, run_id: str, slug: str) -> Path:
        d = self.art_dir(run_id) / "combos" / self.check_slug(slug)
        if not d.resolve().is_relative_to((self.art_dir(run_id) / "combos").resolve()):
            raise BadRef("bad combo")
        return d

    def bundle(self, run_id: str, slug: str) -> DebugBundle:
        art = self.art_dir(run_id)
        self._combo_dir(run_id, slug)
        meta = art / "combos" / slug / "debug" / "meta.json"
        stamp = meta.stat().st_mtime_ns if meta.is_file() else 0
        key = (run_id, slug, stamp)
        b = self._bundles.get(key)
        if b is None:
            b = load_bundle(art, slug)  # NoDebugData
            self._bundles.put(key, b)
        return b

    def info(self, run_id: str) -> DebugInfo:
        art = self.art_dir(run_id)
        combos: list[DebugComboInfo] = []
        reason = ""
        w = h = 0
        cdir = art / "combos"
        slugs = sorted(p.name for p in cdir.iterdir() if p.is_dir()) if cdir.is_dir() else []
        for slug in slugs:
            if not SLUG_RE.match(slug):
                continue
            name = slug
            try:
                name = str(read_json(cdir / slug / "result.json").get("combo", slug))
            except Exception:  # noqa: BLE001
                pass
            if not has_debug(art, slug):
                combos.append(DebugComboInfo(slug=slug, name=name, frames=0, has_debug=False))
                continue
            try:
                b = self.bundle(run_id, slug)
            except NoDebugData as exc:
                reason = str(exc)
                combos.append(DebugComboInfo(slug=slug, name=name, frames=0, has_debug=False))
                continue
            r = b.scene["render"]
            w, h = int(r["width"]), int(r["height"])
            combos.append(DebugComboInfo(
                slug=slug, name=b.meta.get("combo", name), frames=len(b.frames), stateful=bool(b.meta.get("stateful")),
                has_debug=True, has_diagnosis=self.diagnosis_state(run_id, slug)[0] == "ready",
            ))
        ok = any(c.has_debug for c in combos)
        if not ok and not reason:
            reason = "this run has no debug data, re-run the eval"
        return DebugInfo(run_id=run_id, available=ok, reason="" if ok else reason, width=w, height=h, combos=combos)

    # -- caches ---------------------------------------------------------------------------------------------

    def geometry(self, b: DebugBundle) -> DebugGeometry:
        g = self._geoms.get(b.scene_hash)
        if g is None:
            g = DebugGeometry(b.scene)
            self._geoms.put(b.scene_hash, g)
        return g

    def runner(self, run_id: str, b: DebugBundle) -> GraphRunner:
        key = (run_id, b.slug, b.meta.get("graph_hash"))
        r = self._runners.get(key)
        if r is None:
            r = GraphRunner(b.graph, b.fisheye())
            self._runners.put(key, r)
        return r

    # -- GL (engine thread) ---------------------------------------------------------------------------------

    def _scene_for(self, app: Any, b: DebugBundle) -> DebugScene:
        sc = self._scene
        if sc is not None and sc.key != b.scene_hash:
            self._release_scene(app)
            sc = None
        if sc is None:
            sc = self._scene = DebugScene(app.ctx, b)
        sc.last_used = time.monotonic()
        return sc

    def _release_scene(self, _app: Any = None) -> None:
        sc, self._scene = self._scene, None
        if sc is not None:
            sc.release()

    def _release_idle(self, _app: Any) -> None:
        """Engine thread: free the scene when idle; when it is busy or was used recently, re-arm the timer."""
        sc = self._scene
        if sc is None:
            return
        left = SCENE_IDLE_S - (time.monotonic() - sc.last_used)
        if left > 1.0:
            self._arm(left)
        elif self.engine.jobs.resource_holder("scene") is not None:
            self._arm(SCENE_IDLE_S)
        else:
            self._release_scene()

    def _arm(self, delay: float) -> None:
        """Start the (daemon) idle timer unless the service is shut down; replaces a pending one."""
        with self._lock:
            if self._closed:
                return
            if self._timer is not None:
                self._timer.cancel()
            t = threading.Timer(delay, lambda: self._fire(t))
            t.daemon = True
            self._timer = t
            t.start()

    def _fire(self, t: threading.Timer) -> None:
        with self._lock:
            if self._closed or self._timer is not t:
                return
            self._timer = None
        try:
            self.engine.call(self._release_idle)
        except Exception:  # noqa: BLE001
            pass

    def _touch(self) -> None:
        self._arm(SCENE_IDLE_S)

    def shutdown(self) -> None:
        """App shutdown (any thread): stop the idle timer and free the private scene on the engine thread."""
        with self._lock:
            self._closed = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        if self.engine.running:
            try:
                self.engine.call(self._release_scene).result(10.0)
            except Exception:  # noqa: BLE001
                pass
        try:
            self.engine.gl_cleanup.remove(self._release_scene)
        except ValueError:
            pass

    def check_free(self) -> None:
        holder = self.engine.jobs.resource_holder("scene")
        if holder is not None:
            raise Busy(f"{holder.title} is running; the debug view needs the GL scene, try again when it is done")

    # -- frames ---------------------------------------------------------------------------------------------

    def render_pair(self, run_id: str, b: DebugBundle, idx: int) -> tuple[np.ndarray, np.ndarray, float]:
        key = (run_id, b.slug, b.scene_hash, idx)
        hit = self._pairs.get(key)
        if hit is not None:
            return hit[0], hit[1], 0.0
        self.check_free()
        t0 = time.perf_counter()
        frame = b.frames[idx]
        fut = self.engine.call(lambda app: self._scene_for(app, b).render_pair(frame))
        try:
            left, right = fut.result(RENDER_TIMEOUT_S)
        except TimeoutError:
            raise Busy("the engine did not answer in time") from None
        self._touch()
        self._pairs.put(key, (left, right))
        return left, right, (time.perf_counter() - t0) * 1000.0

    def frame_eval(self, run_id: str, b: DebugBundle, idx: int, cam: str) -> tuple[FrameEval, np.ndarray, float, float]:
        left, right, render_ms = self.render_pair(run_id, b, idx)
        bgr = left if cam == "left" else right
        key = (run_id, b.slug, b.meta.get("graph_hash"), idx, cam)
        ev = self._evals.get(key)
        eval_ms = 0.0
        if ev is None:
            t0 = time.perf_counter()
            ev = self.runner(run_id, b).run(bgr)
            eval_ms = (time.perf_counter() - t0) * 1000.0
            self._evals.put(key, ev)
        return ev, bgr, render_ms, eval_ms

    def frame_list(self, run_id: str, slug: str) -> FrameList:
        b = self.bundle(run_id, slug)
        geom = self.geometry(b)
        diag_state, diag = self.diagnosis_state(run_id, slug)
        lkey = (run_id, slug, b.scene_hash, b.meta.get("graph_hash"))
        cached = self._lists.get(lkey)
        if cached is None:
            rows: list[FrameRow] = []
            vis_n = [0] * len(geom.maze.victims)
            largest: list[tuple[float, int, str]] = [(0.0, -1, "left")] * len(geom.maze.victims)
            for i, f in enumerate(b.frames):
                boxes = geom.gt_boxes(f)
                vis = {c: [v for v, bx in enumerate(boxes[c]) if bx is not None] for c in ("left", "right")}
                for c in ("left", "right"):
                    for v in vis[c]:
                        bx = boxes[c][v]
                        area = float((bx[2] - bx[0]) * (bx[3] - bx[1]))  # type: ignore[index]
                        vis_n[v] += 1
                        if area > largest[v][0]:
                            largest[v] = (area, i, c)
                rows.append(FrameRow(
                    index=i, t=f.sim_time_s, tile=f.tile, cam=f.det_cam or None,  # type: ignore[arg-type]
                    detection=DetectionDto(label=f.det_label, conf=f.det_conf) if f.det_cam else None,
                    visible_left=vis["left"], visible_right=vis["right"],
                ))
            cached = (rows, vis_n, largest)
            self._lists.put(lkey, cached)
        rows, vis_n, largest = cached
        result = self._result(run_id, slug)
        res_victims = result.get("victims", [])
        dmap = {v.index: v for v in diag.victims} if diag else {}
        victims: list[VictimRow] = []
        for vi, v in enumerate(geom.maze.victims):
            ent = res_victims[vi] if vi < len(res_victims) else {}
            d = dmap.get(vi)
            victims.append(VictimRow(
                index=vi, label=f"({v.col},{v.row}) {v.wall_side} {v.type} {_expected_sub_label(v)}", type=str(v.type),
                status=str(ent.get("status", "MISSED")), visible_frames=vis_n[vi],
                best_frame=d.best_frame if d and d.best_frame is not None else (largest[vi][1] if largest[vi][1] >= 0 else None),
                best_cam=d.best_cam if d and d.best_cam else (largest[vi][2] if largest[vi][1] >= 0 else None),  # type: ignore[arg-type]
                stage=d.stage if d else None, furthest=d.furthest if d else None, detail=d.detail if d else "",
                stages=d.stages if d else {},  # type: ignore[arg-type]
            ))
        times = np.array([f.sim_time_s for f in b.frames])
        fps = [
            FalsePositiveRow(
                detected=str(e.get("detected", "")), t=float(e.get("sim_time_s", 0.0)),
                frame=int(np.abs(times - float(e.get("sim_time_s", 0.0))).argmin()) if len(times) else None,
            )
            for e in res_victims if e.get("status") == "FALSE_POS"
        ]
        r = b.scene["render"]
        return FrameList(
            run_id=run_id, combo=slug, name=str(b.meta.get("combo", slug)), width=int(r["width"]), height=int(r["height"]),
            stateful=bool(b.meta.get("stateful")), frames=rows, victims=victims, false_positives=fps, diagnosis=diag_state,
            graph_nodes=sorted({n["op"] for n in b.graph["nodes"]}),
        )

    def frame_detail(self, run_id: str, slug: str, idx: int, cam: str) -> FrameDetail:
        b = self.bundle(run_id, slug)
        if not 0 <= idx < len(b.frames):
            raise IndexError(idx)
        ev, _bgr, render_ms, eval_ms = self.frame_eval(run_id, b, idx, cam)
        geom, f = self.geometry(b), b.frames[idx]
        runner = self.runner(run_id, b)
        boxes = geom.gt_boxes(f)[cam]
        vs = geom.maze.victims
        status = [
            VictimFrameStatus(
                victim=vi, stages=fs.status, detected=fs.detected, failed=fs.failed, detail=fs.detail,  # type: ignore[arg-type]
            )
            for vi, bx in enumerate(boxes) if bx is not None for fs in [analyze_frame(ev, runner.caps, bx, vs[vi])]
        ]
        det = DetectionDto(label=ev.detection[0], conf=ev.detection[1]) if ev.detection else None
        rec = DetectionDto(label=f.det_label, conf=f.det_conf) if f.det_cam else None
        if f.det_cam == cam:
            match: bool | None = det is not None and det.label == rec.label  # type: ignore[union-attr]
        elif not f.det_cam:
            match = det is None
        else:
            match = None
        r = b.scene["render"]
        return FrameDetail(
            run_id=run_id, combo=slug, frame=idx, cam=cam, t=f.sim_time_s,  # type: ignore[arg-type]
            pose={"x": f.x, "y": f.y, "z": f.z, "yaw_rad": f.yaw_rad}, tile=f.tile, width=int(r["width"]), height=int(r["height"]),
            recorded=rec, recorded_cam=f.det_cam or None, detection=det, matches_recorded=match,  # type: ignore[arg-type]
            stateful=bool(b.meta.get("stateful")),
            nodes=[NodeRow(**vars(n)) for n in ev.nodes],
            rois=[RoiRow(**vars(x)) for x in ev.rois],
            candidates=[CandidateRow(src_bbox=c.src_bbox, area=c.area, rejected=c.reason) for c in ev.candidates[:MAX_CANDIDATES_OUT]],
            gt=[GtBox(victim=vi, label=f"{v.type} {v.subtype}", box=boxes[vi]) for vi, v in enumerate(vs)],
            victims=status, render_ms=render_ms, eval_ms=eval_ms,
        )

    @staticmethod
    def encode(img: np.ndarray, fmt: str) -> tuple[bytes, str]:
        if fmt == "png":
            ok, buf = cv2.imencode(".png", img)
            media = "image/png"
        else:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            media = "image/jpeg"
        if not ok:
            raise RuntimeError("image encode failed")
        return buf.tobytes(), media

    # -- diagnosis ------------------------------------------------------------------------------------------

    def _result(self, run_id: str, slug: str) -> dict[str, Any]:
        try:
            return read_json(self._combo_dir(run_id, slug) / "result.json")
        except Exception:  # noqa: BLE001
            return {}

    def diagnosis_path(self, run_id: str, slug: str) -> Path:
        return self._combo_dir(run_id, slug) / "debug" / "diagnosis.json"

    def diagnosis_state(self, run_id: str, slug: str) -> tuple[str, Diagnosis | None]:
        p = self.diagnosis_path(run_id, slug)
        if not p.is_file():
            return "none", None
        try:
            raw = read_json(p)
            b = self.bundle(run_id, slug)
            if raw.get("version") != DIAG_VERSION or raw.get("scene_hash") != b.scene_hash or raw.get("graph_hash") != b.meta.get("graph_hash"):
                return "stale", None
            return "ready", Diagnosis(**{k: raw[k] for k in Diagnosis.model_fields})
        except Exception:  # noqa: BLE001
            return "stale", None

    def submit_diagnosis(self, run_id: str, slug: str, force: bool = False) -> JobInfo:
        b = self.bundle(run_id, slug)
        key = (run_id, slug)
        with self._lock:
            jid = self._diag_jobs.get(key)
        if jid is not None:
            try:
                info = self.engine.jobs.info(jid)
                if info.state in ("queued", "running"):
                    return info
            except KeyError:
                pass
        spec = JobSpec(
            kind="eval.diagnosis", title=f"Detector diagnosis ({b.meta.get('combo', slug)})",
            params={"run_id": run_id, "combo": slug}, executor="gl", resources={"scene"},
        )
        info = self.engine.jobs.submit(spec, self._diagnosis_job(run_id, b))
        with self._lock:
            self._diag_jobs[key] = info.id
        return info

    def _diagnosis_job(self, run_id: str, b: DebugBundle):
        svc = self

        def job(ctx: JobContext, app: Any):
            geom = svc.geometry(b)
            maze = geom.maze
            res_victims = svc._result(run_id, b.slug).get("victims", [])
            local = threading.local()

            def runner() -> GraphRunner:
                r = getattr(local, "r", None)
                if r is None:
                    r = local.r = GraphRunner(b.graph, b.fisheye())
                return r

            def analyse(i: int, cam: str, img: np.ndarray, vis: list[tuple[int, Any]]):
                rn = runner()
                ev = rn.run(img)
                return [(i, cam, vi, analyze_frame(ev, rn.caps, box, maze.victims[vi])) for vi, box in vis]

            pool = ThreadPoolExecutor(2, thread_name_prefix="eval-diag")
            pending: list[Future] = []
            done: list[tuple[int, str, int, Any]] = []
            analyzed = 0
            n = len(b.frames)
            try:
                ctx.progress(0.0, "Rendering visible frames")
                for i, f in enumerate(b.frames):
                    ctx.check_cancelled()
                    boxes = geom.gt_boxes(f)
                    vis = {c: [(vi, bx) for vi, bx in enumerate(boxes[c]) if bx is not None] for c in ("left", "right")}
                    if vis["left"] or vis["right"]:
                        left, right = svc._scene_for(app, b).render_pair(f)
                        analyzed += 1
                        for cam, img in (("left", left), ("right", right)):
                            if vis[cam]:
                                pending.append(pool.submit(analyse, i, cam, img, vis[cam]))
                    while len([p for p in pending if not p.done()]) > 6:
                        ctx.check_cancelled()
                        yield
                    ctx.progress(0.9 * (i + 1) / n, f"frame {i + 1}/{n}")
                    yield
                while any(not p.done() for p in pending):
                    ctx.check_cancelled()
                    ctx.progress(0.95, "Evaluating the graph")
                    yield
                for p in pending:
                    done += p.result()
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            diags = []
            for vi, v in enumerate(maze.victims):
                ent = res_victims[vi] if vi < len(res_victims) else {}
                d = VictimDiag(index=vi, label=f"({v.col},{v.row}) {v.wall_side} {v.type} {_expected_sub_label(v)}",
                               reported=str(ent.get("status", "MISSED")))
                for (fi, cam, v_i, fs) in sorted((x for x in done if x[2] == vi), key=lambda x: (x[0], x[1])):
                    d.add(fi, cam, fs)
                exp = _expected_sub_label(v)
                d.finish(sub_ok=v.type != "cognitive" or exp in str(ent.get("detected", "")))
                if is_decoy_victim(v):  # not an expected victim: no stage can lose it
                    d.stage, d.detail = "n/a", "decoy (not an expected victim)"
                diags.append(d.to_dict())
            doc = {
                "version": DIAG_VERSION, "scene_hash": b.scene_hash, "graph_hash": b.meta.get("graph_hash"), "run_id": run_id,
                "combo": b.slug, "frames_total": n, "frames_analyzed": analyzed, "victims": diags,
            }
            svc.runs.handle(run_id).write_json(f"combos/{b.slug}/debug/diagnosis.json", doc)
            svc._lists.clear()
            svc._touch()
            ctx.progress(1.0, "Done")
            return {"victims": len(diags), "frames_analyzed": analyzed}

        return job
