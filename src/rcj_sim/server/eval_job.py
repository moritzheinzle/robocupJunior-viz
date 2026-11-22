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
* ``artifacts/summary.json``; the same summary is stored in ``run.json`` (``summary``).
"""

from __future__ import annotations

import copy
import re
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
    discover_pipeline_combos,
    start_eval_session,
    step_eval_session,
)
from ..core.robot_controller import ReplayFrame
from .jobs import JobContext

STEP_BUDGET_MS = 3.0  # per generator slice; one ToF/physics step or one camera render is the granularity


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


def resolve_combos(root_dir: Path, ids: list[str], speed: float) -> list[EvalCombo]:
    """Map combo ids (slugs) to ``EvalCombo``; raises ``KeyError`` for unknown ids."""
    pool = {slugify(c.name): c for c in discover_pipeline_combos(root_dir) + default_eval_combos()}
    out: list[EvalCombo] = []
    for i in ids:
        if i not in pool:
            raise KeyError(i)
        out.append(replace(pool[i], target_speed=float(speed)))
    return out


def _drain_gl_errors() -> None:
    """PyOpenGL raises on a stale GL error flag; releasing renderers can leave one behind."""
    from OpenGL import GL as gl

    for _ in range(16):
        if gl.glGetError() == gl.GL_NO_ERROR:
            break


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


def _record_result(ctx: JobContext, res: EvalResult, speed: float) -> dict[str, Any]:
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
    }
    if run is not None and res.replay_frames:
        row["replay"] = f"combos/{slug}/replay.npz"
        run.add_artifact(write_replay_npz(res.replay_frames), row["replay"])
    if run is not None:
        run.write_json(f"combos/{slug}/result.json", {**row, "victims": victims})
    ctx.metric(**row)
    return row


def make_eval_job(combos: list[EvalCombo], max_sim_s: float, speed: float, cam_hz: float):
    """Build the generator ``fn(ctx, app)`` for ``JobManager.submit`` (executor ``gl``)."""

    def eval_job(ctx: JobContext, app: Any):
        maze = app.maze
        run = ctx.run
        if run is not None:
            run.update(inputs={"maze": maze.name, "cols": maze.cols, "rows": maze.rows})
        ctx.progress(0.0, "Building evaluation scene")
        yield
        _drain_gl_errors()
        renderer, rig, aabbs = build_eval_scene(app.ctx, maze)
        try:
            yield
            sess = start_eval_session(
                maze=maze,
                combos=combos,
                renderer=renderer,
                rig=rig,
                wall_aabbs=aabbs,
                lighting=copy.deepcopy(app.lighting),
                fisheye=copy.deepcopy(app.fisheye),
                max_sim_s=max_sim_s,
                cam_hz=cam_hz,
            )
            n = len(combos)
            done: set[str] = set()
            rows: list[dict[str, Any]] = []
            while not sess.done:
                step_eval_session(sess, budget_ms=STEP_BUDGET_MS)
                for res in sess.results:
                    if res.combo_name not in done:
                        done.add(res.combo_name)
                        rows.append(_record_result(ctx, res, speed))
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
                "best": best["combo"] if best else None,
                "best_f1": best["f1"] if best else None,
                "ranking": [{"combo": r["combo"], "slug": r["slug"], "f1": r["f1"], "map_pct": r["map_pct"]} for r in rows],
            }
            if run is not None:
                run.write_json("summary.json", summary)
            return summary
        finally:
            # moderngl remembers the last bound framebuffer; if that is one of ours and we delete it, the next
            # ``ctx.framebuffer(...)`` anywhere fails with INVALID_OPERATION. Rebind the default one first.
            try:
                app.ctx.detect_framebuffer(0).use()
            except Exception:  # noqa: BLE001
                pass
            for obj in (rig, renderer):
                try:
                    obj.release()
                except Exception:  # noqa: BLE001
                    pass
            _drain_gl_errors()

    return eval_job
