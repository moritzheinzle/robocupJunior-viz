"""Eval detector debug view (issue #150): recording, re-render parity, API safety, diagnosis job, scene lifecycle."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from test_server_eval import wait_for  # noqa: F401

PRACTICE = "assets/practice-2027.rcjmaze.json"
PIPE = "file:assets/vision_pipelines/smiley_cognitive_sim.json"
SLUG = "file-smiley-cognitive-sim"
BODY = {"combos": [PIPE], "max_sim_s": 30.0, "speed": 0.28, "cam_hz": 12.0}
STAGES = {"not_visible", "no_contour", "shape_gate", "classifier", "ring_decode", "signal_gate", "reported", "n/a"}


def terminal(c: TestClient, job_id: str) -> dict:
    assert wait_for(lambda: c.get(f"/api/jobs/{job_id}").json()["state"] in ("succeeded", "failed", "cancelled"))
    return c.get(f"/api/jobs/{job_id}").json()


def eval_on(c: TestClient, maze: str | None, body: dict) -> str:
    old = c.get("/api/maze").json()["path"]
    try:
        if maze:
            assert terminal(c, c.post("/api/maze/load", json={"path": maze}).json()["id"])["state"] == "succeeded"
        job = terminal(c, c.post("/api/eval", json=body).json()["id"])
        assert job["state"] == "succeeded", job
        return job["run_id"]
    finally:
        if maze:
            terminal(c, c.post("/api/maze/load", json={"path": old}).json()["id"])


@pytest.fixture(scope="module")
def finished(engine: Engine, tmp_path_factory):
    """One eval on the practice maze (the engine's own maze is the sample maze: the two differ on purpose)."""
    tmp = tmp_path_factory.mktemp("evaldebug")
    with TestClient(create_app(engine, state_dir=tmp / "state", runs_dir=tmp / "runs")) as c:
        yield c, eval_on(c, PRACTICE, BODY), tmp / "runs"


def url(run: str, tail: str = "") -> str:
    return f"/api/runs/{run}/debug{tail}"


def test_recorded_artifacts_hold_no_images(finished) -> None:
    c, run, root = finished
    art = next(root.glob(f"*/artifacts"))
    assert (art / "debug" / "scene.json").is_file()
    base = art / "combos" / SLUG / "debug"
    assert {p.name for p in base.iterdir()} >= {"graph.json", "frames.npz", "meta.json"}
    assert not list(art.rglob("*.jpg")) and not [p for p in base.iterdir() if p.suffix in (".png", ".jpg")]
    scene = __import__("json").loads((art / "debug" / "scene.json").read_text())
    assert scene["render"] == {"cube_size": 320, "width": 640, "height": 480}
    assert scene["maze"]["name"] and scene["lighting"] and scene["fisheye"]["fov_deg"] > 0


def test_info_and_frame_list(finished) -> None:
    c, run, _ = finished
    info = c.get(url(run)).json()
    assert info["available"] and info["width"] == 640 and info["height"] == 480
    assert [x["slug"] for x in info["combos"]] == [SLUG] and info["combos"][0]["frames"] > 100
    fl = c.get(url(run, f"/{SLUG}/frames")).json()
    assert len(fl["frames"]) == info["combos"][0]["frames"] and fl["diagnosis"] == "none"
    assert len(fl["victims"]) == 4  # practice maze
    assert any(f["visible_left"] or f["visible_right"] for f in fl["frames"])
    assert all(v["stage"] is None for v in fl["victims"])  # no diagnosis yet
    assert all(v["best_frame"] is not None for v in fl["victims"] if v["visible_frames"])


def test_rerender_parity_with_the_original_eval(finished) -> None:
    """Re-rendering a frame from its stored pose gives the eval's own detection (label and confidence) there."""
    c, run, _ = finished
    fl = c.get(url(run, f"/{SLUG}/frames")).json()["frames"]
    with_det = [f for f in fl if f["detection"]]
    assert len(with_det) >= 5, "the run must contain detections, otherwise parity proves nothing"
    checked = mism = 0
    for f in with_det + [f for f in fl if not f["detection"]][::5]:
        cams = [f["cam"]] if f["detection"] else ["left", "right"]
        for cam in cams:
            d = c.get(url(run, f"/{SLUG}/frames/{f['index']}"), params={"cam": cam})
            assert d.status_code == 200, d.text
            d = d.json()
            checked += 1
            ok = d["matches_recorded"] is True
            if f["detection"]:
                ok = ok and d["detection"]["label"] == f["detection"]["label"] and abs(d["detection"]["conf"] - f["detection"]["conf"]) < 1e-6
            else:
                ok = ok and d["detection"] is None
            mism += not ok
    print(f"parity: {checked} frame/camera checks, {len(with_det)} detection frames, {mism} mismatches")
    assert checked >= 20 and mism == 0


def test_frame_detail_content_and_images(finished) -> None:
    c, run, _ = finished
    fl = c.get(url(run, f"/{SLUG}/frames")).json()
    vis = next(f for f in fl["frames"] if f["visible_left"] or f["visible_right"])
    cam = "left" if vis["visible_left"] else "right"
    d = c.get(url(run, f"/{SLUG}/frames/{vis['index']}"), params={"cam": cam}).json()
    ops = [n["op"] for n in d["nodes"]]
    assert "find_contours" in ops and "ellipse_filter" in ops and "output" in ops
    assert all({"id", "op", "title", "info", "ms"} <= set(n) for n in d["nodes"])
    assert any(g["box"] for g in d["gt"]) and d["victims"]
    assert all(set(r["src_bbox"]) is not None and len(r["bbox"]) == 4 for r in d["rois"])
    raw = c.get(url(run, f"/{SLUG}/frames/{vis['index']}/image"), params={"cam": cam})
    assert raw.status_code == 200 and raw.headers["content-type"] == "image/jpeg" and raw.content[:2] == b"\xff\xd8"
    node = next(n for n in d["nodes"] if n["has_preview"])
    png = c.get(url(run, f"/{SLUG}/frames/{vis['index']}/image"), params={"cam": cam, "node": node["id"], "fmt": "png"})
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    assert c.get(url(run, f"/{SLUG}/frames/{vis['index']}/image"), params={"cam": cam, "node": 99999}).status_code == 404


def test_private_scene_leaves_the_live_arena_alone(finished, engine: Engine) -> None:
    c, run, _ = finished
    live_before = c.get("/api/maze").json()
    c.get(url(run, f"/{SLUG}/frames/3"), params={"cam": "left"})
    svc = c.app.state.eval_debug
    sc = engine.call(lambda app: (svc._scene.maze.cols, svc._scene.maze.rows, app.maze.cols)).result(10)
    assert sc[:2] == (8, 4) and sc[2] != 8, "the run's maze is rendered while the live maze stays the loaded one"
    assert c.get("/api/maze").json() == live_before


def test_scene_is_replaced_and_released(finished, engine: Engine, monkeypatch) -> None:
    c, run, _ = finished
    run_b = eval_on(c, None, {**BODY, "combos": ["p1-smiley-adaptive-ellipse"], "max_sim_s": 3.0})  # sample maze
    svc = c.app.state.eval_debug
    from rcj_sim.core.eval_debug import DebugScene

    released: list[str] = []
    orig = DebugScene.release
    monkeypatch.setattr(DebugScene, "release", lambda self: (released.append(self.key), orig(self))[1])
    assert c.get(url(run, f"/{SLUG}/frames/2")).status_code == 200
    key_a = engine.call(lambda app: svc._scene.key).result(10)
    slug_b = c.get(url(run_b)).json()["combos"][0]["slug"]
    assert c.get(url(run_b, f"/{slug_b}/frames/2")).status_code == 200
    key_b = engine.call(lambda app: svc._scene.key).result(10)
    assert key_a != key_b and released == [key_a]  # one scene at a time, the old one freed
    svc.shutdown()
    assert engine.call(lambda app: svc._scene).result(10) is None and released == [key_a, key_b]


def test_old_run_without_debug_data(finished) -> None:
    c, run, root = finished
    old = c.post("/api/eval", json={**BODY, "combos": ["p1-smiley-adaptive-ellipse"], "max_sim_s": 2.0}).json()
    done = terminal(c, old["id"])
    run_id = done["run_id"]
    art = root / run_id / "artifacts"
    shutil.rmtree(art / "debug")
    for d in art.glob("combos/*/debug"):
        shutil.rmtree(d)
    info = c.get(url(run_id)).json()
    assert info["available"] is False and "re-run the eval" in info["reason"]
    assert all(not x["has_debug"] for x in info["combos"])
    slug = info["combos"][0]["slug"]
    for tail in (f"/{slug}/frames", f"/{slug}/frames/0", f"/{slug}/frames/0/image", f"/{slug}/diagnosis"):
        r = c.get(url(run_id, tail))
        assert r.status_code == 404 and "re-run the eval" in r.json()["detail"], (tail, r.text)
    assert c.post(url(run_id, f"/{slug}/diagnosis")).status_code == 404


def test_corrupt_debug_data_is_a_clear_error_not_a_crash(finished) -> None:
    c, run, root = finished
    done = terminal(c, c.post("/api/eval", json={**BODY, "combos": ["p1-smiley-adaptive-ellipse"], "max_sim_s": 2.0}).json()["id"])
    art = root / done["run_id"] / "artifacts"
    (art / "debug" / "scene.json").write_text("{not json", encoding="utf-8")
    info = c.get(url(done["run_id"])).json()
    assert info["available"] is False and info["reason"]
    slug = info["combos"][0]["slug"]
    assert c.get(url(done["run_id"], f"/{slug}/frames")).status_code == 404


def test_path_and_index_validation(finished) -> None:
    c, run, _ = finished
    bad = ["..", "a.b", "A", "x" * 80, "a%2F..%2Fb", "..%2F..%2Fetc", "con fig"]
    for combo in bad:
        for tail in ("/frames", "/frames/0", "/frames/0/image", "/diagnosis"):
            r = c.get(url(run, f"/{combo}{tail}"))
            assert r.status_code in (404, 422), (combo, tail, r.status_code)
    for rid in ("..", "nope", "a%2F..", "x" * 200):
        assert c.get(f"/api/runs/{rid}/debug").status_code == 404
    assert c.get(url(run, f"/{SLUG}/frames/-1")).status_code == 404
    assert c.get(url(run, f"/{SLUG}/frames/999999")).status_code == 404
    assert c.get(url(run, f"/{SLUG}/frames/0"), params={"cam": "up"}).status_code == 422
    assert c.get(url(run, f"/{SLUG}/frames/0/image"), params={"fmt": "svg"}).status_code == 422
    assert c.get(url(run, "/other-combo/frames")).status_code == 404


def test_busy_while_a_scene_job_runs(finished) -> None:
    c, run, _ = finished
    job = c.post("/api/eval", json={**BODY, "combos": ["p1-smiley-adaptive-ellipse"], "max_sim_s": 120.0}).json()
    try:
        r = c.get(url(run, f"/{SLUG}/frames/50"), params={"cam": "right"})
        assert r.status_code == 409 and "running" in r.json()["detail"]
        # metadata that needs no GL still works
        assert c.get(url(run, f"/{SLUG}/frames")).status_code == 200
    finally:
        c.post(f"/api/jobs/{job['id']}/cancel")
        terminal(c, job["id"])


def test_diagnosis_job_result_cache_and_consistency(finished) -> None:
    c, run, root = finished
    job = c.post(url(run, f"/{SLUG}/diagnosis")).json()
    assert job["kind"] == "eval.diagnosis" and job["run_id"] is None
    again = c.post(url(run, f"/{SLUG}/diagnosis")).json()
    assert again["id"] == job["id"], "a running diagnosis is reused"
    assert terminal(c, job["id"])["state"] == "succeeded"
    d = c.get(url(run, f"/{SLUG}/diagnosis")).json()
    fl = c.get(url(run, f"/{SLUG}/frames")).json()
    assert fl["diagnosis"] == "ready" and len(d["victims"]) == 4
    res = c.get(f"/api/runs/{run}/artifacts/combos/{SLUG}/result.json").json()["victims"]
    for v in d["victims"]:
        assert v["stage"] in STAGES
        assert (v["stage"] == "not_visible") == (v["visible_frames"] == 0)
        if res[v["index"]]["status"] == "MATCH" and v["stage"] != "ring_decode":
            assert v["stage"] == "reported"
        if v["stage"] == "reported":
            assert res[v["index"]]["status"] == "MATCH"
        if v["visible_frames"]:
            assert v["best_frame"] is not None and v["stages"]
    assert [v["stage"] for v in fl["victims"]] == [v["stage"] for v in d["victims"]]
    print("diagnosis:", [(v["label"], v["reported"], v["stage"], v["visible_frames"]) for v in d["victims"]])
    assert (root / run / "artifacts" / "combos" / SLUG / "debug" / "diagnosis.json").is_file()
    assert c.get(f"/api/jobs/{job['id']}").json()["progress"] == 1.0


def test_diagnosis_is_cancellable(finished) -> None:
    c, run, root = finished
    p = root / run / "artifacts" / "combos" / SLUG / "debug" / "diagnosis.json"
    p.unlink()
    job = c.post(url(run, f"/{SLUG}/diagnosis")).json()
    c.post(f"/api/jobs/{job['id']}/cancel")
    assert terminal(c, job["id"])["state"] == "cancelled"
    assert not p.exists() and c.get(url(run, f"/{SLUG}/diagnosis")).status_code == 404
    assert c.get(url(run, f"/{SLUG}/frames")).json()["diagnosis"] == "none"


def test_stateful_graph_is_flagged() -> None:
    from rcj_sim.core.eval_debug import graph_is_stateful

    assert graph_is_stateful({"nodes": [{"op": "onnx_classifier", "params": {"temporal_votes": 3}}]})
    assert not graph_is_stateful({"nodes": [{"op": "onnx_classifier", "params": {}}]})


def test_recorded_poses_are_exact(finished) -> None:
    c, run, root = finished
    from rcj_sim.core.eval_debug import read_frames_npz

    frames = read_frames_npz(next(root.glob(f"*/artifacts/combos/{SLUG}/debug/frames.npz")))
    t = np.array([f.sim_time_s for f in frames])
    assert np.all(np.diff(t) > 0) and abs(np.diff(t).mean() - 1 / 12) < 0.01  # one row per camera frame at cam_hz


# -- idle release re-arms when skipped (issue #160) -------------------------------------------------------


class _FakeJobs:
    holder: str | None = "job"

    def resource_holder(self, _name: str) -> str | None:
        return self.holder


class _FakeEngine:
    running = True

    def __init__(self) -> None:
        self.jobs, self.gl_cleanup, self.calls = _FakeJobs(), [], []

    def call(self, fn):
        from concurrent.futures import Future

        self.calls.append(fn)
        f: Future = Future()
        f.set_result(fn(None))
        return f


class _FakeScene:
    def __init__(self, last_used: float) -> None:
        self.last_used, self.released = last_used, False

    def release(self) -> None:
        self.released = True


def _svc(monkeypatch):
    import time

    from rcj_sim.server import eval_debug_service as eds

    monkeypatch.setattr(eds, "SCENE_IDLE_S", 0.05)
    svc = eds.DebugService(_FakeEngine(), None)  # type: ignore[arg-type]
    svc._scene = _FakeScene(time.monotonic() - 10.0)  # type: ignore[assignment]
    return svc


def test_idle_release_skipped_while_busy_then_released(monkeypatch) -> None:
    svc = _svc(monkeypatch)
    sc = svc._scene
    svc._release_idle(None)
    assert not sc.released and svc._timer is not None  # busy: re-armed, not released
    assert wait_for(lambda: len(svc.engine.calls) >= 2, timeout=2.0)  # timer fired again
    svc.engine.jobs.holder = None
    assert wait_for(lambda: sc.released, timeout=2.0)
    assert svc._scene is None
    svc.shutdown()


def test_idle_no_rearm_after_shutdown(monkeypatch) -> None:
    import time

    svc = _svc(monkeypatch)
    svc._touch()
    timer = svc._timer
    svc.shutdown()
    assert svc._timer is None
    svc._release_idle(None)  # busy + after shutdown: must not re-arm
    svc._touch()
    assert svc._timer is None
    time.sleep(0.15)
    assert not timer.is_alive() and [f.__name__ for f in svc.engine.calls] == ["_release_scene"]


def test_idle_recent_use_rearms_for_remainder(monkeypatch) -> None:
    import time

    svc = _svc(monkeypatch)
    svc.engine.jobs.holder = None
    from rcj_sim.server import eval_debug_service as eds

    monkeypatch.setattr(eds, "SCENE_IDLE_S", 30.0)
    svc._scene.last_used = time.monotonic()
    svc._release_idle(None)
    assert not svc._scene.released and svc._timer is not None and svc._timer.interval > 20.0
    svc.shutdown()
