"""Maze evaluation as a GL-slice job (chunk A3): run + artifacts + replay, and the live arena stays interactive."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from test_stream_perf import MAIN, _BenchClient

COMBOS = ["p1-smiley-adaptive-ellipse", "p5-canny-convexhull"]
BODY = {"combos": COMBOS, "max_sim_s": 6.0, "speed": 0.28, "cam_hz": 12.0}


def wait_for(pred: Callable[[], bool], timeout: float = 90.0, step: float = 0.05) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return False


@pytest.fixture
def client(engine: Engine, tmp_path: Path):
    engine.input.release_all()
    with TestClient(create_app(engine, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs")) as c:
        c.post("/api/arena/robot/reset")
        yield c
    engine.input.release_all()


def run_eval(client: TestClient, body: dict | None = None) -> dict:
    r = client.post("/api/eval", json=body or BODY)
    assert r.status_code == 200, r.text
    job = r.json()
    assert wait_for(lambda: client.get(f"/api/jobs/{job['id']}").json()["state"] in ("succeeded", "failed", "cancelled"))
    return client.get(f"/api/jobs/{job['id']}").json()


@pytest.fixture(scope="module")
def finished(engine: Engine, tmp_path_factory):
    """One short 2-combo eval, shared by the tests that only read its run."""
    tmp = tmp_path_factory.mktemp("eval")
    with TestClient(create_app(engine, state_dir=tmp / "state", runs_dir=tmp / "runs")) as c:
        job = run_eval(c)
        assert job["state"] == "succeeded", job
        yield c, job


def test_combos_endpoint(client: TestClient) -> None:
    combos = client.get("/api/eval/combos").json()["combos"]
    ids = [c["id"] for c in combos]
    assert COMBOS[0] in ids and COMBOS[1] in ids and len(set(ids)) == len(ids)
    assert any(c["kind"] == "preset" for c in combos)
    assert any(c["default_enabled"] for c in combos)


def test_validation(client: TestClient) -> None:
    assert client.post("/api/eval", json={**BODY, "combos": ["nope"]}).status_code == 422
    assert client.post("/api/eval", json={**BODY, "combos": []}).status_code == 422
    assert client.post("/api/eval", json={**BODY, "max_sim_s": 0.1}).status_code == 422


def test_eval_creates_run_with_metrics_and_artifacts(finished) -> None:
    client, job = finished
    assert job["run_id"] and job["resources"] == ["scene"]  # serialized against maze loads
    run = client.get(f"/api/runs/{job['run_id']}").json()
    assert run["kind"] == "eval" and run["status"] == "succeeded"
    assert run["config"]["max_sim_s"] == 6.0 and run["summary"]["combos"] == 2
    rows = client.get(f"/api/runs/{run['id']}/metrics").json()["metrics"]
    rows = [r for r in rows if r.get("event") == "combo"]
    assert sorted(r["slug"] for r in rows) == sorted(COMBOS)
    for r in rows:
        for k in ("f1", "tp", "fp", "fn", "map_pct", "vision_ms", "speed"):
            assert k in r
        assert r["replay"] == f"combos/{r['slug']}/replay.npz" and r["replay_frames"] > 5

    res = client.get(f"/api/runs/{run['id']}/artifacts/combos/{COMBOS[0]}/result.json").json()
    assert res["victims"], "the sample maze has victims"
    v = res["victims"][0]
    assert {"expected", "detected", "status", "pose"} <= set(v)
    snap = next((x for x in res["victims"] if x["snapshot"]), None)
    if snap is not None:
        r = client.get(f"/api/runs/{run['id']}/artifacts/{snap['snapshot']}")
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    npz = client.get(f"/api/runs/{run['id']}/artifacts/combos/{COMBOS[0]}/replay.npz")
    assert npz.status_code == 200 and npz.content[:2] == b"PK"


def test_artifact_path_checks(finished) -> None:
    client, job = finished
    rid = job["run_id"]
    assert client.get(f"/api/runs/{rid}/artifacts/summary.json").status_code == 200
    assert client.get(f"/api/runs/{rid}/artifacts/combos").status_code == 404  # a directory
    assert client.get(f"/api/runs/{rid}/artifacts/nope.png").status_code == 404
    assert client.get(f"/api/runs/{rid}/artifacts/%2e%2e/run.json").status_code == 404
    assert client.get(f"/api/runs/{rid}/artifacts/..%2f..%2frun.json").status_code == 404
    assert client.get("/api/runs/unknown/artifacts/summary.json").status_code == 404


def test_replay_from_run(finished) -> None:
    client, job = finished
    rid = job["run_id"]
    rows = [r for r in client.get(f"/api/runs/{rid}/metrics").json()["metrics"] if r.get("event") == "combo"]
    n = rows[0]["replay_frames"]
    st = client.post("/api/arena/replay/from-run", json={"run_id": rid, "combo": rows[0]["combo"], "play": False})
    assert st.status_code == 200, st.text
    assert st.json()["loaded"] and st.json()["length"] == n and not st.json()["playing"]
    assert client.post("/api/arena/replay/seek", json={"idx": n - 1}).json()["idx"] == n - 1
    assert client.post("/api/arena/replay/from-run", json={"run_id": rid, "combo": "nope"}).status_code == 404
    assert client.post("/api/arena/replay/from-run", json={"run_id": "nope", "combo": "x"}).status_code == 404
    client.delete("/api/arena/replay")


def test_replay_npz_roundtrip(finished, tmp_path: Path) -> None:
    from rcj_sim.server.eval_job import read_replay_npz

    client, job = finished
    p = client.app.state.runs.run_dir(job["run_id"]) / "artifacts" / "combos" / COMBOS[1] / "replay.npz"
    frames = read_replay_npz(p)
    assert len(frames) > 5 and frames[-1].sim_time_s > frames[0].sim_time_s
    with np.load(p, allow_pickle=False) as d:
        assert set(d.files) == {"sim_time_s", "x", "y", "z", "yaw_rad", "pitch_rad", "nav_state"}


def test_cancel_marks_run_cancelled(client: TestClient, engine: Engine) -> None:
    job = client.post("/api/eval", json={**BODY, "max_sim_s": 60.0}).json()
    assert wait_for(lambda: client.get(f"/api/jobs/{job['id']}").json()["state"] == "running", 20)
    client.post(f"/api/jobs/{job['id']}/cancel")
    assert wait_for(lambda: client.get(f"/api/jobs/{job['id']}").json()["state"] == "cancelled", 20)
    assert client.get(f"/api/runs/{job['run_id']}").json()["status"] == "cancelled"
    # the live robot was never touched and the engine still answers
    assert client.get("/api/arena/state").status_code == 200


def test_arena_stream_keeps_rendering_during_eval(client: TestClient, engine: Engine) -> None:
    """The eval uses its own robot/renderer: the live arena renders and stays responsive while it runs."""
    hub = engine.hub
    c = _BenchClient(engine)
    c.t.start()
    try:
        sub = hub.subscribe(c, MAIN, 640, 360, 1.0)
        time.sleep(1.0)
        engine.input.set_auto_explore(True)
        time.sleep(0.5)
        n0, t0, tick0 = c.counts.get(sub.sid, 0), time.perf_counter(), engine.tick_count
        job = client.post("/api/eval", json={**BODY, "max_sim_s": 30.0}).json()
        # engine commands (what every REST call uses) must keep being answered quickly
        lat: list[float] = []
        while client.get(f"/api/jobs/{job['id']}").json()["state"] in ("queued", "running"):
            t = time.perf_counter()
            client.get("/api/arena/state")
            lat.append(time.perf_counter() - t)
            time.sleep(0.05)
            assert time.perf_counter() - t0 < 120
        dt = time.perf_counter() - t0
        frames = c.counts.get(sub.sid, 0) - n0
        ticks = engine.tick_count - tick0
        assert client.get(f"/api/jobs/{job['id']}").json()["state"] == "succeeded"
    finally:
        engine.input.set_auto_explore(False)
        c.stop = True
        hub.unsubscribe_client(c)
        c.t.join(2)
    fps, tps = frames / dt, ticks / dt
    print(f"eval ran {dt:.1f}s: arena.main {fps:.1f} fps, {tps:.1f} sim ticks/s, max REST latency {max(lat) * 1000:.0f} ms")
    assert fps >= 20.0, f"arena.main only {fps:.1f} fps during the eval"
    assert tps >= 20.0
    assert max(lat) < 2.0


def _wait_terminal(client: TestClient, job_id: str) -> dict:
    assert wait_for(lambda: client.get(f"/api/jobs/{job_id}").json()["state"] in ("succeeded", "failed", "cancelled"))
    return client.get(f"/api/jobs/{job_id}").json()


def test_eval_after_maze_load_runs_on_new_maze(client: TestClient, engine: Engine) -> None:
    """eval holds 'scene': started right after maze.load it queues behind it and sees the new maze (no 409)."""
    practice = "assets/practice-2027.rcjmaze.json"
    old = client.get("/api/maze").json()["path"]
    try:
        load = client.post("/api/maze/load", json={"path": practice}).json()
        job = client.post("/api/eval", json={**BODY, "max_sim_s": 2.0, "combos": COMBOS[:1]})
        assert job.status_code == 200 and "scene" in job.json()["resources"]
        done = _wait_terminal(client, job.json()["id"])
        assert done["state"] == "succeeded", done
        assert client.get(f"/api/jobs/{load['id']}").json()["state"] == "succeeded"
        inputs = client.get(f"/api/runs/{done['run_id']}").json()["inputs"]
        assert (inputs["cols"], inputs["rows"]) == (8, 4)
    finally:
        r = client.post("/api/maze/load", json={"path": old})
        _wait_terminal(client, r.json()["id"])
