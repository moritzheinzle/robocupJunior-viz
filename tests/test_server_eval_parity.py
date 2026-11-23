"""Eval parity (#83): `file:` / `tab:` combos, snapshot isolation, live + final SLAM map, `eval` settings."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.eval_job import graph_hash
from rcj_sim.server.jobs import GL_BUDGET_IDLE_S
from rcj_sim.server.settings import AppSettings, SettingsStore, load_settings
from rcj_sim.vision.graph import VisionGraph
from test_server_eval import wait_for  # noqa: F401

PIPE = "assets/vision_pipelines/smiley_default.json"


@pytest.fixture
def client(engine: Engine, tmp_path: Path):
    engine.input.release_all()
    with TestClient(create_app(engine, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs")) as c:
        c.post("/api/arena/robot/reset")
        yield c
    engine.input.release_all()


def tab_detail(c: TestClient, tab_id: str = "t1") -> dict:
    return c.get(f"/api/vision/tabs/{tab_id}").json()


def edit_clahe(c: TestClient, tab_id: str, value: float) -> None:
    t = tab_detail(c, tab_id)
    g = copy.deepcopy(t["graph"])
    node = next(n for n in g["nodes"] if n["op"] == "clahe")
    node["params"]["clip_limit"] = value
    r = c.put(f"/api/vision/tabs/{tab_id}/graph", json={"graph": g, "base_rev": t["rev"]})
    assert r.status_code == 200, r.text


def hash_of_tab(c: TestClient, tab_id: str = "t1") -> str:
    return graph_hash(VisionGraph.from_dict(tab_detail(c, tab_id)["graph"]))


# -- settings ----------------------------------------------------------------------------------------------


def test_eval_settings_defaults_and_validation(tmp_path: Path) -> None:
    s = SettingsStore(tmp_path / "s.json")
    e = s.get().eval
    assert (e.selected, e.max_sim_s, e.speed, e.cam_hz, e.extra_combos) == (None, 120.0, 0.28, 12.0, [])
    for bad in (
        {"eval": {"max_sim_s": 1}},
        {"eval": {"max_sim_s": 601}},
        {"eval": {"speed": 0.05}},
        {"eval": {"cam_hz": 0}},
        {"eval": {"extra_combos": ["/etc/passwd"]}},
        {"eval": {"extra_combos": ["tab:"]}},
        {"eval": {"extra_combos": ["file:" + "x" * 600]}},
        {"eval": {"selected": [""]}},
        {"eval": {"nope": 1}},
    ):
        with pytest.raises(Exception):
            s.apply_patch(bad)
    out = s.apply_patch({"eval": {"selected": ["a", "file:x.json"], "extra_combos": ["file:a.json", "tab:t1", "tab:t1"], "speed": 0.3}})
    assert out.eval.extra_combos == ["file:a.json", "tab:t1"] and out.eval.speed == 0.3
    s.close()


def test_old_settings_file_without_eval_loads(tmp_path: Path) -> None:
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"schema_version": 1, "arena": {"sim_speed": 2.0}, "robot": {}}), encoding="utf-8")
    s = load_settings(p)
    assert s.arena.sim_speed == 2.0 and s.eval == AppSettings().eval
    # an invalid saved section falls back as a whole (existing behaviour for every section), without crashing
    p.write_text(json.dumps({"schema_version": 1, "eval": {"max_sim_s": 99999}}), encoding="utf-8")
    assert load_settings(p).eval.max_sim_s == 120.0


# -- combo refs --------------------------------------------------------------------------------------------


def test_check_file_and_tab_refs(client: TestClient) -> None:
    r = client.post("/api/eval/combos/check", json={"ref": f"file:{PIPE}"})
    assert r.status_code == 200, r.text
    assert r.json()["id"] == f"file:{PIPE}" and r.json()["kind"] == "file" and r.json()["removable"]
    r = client.post("/api/eval/combos/check", json={"ref": "tab:t1"})
    assert r.status_code == 200 and r.json()["kind"] == "tab" and r.json()["name"].startswith("Tab: ")


@pytest.mark.parametrize(
    "ref",
    [
        "file:../../etc/passwd",
        "file:assets/../../etc/passwd",
        "file:/etc/passwd",
        "file:assets/vision_pipelines/../../pyproject.toml",
        "file:assets/vision_pipelines/nope.json",
        "file:assets/vision_pipelines",
        "file:assets/sample_maze.json.txt",
        "file:",
        "tab:nope",
        "tab:",
        "http://localhost/x.json",
        "preset:1",
    ],
)
def test_bad_refs_rejected(client: TestClient, ref: str) -> None:
    assert client.post("/api/eval/combos/check", json={"ref": ref}).status_code == 422
    assert client.post("/api/eval", json={"combos": [ref], "max_sim_s": 6.0}).status_code == 422


def test_symlink_out_of_roots_rejected(client: TestClient, engine: Engine, tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    link = Path(engine.root_dir) / "assets" / "vision_pipelines" / "zz_link_test.json"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("no symlinks")
    try:
        ref = f"file:{link.relative_to(engine.root_dir)}"
        assert client.post("/api/eval/combos/check", json={"ref": ref}).status_code == 422
    finally:
        link.unlink()


def test_extra_combos_listed_from_settings(client: TestClient) -> None:
    refs = [f"file:{PIPE}", "tab:t1", "tab:gone", "file:../x.json"]
    assert client.patch("/api/settings", json={"eval": {"extra_combos": refs}}).status_code == 200
    combos = client.get("/api/eval/combos").json()["combos"]
    extra = [c for c in combos if c["removable"]]
    assert [c["id"] for c in extra] == [f"file:{PIPE}", "tab:t1"]  # unresolved refs are skipped, not fatal
    assert not any(c["default_enabled"] for c in extra)


# -- a run with file + tab combos ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def parity(engine: Engine, tmp_path_factory):
    """One short run: a file combo and a tab combo; the tab is edited while the job runs. Collects live maps."""
    tmp = tmp_path_factory.mktemp("parity")
    with TestClient(create_app(engine, state_dir=tmp / "state", runs_dir=tmp / "runs")) as c:
        before = hash_of_tab(c)
        t0 = engine.tick_count
        w0 = time.perf_counter()
        r = c.post("/api/eval", json={"combos": [f"file:{PIPE}", "tab:t1"], "max_sim_s": 12.0, "cam_hz": 12.0})
        assert r.status_code == 200, r.text
        job = r.json()
        edit_clahe(c, "t1", 7.5)  # after submit: must not reach the running eval
        after_edit = hash_of_tab(c)
        lives: list[dict] = []
        while c.get(f"/api/jobs/{job['id']}").json()["state"] in ("queued", "running"):
            m = c.get("/api/eval/live").json()
            if m:
                lives.append(m)
            time.sleep(0.1)
            assert time.perf_counter() - w0 < 120
        dt = time.perf_counter() - w0
        info = {"before": before, "after_edit": after_edit, "ticks_per_s": (engine.tick_count - t0) / dt}
        job = c.get(f"/api/jobs/{job['id']}").json()
        yield c, job, lives, info


def test_run_records_sources_and_snapshot(parity) -> None:
    c, job, _, info = parity
    assert job["state"] == "succeeded", job
    assert info["before"] != info["after_edit"]  # the live tab really changed
    run = c.get(f"/api/runs/{job['run_id']}").json()
    srcs = {s["kind"]: s for s in run["config"]["sources"]}
    assert srcs["file"]["path"] == PIPE and len(srcs["file"]["file_sha256"]) == 16 and srcs["file"]["graph_hash"]
    assert srcs["tab"]["tab_id"] == "t1" and srcs["tab"]["graph_hash"] == info["before"]  # submit-time graph
    slug = next(s["slug"] for s in run["summary"]["sources"] if s["kind"] == "tab")
    snap = c.get(f"/api/runs/{run['id']}/artifacts/combos/{slug}/graph.json").json()
    assert graph_hash(VisionGraph.from_dict(snap)) == info["before"]
    assert hash_of_tab(c) == info["after_edit"]  # evaluating the snapshot did not touch the live tab
    clahe = next(n for n in snap["nodes"] if n["op"] == "clahe")
    assert clahe["params"]["clip_limit"] != 7.5


def test_final_map_artifact(parity) -> None:
    c, job, _, _ = parity
    rid = job["run_id"]
    rows = [r for r in c.get(f"/api/runs/{rid}/metrics").json()["metrics"] if r.get("event") == "combo"]
    assert len(rows) == 2
    for r in rows:
        assert r["map"] == f"combos/{r['slug']}/map.json"
        m = c.get(f"/api/runs/{rid}/artifacts/{r['map']}").json()
        assert m["final"] is True and m["slug"] == r["slug"] and m["robot"] is None
        assert m["visited"] and m["gt_walls"] and m["tof_walls"]
        assert abs(m["coverage_pct"] - r["map_pct"]) < 1e-6
        assert 2 <= len(m["path"]) <= 600
        known = sum(1 for k, v in m["tof_walls"].items() for side in v if side in m["gt_walls"].get(k, []))
        assert known > 0


def test_live_map_during_run(parity) -> None:
    _, job, lives, info = parity
    assert len(lives) >= 3, "live map should be available while the run is going"
    assert all(m["final"] is False and m["job_id"] == job["id"] for m in lives)
    assert lives[-1]["sim_time_s"] > lives[0]["sim_time_s"] and lives[-1]["robot"] is not None
    assert len(lives[-1]["visited"]) >= len(lives[0]["visited"])
    # A saturating GL job (the eval) takes up to GL_BUDGET_IDLE_S per tick, so ~1/budget ticks/s is the ceiling
    # (#113 doubled the budget to 60 ms; the old fixed 20/s assumed 30 ms). Not starved means clearly above
    # the 10/s idle wait the loop falls back to without GL work.
    min_tps = 0.75 / GL_BUDGET_IDLE_S
    assert info["ticks_per_s"] >= min_tps, f"engine only ticked {info['ticks_per_s']:.1f}/s (< {min_tps:.1f}) during the run"


def test_live_map_cleared_after_run(parity) -> None:
    c, *_ = parity
    assert c.get("/api/eval/live").json() is None
