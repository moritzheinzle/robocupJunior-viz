"""Maze API (chunk B1): doc round trips, REST, non-blocking rebuild, maze.changed, generator, export."""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rcj_sim.core.maze_generator import maze_data_to_rcjmaze_2027
from rcj_sim.core.maze_schema import MazeData, load_maze, maze_data_to_v1_dict, maze_from_dict
from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.maze_convert import doc_to_maze, maze_to_doc
from rcj_sim.server.schemas.maze import MazeDoc
from test_server_arena_api import wait_for
from test_server_streams import ws_session  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "assets/sample_maze.json"
PRACTICE = "assets/practice-2027.rcjmaze.json"


# -- helpers -----------------------------------------------------------------------------------------------------


def _plain(maze: MazeData) -> Any:
    """MazeData as plain data; ``ramp_end_elevation_m`` of flat tiles is meaningless and dropped."""
    d = dataclasses.asdict(maze)
    d = {k: v for k, v in d.items() if not k.startswith("_") and k != "schema_version"}
    d["tiles"] = {
        str(k): {kk: vv for kk, vv in dataclasses.asdict(t).items() if not (kk == "ramp_end_elevation_m" and t.floor != "ramp")}
        for k, t in sorted(maze.tiles.items())
    }
    return d


def _same(a: Any, b: Any, path: str = "") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), f"{path}: keys {sorted(set(a) ^ set(b))}"
        for k in a:
            _same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), f"{path}: length"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _same(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert isinstance(b, (int, float)) and math.isclose(a, b, abs_tol=1e-9), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def assert_same_maze(a: MazeData, b: MazeData) -> None:
    _same(_plain(a), _plain(b))


# -- round trips (no engine) -------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", [SAMPLE, PRACTICE])
def test_doc_round_trip_is_lossless(path: str) -> None:
    maze = load_maze(ROOT / path)
    doc = maze_to_doc(maze)
    assert_same_maze(maze, doc_to_maze(doc))
    # through JSON as well (what the REST client sends back)
    assert_same_maze(maze, doc_to_maze(MazeDoc.model_validate_json(doc.model_dump_json())))
    assert {t.level for t in doc.tiles} == {lv.level for lv in doc.levels} | {t.level for t in doc.tiles if t.surface == "ramp"}


def test_load_doc_export_load_identical(tmp_path: Path) -> None:
    # v1.0 sample: exported as (extended) v1.0
    sample = load_maze(ROOT / SAMPLE)
    p = tmp_path / "s.json"
    p.write_text(json.dumps(maze_data_to_v1_dict(doc_to_maze(maze_to_doc(sample)))))
    assert_same_maze(sample, load_maze(p))
    # 2027 practice maze: exported as 2027
    practice = load_maze(ROOT / PRACTICE)
    p2 = tmp_path / "p.rcjmaze.json"
    p2.write_text(json.dumps(maze_data_to_rcjmaze_2027(doc_to_maze(maze_to_doc(practice)))))
    assert_same_maze(practice, load_maze(p2))
    # and the practice maze through v1.0 too (v1.0 carries every MazeData field)
    p3 = tmp_path / "p1.json"
    p3.write_text(json.dumps(maze_data_to_v1_dict(practice)))
    assert_same_maze(practice, load_maze(p3))
    # the v1.0 sample exports to a loadable 2027 file (lossy for v1-only fields, but same grid)
    p4 = tmp_path / "s.rcjmaze.json"
    p4.write_text(json.dumps(maze_data_to_rcjmaze_2027(sample)))
    again = load_maze(p4)
    # victims on walls that do not exist (one in the sample) cannot be written to a wall, so they are dropped
    assert (again.cols, again.rows) == (sample.cols, sample.rows) and len(again.victims) == len(sample.victims) - 1


def test_export_keeps_ceiling_clearance() -> None:
    maze = load_maze(ROOT / PRACTICE)
    maze.settings.ceiling_clearance_mm = 300.0
    assert maze_data_to_rcjmaze_2027(maze)["metadata"]["ceiling_clearance_mm"] == 300
    assert load_maze_dict(maze_data_to_rcjmaze_2027(maze)).settings.ceiling_clearance_mm == 300.0


def load_maze_dict(d: dict) -> MazeData:
    return maze_from_dict(d)


# -- REST with a live engine -------------------------------------------------------------------------------------


@pytest.fixture
def client(engine: Engine, tmp_path: Path):
    engine.input.release_all()
    app = create_app(engine, state_dir=tmp_path / "state")
    with TestClient(app) as c:
        c.engine = engine  # type: ignore[attr-defined]
        c.state_dir = tmp_path / "state"  # type: ignore[attr-defined]
        yield c
        # restore the sample maze for the other tests of this module
        job = c.post("/api/maze/load", json={"path": SAMPLE}).json()
        wait_job(c, job["id"])


def wait_job(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["state"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def load(client: TestClient, path: str) -> dict:
    r = client.post("/api/maze/load", json={"path": path})
    assert r.status_code == 200, r.text
    j = wait_job(client, r.json()["id"])
    assert j["state"] == "succeeded", j
    return client.get(f"/api/maze/jobs/{j['id']}").json()


def test_list_mazes(client: TestClient) -> None:
    (client.state_dir / "mazes").mkdir(parents=True)  # type: ignore[attr-defined]
    (client.state_dir / "mazes" / "mine.json").write_text(json.dumps(maze_data_to_v1_dict(load_maze(ROOT / SAMPLE))))  # type: ignore[attr-defined]
    (client.state_dir / "mazes" / "notes.json").write_text("{}")  # type: ignore[attr-defined]
    r = client.get("/api/mazes").json()
    by_path = {m["path"]: m for m in r["mazes"]}
    assert by_path[SAMPLE]["source"] == "assets" and by_path[SAMPLE]["format"] == "v1"
    assert (by_path[SAMPLE]["cols"], by_path[SAMPLE]["rows"], by_path[SAMPLE]["levels"]) == (6, 6, 2)
    p = by_path[PRACTICE]
    assert p["format"] == "2027" and p["levels"] == 2 and p["victims"] > 0 and p["size_bytes"] > 0
    assert "assets/fisheye_calib.json" not in by_path  # not a maze
    mine = next(m for m in r["mazes"] if m["source"] == "user")
    assert mine["name"] == "RCJ 2027 Sample 6x6 Arena" and not any(m["path"].endswith("notes.json") for m in r["mazes"])
    assert r["current"] == SAMPLE


def test_get_maze_doc(client: TestClient) -> None:
    st = client.get("/api/maze").json()
    doc = MazeDoc.model_validate(st["doc"])
    assert (doc.cols, doc.rows) == (6, 6) and len(doc.victims) == 7 and st["path"] == SAMPLE
    assert {t.surface for t in doc.tiles} >= {"standard", "silver", "ramp"}
    assert client.get("/api/maze").json()["maze_rev"] == st["maze_rev"]  # stable until the maze changes


def test_load_emits_maze_changed_rerenders_and_persists(client: TestClient, engine: Engine) -> None:
    rev0 = client.get("/api/maze").json()["maze_rev"]
    with ws_session(engine) as p:
        p.send(t="sub", topic="events")
        p.send(t="sub", topic="arena.map")
        p.send(t="stream.sub", key="arena.main", w=320, h=200)
        assert p.frame(5.0) is not None
        time.sleep(0.4)
        p.drain(0.4)
        before = engine.arena.render_counts["arena.main"]

        res = load(client, PRACTICE)
        assert res["applied"] and res["maze_rev"] == rev0 + 1 and res["job"]["kind"] == "maze.load"

        assert p.frame(5.0) is not None  # the new maze is rendered without any further request
        assert engine.arena.render_counts["arena.main"] > before
        evt = None
        end = time.time() + 5
        while time.time() < end and evt is None:
            for m in list(p.texts):
                if m.get("t") == "topic" and m.get("name") == "events" and m["data"].get("kind") == "maze.changed":
                    evt = m["data"]
            if evt is None:
                p.next(0.2)
        assert evt is not None and evt["maze_rev"] == rev0 + 1 and evt["path"] == PRACTICE
        assert (evt["cols"], evt["rows"], evt["levels"]) == (8, 4, 2)
        # arena.map is republished for the new maze
        end = time.time() + 5
        got = None
        while time.time() < end and got is None:
            for m in list(p.texts):
                if m.get("name") == "arena.map" and m["data"]["maze_rev"] == rev0 + 1:
                    got = m["data"]
            if got is None:
                p.next(0.2)
        assert got is not None and got["cols"] == 8
    assert client.get("/api/settings").json()["arena"]["last_maze"] == PRACTICE
    assert client.get("/api/mazes").json()["current"] == PRACTICE
    assert engine.call(lambda a: a.maze.name).result(5) == "RoboCupJunior 2027 - Official Practice Maze"
    assert client.get("/api/arena/maze").json()["metadata"]["name"].startswith("RoboCupJunior")


def test_load_errors(client: TestClient, tmp_path: Path) -> None:
    assert client.post("/api/maze/load", json={"path": "/etc/passwd"}).status_code == 403
    assert client.post("/api/maze/load", json={"path": "assets/../README.md"}).status_code == 403
    assert client.post("/api/maze/load", json={"path": "assets/nope.json"}).status_code == 404
    bad = client.state_dir / "mazes" / "bad.json"  # type: ignore[attr-defined]
    bad.parent.mkdir(parents=True)
    bad.write_text("{not json")
    j = wait_job(client, client.post("/api/maze/load", json={"path": str(bad)}).json()["id"])
    assert j["state"] == "failed" and "bad.json" in (j["error"] or "")
    assert client.get("/api/maze").json()["path"] == SAMPLE  # unchanged


def test_upload_blocks_engine_under_30ms(client: TestClient, engine: Engine) -> None:
    load(client, PRACTICE)  # warm: material presets, special floors
    res = load(client, PRACTICE)
    assert res["upload_ms"] is not None and res["upload_ms"] < 30.0, res["upload_ms"]


def test_upload_time_while_streaming_and_no_gl_growth(client: TestClient, engine: Engine) -> None:
    load(client, PRACTICE)
    n0 = engine.call(lambda a: len(a.renderer._textures_to_release)).result(5)
    times = [load(client, p)["upload_ms"] for p in (SAMPLE, PRACTICE, SAMPLE, PRACTICE)]
    assert max(times) < 60.0, times
    n1 = engine.call(lambda a: len(a.renderer._textures_to_release)).result(5)
    assert n1 == n0, (n0, n1)  # victim textures of replaced mazes are released


def test_prepare_scene_touches_no_gl(engine: Engine) -> None:
    """``prepare_scene`` runs on a plain thread: it must not need the GL context."""
    import threading

    maze = load_maze(ROOT / PRACTICE)
    app = engine.call(lambda a: a).result(5)
    out: dict[str, Any] = {}

    def run() -> None:
        try:
            out["prep"] = app.prepare_scene(maze)
        except BaseException as exc:  # noqa: BLE001
            out["err"] = exc

    t = threading.Thread(target=run)
    t.start()
    t.join(60)
    assert "err" not in out, out.get("err")
    prep = out["prep"]
    assert len(prep.victims) == len(maze.victims) and prep.wall_mesh is not None and prep.post_instances is not None


def test_rebuild_scene_still_works_on_engine(engine: Engine) -> None:
    maze = load_maze(ROOT / SAMPLE)
    msg = engine.call(lambda a: a.rebuild_scene(maze, reset_robot=True)).result(30)
    assert msg.startswith("Loaded:")


def test_put_maze_applies_and_returns_issues(client: TestClient, engine: Engine) -> None:
    st = client.get("/api/maze").json()
    doc = st["doc"]
    for t in doc["tiles"]:
        if t["surface"] == "silver":
            t["surface"] = "standard"
    doc["name"] = "Edited"
    r = client.put("/api/maze", json={"doc": doc})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "silver.none" in {i["code"] for i in body["issues"]}
    j = wait_job(client, body["job"]["id"])
    assert j["state"] == "succeeded"
    new = client.get("/api/maze").json()
    assert new["maze_rev"] == st["maze_rev"] + 1 and new["doc"]["name"] == "Edited" and new["path"] is None
    assert not any(t["surface"] == "silver" for t in new["doc"]["tiles"])
    assert engine.call(lambda a: a.maze.name).result(5) == "Edited"

    # rebuild=false only validates
    r2 = client.put("/api/maze", json={"doc": doc, "rebuild": False}).json()
    assert r2["job"] is None and r2["issues"]
    assert client.get("/api/maze").json()["maze_rev"] == new["maze_rev"]
    # malformed documents are rejected by the schema
    assert client.put("/api/maze", json={"doc": {**doc, "cols": 0}}).status_code == 422
    assert client.put("/api/maze", json={"doc": {**doc, "tiles": [{"col": 0, "row": 0, "surface": "lava"}]}}).status_code == 422


def test_validate_endpoint(client: TestClient) -> None:
    doc = client.get("/api/maze").json()["doc"]
    doc["start"] = {"col": 40, "row": 40, "heading_deg": 0}
    r = client.post("/api/maze/validate", json={"doc": doc}).json()
    assert "start.missing" in {i["code"] for i in r["issues"]}
    assert all({"code", "severity", "message", "level", "col", "row"} <= i.keys() for i in r["issues"])


def test_export_formats_and_paths(client: TestClient) -> None:
    state = client.state_dir  # type: ignore[attr-defined]
    r = client.post("/api/maze/export", json={"path": "out27.rcjmaze.json", "format": "2027"})
    assert r.status_code == 200, r.text
    assert (state / "mazes" / "out27.rcjmaze.json").is_file()  # relative paths land in the user maze dir
    assert r.json()["path"].endswith("out27.rcjmaze.json")
    live = load_maze(ROOT / SAMPLE)
    again = load_maze(state / "mazes" / "out27.rcjmaze.json")
    assert (again.cols, again.rows) == (live.cols, live.rows)

    r = client.post("/api/maze/export", json={"path": "out1.json", "format": "v1"})
    assert r.status_code == 200
    assert_same_maze(live, load_maze(state / "mazes" / "out1.json"))

    # export an edited doc (not the live one)
    doc = client.get("/api/maze").json()["doc"]
    doc["name"] = "Doc export"
    client.post("/api/maze/export", json={"path": "doc.json", "format": "v1", "doc": doc})
    assert load_maze(state / "mazes" / "doc.json").name == "Doc export"

    assert client.post("/api/maze/export", json={"path": "/tmp/evil.json"}).status_code == 403
    assert client.post("/api/maze/export", json={"path": "../../evil.json"}).status_code == 403
    assert client.post("/api/maze/export", json={"path": "x.json", "format": "zip"}).status_code == 422
    # exported files show up in the list and load
    mine = [m for m in client.get("/api/mazes").json()["mazes"] if m["source"] == "user"]
    assert {Path(m["path"]).name for m in mine} >= {"out27.rcjmaze.json", "out1.json"}
    assert load(client, str(state / "mazes" / "out1.json"))["applied"]


def test_generate_preview_and_load(client: TestClient, engine: Engine) -> None:
    rev = client.get("/api/maze").json()["maze_rev"]
    r = client.post("/api/maze/generate", json={"config": {"width": 7, "height": 5, "seed": 3}})
    assert r.status_code == 200, r.text
    j = wait_job(client, r.json()["id"])
    assert j["state"] == "succeeded" and j["kind"] == "maze.generate"
    res = client.get(f"/api/maze/jobs/{j['id']}").json()
    doc = MazeDoc.model_validate(res["doc"])
    assert (doc.cols, doc.rows) == (7, 5) and len(doc.victims) > 5 and not res["applied"]
    assert [i for i in res["issues"] if i["severity"] == "error"] == []
    assert client.get("/api/maze").json()["maze_rev"] == rev  # preview does not touch the arena

    # default params -> no rule errors
    d = wait_job(client, client.post("/api/maze/generate", json={"config": {}}).json()["id"])
    assert d["state"] == "succeeded"
    assert [i for i in client.get(f"/api/maze/jobs/{d['id']}").json()["issues"] if i["severity"] == "error"] == []

    # load=true uploads it
    j2 = wait_job(client, client.post("/api/maze/generate", json={"config": {"seed": 9}, "load": True}).json()["id"])
    assert j2["state"] == "succeeded"
    res2 = client.get(f"/api/maze/jobs/{j2['id']}").json()
    assert res2["applied"] and res2["maze_rev"] == rev + 1
    assert engine.call(lambda a: (a.maze.cols, a.maze.rows)).result(5) == (6, 6)
    # the generated doc round-trips through PUT
    assert client.put("/api/maze", json={"doc": res2["doc"], "rebuild": False}).json()["job"] is None


def test_generate_param_ranges(client: TestClient) -> None:
    for bad in ({"width": 2}, {"width": 99}, {"tile_size_mm": 100}, {"loop_ratio": 2.0}, {"smiley_diameter_mm": 10}, {"nope": 1}):
        assert client.post("/api/maze/generate", json={"config": bad}).status_code == 422, bad
    props = client.get("/openapi.json").json()["components"]["schemas"]["GeneratorParams"]["properties"]
    assert (props["width"]["minimum"], props["width"]["maximum"]) == (3, 24)
    assert (props["tile_size_mm"]["minimum"], props["tile_size_mm"]["maximum"]) == (260, 320)
    assert (props["loop_ratio"]["minimum"], props["loop_ratio"]["maximum"]) == (0.0, 0.65)


def test_job_result_unknown(client: TestClient) -> None:
    assert client.get("/api/maze/jobs/nope").status_code == 404
    assert wait_for(lambda: True)
