"""Settings store + runs store tests (P0.4)."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.jobs import JobManager, JobSpec, RunSpec
from rcj_sim.server.jobs_demo import demo_process, demo_thread
from rcj_sim.server.runs import RunStore, append_metric
from rcj_sim.server.settings import SCHEMA_VERSION, AppSettings, SettingsError, SettingsStore, load_settings
from rcj_sim.server.topics import TopicBus

from conftest import MAZE
from test_server_streams import ws_session


class Sink:
    def __init__(self) -> None:
        self.msgs: list[tuple[str, dict]] = []

    def push_topic(self, name, data, coalesce=True) -> None:
        self.msgs.append((name, data))


def wait_for(pred, timeout: float = 5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


# -- settings: loading ------------------------------------------------------------------------


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    s = load_settings(tmp_path / "settings.json")
    assert s == AppSettings()
    assert s.robot.connection.vision_port == 8090 and s.robot.connection.calib_port == 8766
    assert s.robot.connection.host == "" and s.robot.calib_board.cols == 9


def test_corrupt_file_backed_up_with_warning(tmp_path: Path, caplog) -> None:
    p = tmp_path / "settings.json"
    p.write_text("{not json")
    with caplog.at_level(logging.WARNING):
        s = load_settings(p)
    assert s == AppSettings()
    assert (tmp_path / "settings.json.bak").read_text() == "{not json"
    assert not p.exists() and "unusable" in caplog.text


def test_invalid_values_back_up_too(tmp_path: Path, caplog) -> None:
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"schema_version": 1, "arena": {"sim_speed": "fast"}}))
    with caplog.at_level(logging.WARNING):
        assert load_settings(p) == AppSettings()
    assert (tmp_path / "settings.json.bak").exists()


def test_old_version_falls_back_to_defaults(tmp_path: Path, caplog) -> None:
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"schema_version": 0, "arena": {"follow_robot": True}}))
    with caplog.at_level(logging.WARNING):
        s = load_settings(p)
    assert s == AppSettings() and "schema_version" in caplog.text
    assert (tmp_path / "settings.json.bak").exists()


def test_partial_and_unknown_fields(tmp_path: Path) -> None:
    p = tmp_path / "settings.json"
    p.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "arena": {"follow_robot": True, "bogus": 1}, "zzz": {}}))
    s = load_settings(p)
    assert s.arena.follow_robot is True and s.arena.show_3d_map is True and s.robot.connection.host == ""
    assert p.exists()


# -- settings: patch --------------------------------------------------------------------------


def test_merge_patch_semantics(tmp_path: Path) -> None:
    bus = TopicBus()
    sink = Sink()
    bus.subscribe(sink, "events")
    st = SettingsStore(tmp_path / "s.json", bus)
    new = st.apply_patch({"arena": {"follow_robot": True, "sim_speed": 4}, "robot": {"connection": {"host": "pi"}}})
    assert new.arena.follow_robot and new.arena.sim_speed == 4 and new.robot.connection.host == "pi"
    assert new.robot.connection.vision_port == 8090  # untouched siblings survive
    assert sink.msgs[-1][1] == {
        "kind": "settings.changed",
        "paths": ["arena.follow_robot", "arena.sim_speed", "robot.connection.host"],
    }
    # null resets a field (and a whole section) to the default
    new = st.apply_patch({"arena": {"follow_robot": None}, "robot": {"connection": None}})
    assert not new.arena.follow_robot and new.robot.connection.host == "" and new.arena.sim_speed == 4
    n = len(sink.msgs)
    st.apply_patch({"arena": {"sim_speed": 4}})  # no-op: no event
    assert len(sink.msgs) == n
    st.close()


def test_patch_validation_errors(tmp_path: Path) -> None:
    st = SettingsStore(tmp_path / "s.json")
    for bad in (
        {"arena": {"sim_speed": 99}},
        {"arena": {"show_3d_map": "maybe"}},
        {"robot": {"connection": {"vision_port": 0}}},
        {"nope": 1},
        {"arena": {"nope": 1}},
        {"arena": 5},
        [1],
    ):
        with pytest.raises(SettingsError):
            st.apply_patch(bad)  # type: ignore[arg-type]
    assert st.get() == AppSettings()
    st.close()
    assert not (tmp_path / "s.json").exists()  # nothing changed, nothing written


def test_debounced_write_and_flush_on_close(tmp_path: Path) -> None:
    p = tmp_path / "state" / "settings.json"
    st = SettingsStore(p, debounce_s=0.2)
    for i in range(5):
        st.apply_patch({"arena": {"sim_speed": 1 + i}})
    assert not p.exists()  # debounced
    assert wait_for(p.exists, 3.0)
    assert st.writes == 1
    assert json.loads(p.read_text())["arena"]["sim_speed"] == 5
    assert not list(p.parent.glob("*.tmp"))
    st2 = SettingsStore(p, debounce_s=30.0)
    st2.apply_patch({"arena": {"last_maze": "m.json"}})
    st2.close()  # flushes without waiting for the debounce
    assert SettingsStore(p).get().arena.last_maze == "m.json"
    st.close()


def test_concurrent_patches_serialise(tmp_path: Path) -> None:
    st = SettingsStore(tmp_path / "s.json", debounce_s=0.05)
    seen: list[int] = []
    st.add_listener(lambda new, _old, _p: seen.append(new.robot.connection.vision_port))
    barrier = threading.Barrier(8)

    def worker(base: int) -> None:
        barrier.wait()
        for i in range(25):
            st.apply_patch({"robot": {"connection": {"vision_port": base * 100 + i + 1}}})

    ts = [threading.Thread(target=worker, args=(b,)) for b in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    st.close()
    # every listener call saw the value that was just applied, and the file holds the last one applied
    assert len(seen) == 200
    assert json.loads((tmp_path / "s.json").read_text())["robot"]["connection"]["vision_port"] == seen[-1]
    assert st.get().robot.connection.vision_port == seen[-1]


def test_queue_patch_coalesces_latest_wins(tmp_path: Path) -> None:
    bus = TopicBus()
    sink = Sink()
    bus.subscribe(sink, "events")
    st = SettingsStore(tmp_path / "s.json", bus)
    for v in range(1, 11):
        st.queue_patch("arena.sim_speed", v)
    with pytest.raises(SettingsError):
        st.queue_patch("arena.sim_speed", 1000)
    assert wait_for(lambda: st.get().arena.sim_speed == 10)
    assert len(sink.msgs) < 10
    st.close()


# -- runs -------------------------------------------------------------------------------------


def test_run_create_metric_reload_lineage(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    store = RunStore(root)
    ds = store.create("dataset", "ds1", config={"n": 10})
    ds.finish("succeeded", {"n": 10})
    tr = store.create("train", "t1", parents=[ds.id], tags=["a"], inputs={"dataset": "datasets/x"})
    tr.metric(epoch=1, loss=0.5)
    tr.metric(epoch=2, loss=0.25)
    tr.log("hello")
    p = tr.add_artifact(b"x", "model.onnx")
    tr.write_json("labels.json", ["a", "b"])
    tr.finish("succeeded", {"acc": 0.9})
    assert tr.id.count("_") == 2 and tr.id.split("_")[1] == "train" and len(tr.id.split("_")[2]) == 4
    assert p.read_bytes() == b"x" and (tr.dir / "events.log").read_text().strip().endswith("info hello")
    with pytest.raises(ValueError):
        tr.add_artifact(b"x", "../evil")

    other = RunStore(root)  # fresh index from disk
    rec = other.get(tr.id)
    assert rec.status == "succeeded" and rec.summary == {"acc": 0.9} and rec.ended and rec.git.sha
    assert [r.id for r in other.children_of(ds.id)] == [tr.id]
    assert [r.id for r in other.parents_of(tr.id)] == [ds.id]
    assert other.latest("train", parent=ds.id).id == tr.id
    assert other.latest("train", parent="nope") is None and other.latest("eval") is None
    assert other.latest("train", status="failed") is None
    rows, nxt = other.metrics(tr.id)
    assert [r["loss"] for r in rows] == [0.5, 0.25] and nxt == 2
    assert other.metrics(tr.id, since=1)[0][0]["epoch"] == 2
    assert [r.id for r in other.list(kind="train")] == [tr.id]
    assert [r.id for r in other.list(tag="a")] == [tr.id] and [r.id for r in other.list(q="DS1")] == [ds.id]


def test_stale_running_runs_marked_interrupted_and_corrupt_skipped(tmp_path: Path, caplog) -> None:
    store = RunStore(tmp_path)
    h = store.create("eval")
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "run.json").write_text("{")
    with caplog.at_level(logging.WARNING):
        again = RunStore(tmp_path)
    assert [r.id for r in again.list()] == [h.id] and "junk" in caplog.text
    assert again.mark_interrupted() == [h.id]
    assert again.get(h.id).status == "failed"


def test_append_metric_from_bare_dir(tmp_path: Path) -> None:
    append_metric(tmp_path, step=1)
    append_metric(tmp_path, step=2)
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(x)["step"] for x in lines] == [1, 2]


# -- job manager wiring -----------------------------------------------------------------------


@pytest.fixture()
def mgr_store(tmp_path: Path):
    bus = TopicBus()
    store = RunStore(tmp_path / "runs", bus)
    m = JobManager(bus)
    m.run_factory = lambda spec, info: store.create(spec.run.kind, spec.run.name or spec.title, config=spec.run.config)
    yield m, store
    m.shutdown(2.0)


def test_process_job_with_run_writes_metrics(mgr_store) -> None:
    m, store = mgr_store
    spec = JobSpec(
        kind="demo.process",
        title="p",
        params={"steps": 12, "step_ms": 1},
        executor="process",
        run=RunSpec(kind="train", name="proc", config={"steps": 12}),
    )
    info = m.submit(spec, demo_process)
    done = m.wait(info.id, 30)
    assert done.state == "succeeded" and done.run_id
    rec = store.get(done.run_id)
    assert rec.status == "succeeded" and rec.ended and rec.summary == {"steps": 12} and rec.config == {"steps": 12}
    rows, _ = store.metrics(done.run_id)
    assert [r["step"] for r in rows] == [0, 10]
    assert "process step 0" in (store.run_dir(done.run_id) / "events.log").read_text()


def test_thread_job_failure_finishes_run_and_no_run_without_spec(mgr_store) -> None:
    m, store = mgr_store

    def boom(ctx):
        ctx.metric(x=1)
        raise RuntimeError("kaput")

    info = m.submit(JobSpec(kind="k", title="t", run=RunSpec(kind="eval")), boom)
    done = m.wait(info.id, 5)
    rec = store.get(done.run_id)
    assert done.state == "failed" and rec.status == "failed" and "kaput" in rec.summary["error"]
    assert store.metrics(rec.id)[0][0]["x"] == 1
    plain = m.wait(m.submit(JobSpec(kind="demo.thread", title="t", params={"steps": 1, "step_ms": 1}), demo_thread).id, 5)
    assert plain.run_id is None and len(store.list()) == 1


# -- REST + WS --------------------------------------------------------------------------------


@pytest.fixture()
def client(tmp_path: Path):
    eng = Engine(MAZE)  # never started: no GL needed for these endpoints
    app = create_app(eng, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs")
    with TestClient(app) as c:
        c.app_ = app  # type: ignore[attr-defined]
        yield c


def test_settings_rest(client: TestClient, tmp_path: Path) -> None:
    r = client.get("/api/settings")
    assert r.status_code == 200 and r.json()["robot"]["connection"]["vision_port"] == 8090
    r = client.patch("/api/settings", json={"arena": {"show_debug_rays": False}})
    assert r.status_code == 200 and r.json()["arena"]["show_debug_rays"] is False
    assert client.get("/api/settings").json()["arena"]["show_debug_rays"] is False
    assert client.patch("/api/settings", json={"arena": {"sim_speed": 500}}).status_code == 422
    assert client.patch("/api/settings", json={"bogus": 1}).status_code == 422
    client.app_.state.settings.flush()  # type: ignore[attr-defined]
    saved = json.loads((tmp_path / "state" / "settings.json").read_text())
    assert saved["arena"]["show_debug_rays"] is False and saved["schema_version"] == SCHEMA_VERSION


def test_runs_rest(client: TestClient) -> None:
    store: RunStore = client.app_.state.runs  # type: ignore[attr-defined]
    h = store.create("train", "first", tags=["x"])
    h.metric(epoch=1)
    h.metric(epoch=2)
    assert [r["id"] for r in client.get("/api/runs").json()] == [h.id]
    assert client.get("/api/runs", params={"kind": "eval"}).json() == []
    assert len(client.get("/api/runs", params={"tag": "x", "q": "FIRST"}).json()) == 1
    assert client.get(f"/api/runs/{h.id}").json()["name"] == "first"
    assert client.get("/api/runs/nope").status_code == 404
    m = client.get(f"/api/runs/{h.id}/metrics").json()
    assert [x["epoch"] for x in m["metrics"]] == [1, 2] and m["next"] == 2
    assert client.get(f"/api/runs/{h.id}/metrics", params={"since": 2}).json()["metrics"] == []
    r = client.patch(f"/api/runs/{h.id}", json={"name": "renamed", "tags": ["y"], "notes": "n"})
    assert r.json()["name"] == "renamed" and r.json()["tags"] == ["y"] and r.json()["notes"] == "n"
    assert client.patch(f"/api/runs/{h.id}", json={"status": "failed"}).status_code == 422
    assert client.delete(f"/api/runs/{h.id}").status_code == 409  # still running
    h.finish("succeeded")
    assert client.delete(f"/api/runs/{h.id}").json()["deleted"] is True
    assert client.get(f"/api/runs/{h.id}").status_code == 404 and not h.dir.exists()


def test_events_topic_and_ws_patch(engine: Engine, tmp_path: Path) -> None:
    app = create_app(engine, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs")
    with TestClient(app) as c, c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"t": "sub", "topic": "events"}))
        ws.send_text(json.dumps({"t": "patch", "path": "arena.show_3d_map", "value": False}))
        ws.send_text(json.dumps({"t": "patch", "path": "arena.sim_speed", "value": "bad"}))
        got_err = got_evt = False
        end = time.time() + 5
        while time.time() < end and not (got_err and got_evt):
            msg = json.loads(ws.receive_text())
            got_err |= msg.get("t") == "error"
            got_evt |= msg.get("t") == "topic" and msg.get("data", {}).get("kind") == "settings.changed"
        assert got_err and got_evt
        h = app.state.runs.create("eval", "e")
        assert wait_for(lambda: engine.arena.view.show_3d_map is False)  # applied on the engine thread
        h.finish("succeeded")
        c.patch("/api/settings", json={"arena": {"show_3d_map": True, "sim_speed": 1}})
        assert wait_for(lambda: engine.arena.view.show_3d_map is True)


def test_run_git_sha_independent_of_runs_dir(tmp_path):
    from rcj_sim.server.app import git_sha

    store = RunStore(tmp_path / "outside_repo" / "runs")  # runs dir not inside any git checkout
    h = store.create("eval", "g")
    h.finish("succeeded", {})
    sha = git_sha()
    assert sha != "unknown"
    assert store.get(h.id).git.sha == sha
