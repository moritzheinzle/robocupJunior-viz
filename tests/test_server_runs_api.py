"""Runs API (F1): list/page, detail, metadata, delete rules, compare, artifact serving, corrupt runs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.runs import RunStore

from conftest import MAZE


@pytest.fixture()
def client(tmp_path: Path):
    eng = Engine(MAZE)  # never started: no GL needed
    app = create_app(eng, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs")
    with TestClient(app) as c:
        c.store = app.state.runs  # type: ignore[attr-defined]
        c.tmp = tmp_path  # type: ignore[attr-defined]
        yield c


def mk(store: RunStore, kind="train", name="", *, status="succeeded", created=None, **kw):
    h = store.create(kind, name or kind, **kw)
    if created is not None:  # deterministic ordering
        store._index[h.id] = store._index[h.id].model_copy(update={"created": created})
        store._save(store._index[h.id])
    if status != "running":
        h.finish(status)
    return h


# -- list -----------------------------------------------------------------------------------------------------------


def test_page_filters_and_cursor_pagination(client) -> None:
    s = client.store
    hs = [mk(s, "train" if i % 2 else "eval", f"run{i}", created=1000.0 + i, tags=["a"] if i < 6 else [],
             status="failed" if i == 3 else "succeeded") for i in range(10)]
    ids_new_first = [h.id for h in reversed(hs)]
    r = client.get("/api/runs/page", params={"limit": 4}).json()
    assert [i["id"] for i in r["items"]] == ids_new_first[:4] and r["total"] == 10 and r["next_cursor"]
    seen = [i["id"] for i in r["items"]]
    while r["next_cursor"]:
        r = client.get("/api/runs/page", params={"limit": 4, "cursor": r["next_cursor"]}).json()
        seen += [i["id"] for i in r["items"]]
    assert seen == ids_new_first
    assert client.get("/api/runs/page", params={"kind": "eval"}).json()["total"] == 5
    assert client.get("/api/runs/page", params={"tag": "a", "status": "failed"}).json()["total"] == 1
    assert client.get("/api/runs/page", params={"q": "RUN7"}).json()["items"][0]["id"] == hs[7].id
    assert client.get("/api/runs/page", params={"limit": 0}).status_code == 422
    assert client.get("/api/runs/page", params={"cursor": "garbage"}).status_code == 422
    # new run inserted mid-pagination does not shift older pages
    first = client.get("/api/runs/page", params={"limit": 3}).json()
    mk(s, "train", "late", created=5000.0)
    nxt = client.get("/api/runs/page", params={"limit": 3, "cursor": first["next_cursor"]}).json()
    assert [i["id"] for i in nxt["items"]] == ids_new_first[3:6]
    # old list route still returns a plain array and gained status
    assert isinstance(client.get("/api/runs").json(), list)
    assert len(client.get("/api/runs", params={"status": "failed"}).json()) == 1


def test_list_does_not_read_metrics(client, monkeypatch) -> None:
    mk(client.store).metric(epoch=1)

    def boom(*a, **k):
        raise AssertionError("list touched metrics")

    monkeypatch.setattr("rcj_sim.server.runs.read_metrics", boom)
    monkeypatch.setattr("rcj_sim.server.runs_query.iter_metric_rows", boom)
    assert client.get("/api/runs/page").status_code == 200
    assert client.get("/api/runs").status_code == 200


# -- detail ---------------------------------------------------------------------------------------------------------


def test_detail_lineage_artifacts_metrics(client) -> None:
    s = client.store
    ds = mk(s, "dataset", "ds")
    tr = mk(s, "train", "tr", parents=[ds.id, "ghost-run"], config={"lr": 0.1})
    ev = mk(s, "eval", "ev", parents=[tr.id])
    tr.write_json("model/info.json", {"a": 1})
    tr.add_artifact(b"\x00" * 10, "model.onnx")
    tr.metric(event="epoch", epoch=1, loss=0.5)
    tr.metric(event="epoch", epoch=2, loss=0.4)
    tr.metric(event="final", accuracy=0.9)
    d = client.get(f"/api/runs/{tr.id}").json()
    assert d["config"] == {"lr": 0.1} and d["parents"] == [ds.id, "ghost-run"]  # RunRecord fields unchanged
    assert {a["name"]: (a["size"], a["media_type"]) for a in d["artifacts"]} == {
        "model.onnx": (10, "application/octet-stream"), "model/info.json": (d["artifacts"][1]["size"], "application/json")}
    assert [p["id"] for p in d["parent_runs"]] == [ds.id, "ghost-run"] and d["parent_runs"][1]["missing"] is True
    assert [c["id"] for c in d["children"]] == [ev.id]
    assert d["metrics_info"] == {"rows": 3, "keys": ["accuracy", "epoch", "loss"], "events": {"epoch": 2, "final": 1}}
    assert client.get("/api/runs/nope").status_code == 404


# -- metadata -------------------------------------------------------------------------------------------------------


def test_patch_validation(client) -> None:
    h = mk(client.store)
    url = f"/api/runs/{h.id}"
    r = client.patch(url, json={"name": "  nice  ", "tags": ["a", " a ", "b"], "notes": "x"}).json()
    assert r["name"] == "nice" and r["tags"] == ["a", "b"]
    for bad in ({"name": "   "}, {"name": "x" * 201}, {"name": "a\nb"}, {"tags": [""]}, {"tags": ["t" * 41]},
                {"tags": [str(i) for i in range(33)]}, {"notes": "n" * 20001}, {"tags": ["a\x00"]}, {"status": "failed"},
                {"config": {}}):
        assert client.patch(url, json=bad).status_code == 422, bad
    assert client.patch("/api/runs/nope", json={"name": "x"}).status_code == 404
    assert client.get(url).json()["name"] == "nice"


# -- delete ---------------------------------------------------------------------------------------------------------


def test_delete_rules(client) -> None:
    s = client.store
    parent = mk(s, "dataset")
    child = mk(s, "train", parents=[parent.id])
    running = mk(s, "eval", status="running")
    assert client.delete(f"/api/runs/{running.id}").status_code == 409 and running.dir.exists()
    r = client.delete(f"/api/runs/{parent.id}")
    assert r.status_code == 409 and r.json()["detail"]["dependents"] == [child.id] and parent.dir.exists()
    r = client.delete(f"/api/runs/{parent.id}", params={"force": "true"})
    assert r.json() == {"id": parent.id, "deleted": True, "dependents": [child.id]} and not parent.dir.exists()
    assert client.get(f"/api/runs/{child.id}").json()["parent_runs"][0]["missing"] is True
    assert client.delete(f"/api/runs/{child.id}").json()["deleted"] is True
    assert client.delete("/api/runs/nope").status_code == 404
    assert not [p for p in s.root.iterdir() if p.name.startswith(".deleting")]


def test_delete_never_leaves_runs_root(client, tmp_path: Path) -> None:
    s = client.store
    outside = tmp_path / "outside"
    (outside / "artifacts").mkdir(parents=True)
    (outside / "keep.txt").write_text("keep")
    h = mk(s)
    # replace the run dir by a symlink to a directory outside the root
    real = h.dir.with_name("moved")
    h.dir.rename(real)
    os.symlink(outside, h.dir)
    (outside / "run.json").write_text((real / "run.json").read_text())
    s.delete(h.id)
    assert (outside / "keep.txt").read_text() == "keep" and not h.dir.exists() and h.id not in s._index
    # an index key that is a traversal attempt is refused
    s._index["../outside"] = s._index.get(h.id) or mk(s).record.model_copy(update={"id": "../outside"})
    with pytest.raises(RuntimeError):
        s.delete("../outside")
    assert (outside / "keep.txt").exists()


# -- compare --------------------------------------------------------------------------------------------------------


def test_compare_diff_and_alignment(client) -> None:
    s = client.store
    a = mk(s, "train", "a", config={"lr": 0.1, "opt": {"name": "adam", "wd": 0.0}, "same": [1, 2]})
    b = mk(s, "train", "b", config={"lr": 0.2, "opt": {"name": "adam"}, "same": [1, 2], "extra": True})
    c = mk(s, "evolve", "c", config={"lr": 0.1})
    for e in (1, 2, 3):
        a.metric(event="epoch", epoch=e, loss=1 / e)
    for e in (2, 3, 4):
        b.metric(event="epoch", epoch=e, loss=2 / e, acc=0.5)
    c.metric(event="generation", generation=1, best=0.3)
    r = client.post("/api/runs/compare", json={"ids": [a.id, b.id]}).json()
    diff = {d["path"]: d for d in r["config_diff"]}
    assert diff["same"]["equal"] is True and diff["lr"]["equal"] is False
    assert diff["opt.name"]["equal"] is True
    assert diff["opt.wd"]["present"] == {a.id: True, b.id: False} and diff["opt.wd"]["equal"] is False
    assert diff["extra"]["values"] == {a.id: None, b.id: True}
    m = r["metrics"]
    assert m["x_key"] == "epoch" and m["event"] == "epoch" and m["x"] == [1, 2, 3, 4]
    assert m["series"]["loss"][a.id] == [1.0, 0.5, pytest.approx(1 / 3), None]
    assert m["series"]["loss"][b.id] == [None, 1.0, pytest.approx(2 / 3), 0.5]
    assert m["series"]["acc"][a.id] == [None] * 4 and m["downsampled"] is False
    # mixed kinds: pick the requested event/x; run without it yields explicit nulls
    r = client.post("/api/runs/compare", json={"ids": [a.id, c.id], "event": "generation"}).json()
    assert r["metrics"]["x_key"] == "generation" and r["metrics"]["x"] == [1]
    assert r["metrics"]["series"]["best"] == {a.id: [None], c.id: [0.3]}
    assert [x["kind"] for x in r["runs"]] == ["train", "evolve"]
    # index fallback + three runs
    d = mk(s, "eval", "d")
    d.metric(score=1)
    d.metric(score=2)
    r = client.post("/api/runs/compare", json={"ids": [d.id, a.id, b.id], "event": "default"}).json()
    assert r["metrics"]["x_key"] == "index" and r["metrics"]["x"] == [0, 1]
    assert r["metrics"]["series"]["score"][d.id] == [1, 2] and r["metrics"]["series"]["score"][a.id] == [None, None]


def test_compare_downsamples_and_limits(client) -> None:
    s = client.store
    a, b = mk(s), mk(s)
    for i in range(1000):
        a.metric(event="epoch", epoch=i, v=i)
    b.metric(event="epoch", epoch=999, v=7)
    r = client.post("/api/runs/compare", json={"ids": [a.id, b.id], "max_points": 50}).json()["metrics"]
    assert len(r["x"]) <= 50 and r["x"][0] == 0 and r["x"][-1] == 999 and r["total_points"] == 1000 and r["downsampled"]
    assert r["series"]["v"][a.id][-1] == 999 and r["series"]["v"][b.id][-1] == 7
    assert len(r["series"]["v"][a.id]) == len(r["x"])
    ids = [mk(s).id for _ in range(5)]
    assert client.post("/api/runs/compare", json={"ids": ids[:1]}).status_code == 422
    assert client.post("/api/runs/compare", json={"ids": []}).status_code == 422
    assert client.post("/api/runs/compare", json={"ids": ids[:5]}).status_code == 422
    assert client.post("/api/runs/compare", json={"ids": ids[:4]}).status_code == 200
    assert client.post("/api/runs/compare", json={"ids": [ids[0], ids[0]]}).status_code == 422
    assert client.post("/api/runs/compare", json={"ids": [ids[0], "nope"]}).status_code == 404
    assert client.post("/api/runs/compare", json={"ids": ids[:2], "max_points": 1}).status_code == 422


# -- artifacts ------------------------------------------------------------------------------------------------------


def test_artifact_serving_and_containment(client, tmp_path: Path) -> None:
    h = mk(client.store)
    h.add_artifact(b"hello world", "sub/a.txt")
    h.add_artifact(b"0123456789" * 100, "big.bin")
    h.add_artifact(b"<script>alert(1)</script>", "page.html")
    h.add_artifact(b"<svg xmlns='http://www.w3.org/2000/svg'/>", "img.svg")
    h.add_artifact(b"alert(1)", "x.js")
    h.write_json("m.json", {"a": 1})
    h.add_artifact(b"\x89PNG", "p.png")
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET")
    os.symlink(secret, h.artifacts_dir / "link.txt")
    os.symlink(tmp_path, h.artifacts_dir / "linkdir")
    base = f"/api/runs/{h.id}/artifacts"

    r = client.get(f"{base}/sub/a.txt")
    assert r.status_code == 200 and r.content == b"hello world" and r.headers["content-type"].startswith("text/plain")
    assert r.headers["x-content-type-options"] == "nosniff" and "content-disposition" not in r.headers
    assert client.get(f"{base}/m.json").headers["content-type"].startswith("application/json")
    assert client.get(f"{base}/p.png").headers["content-type"] == "image/png"
    for name, ctype in (("page.html", "text/html"), ("img.svg", "image/svg+xml"), ("x.js", "text/javascript")):
        r = client.get(f"{base}/{name}")
        assert r.status_code == 200 and r.headers["content-disposition"].startswith("attachment")
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["content-type"].startswith(ctype.split("/")[0])
    # range
    r = client.get(f"{base}/big.bin", headers={"Range": "bytes=10-19"})
    assert r.status_code == 206 and r.content == b"0123456789" and r.headers["content-range"] == "bytes 10-19/1000"
    r = client.get(f"{base}/big.bin", headers={"Range": "bytes=-5"})
    assert r.status_code == 206 and len(r.content) == 5

    # traversal and escapes
    (h.dir / "run-secret.txt").write_text("nope")
    bad = ["../run.json", "..%2Frun.json", "%2e%2e/run.json", "sub/../../run.json", "..%2F..%2Fsecret.txt",
           "%2Fetc%2Fpasswd", "/etc/passwd", "link.txt", "linkdir/secret.txt", "sub\\..\\a.txt", "sub//a.txt",
           "sub%00/a.txt", "sub", "missing.txt", "%2e%2e%2f%2e%2e%2fsecret.txt"]
    for p in bad:
        r = client.get(f"{base}/{p}")
        assert r.status_code == 404, (p, r.status_code)
        assert b"TOP SECRET" not in r.content and b"nope" not in r.content and b'"kind"' not in r.content, p
    assert client.get(f"/api/runs/..%2Fx/artifacts/a.txt").status_code == 404
    # the listing hides escaping symlinks
    names = [a["name"] for a in client.get(f"/api/runs/{h.id}").json()["artifacts"]]
    assert "link.txt" not in names and not any(n.startswith("linkdir") for n in names) and "sub/a.txt" in names


def test_resolve_artifact_unit(tmp_path: Path) -> None:
    from rcj_sim.server.runs_query import BadArtifactPath, resolve_artifact

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f.txt").write_text("x")
    assert resolve_artifact(tmp_path / "a", "f.txt") is not None
    for bad in ("./f.txt", "../a/f.txt", "/abs", "", "a//b", "x\\y", "f\x00"):
        with pytest.raises(BadArtifactPath):
            resolve_artifact(tmp_path / "a", bad)
    assert resolve_artifact(tmp_path / "a", "nope.txt") is None and resolve_artifact(tmp_path / "nodir", "f.txt") is None


def test_artifact_streams_not_reads_whole_file(client, monkeypatch) -> None:
    h = mk(client.store)
    h.add_artifact(b"x" * 5000, "f.bin")
    monkeypatch.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(AssertionError("read whole file")))
    assert len(client.get(f"/api/runs/{h.id}/artifacts/f.bin").content) == 5000


# -- corrupt runs ---------------------------------------------------------------------------------------------------


def test_corrupt_and_partial_runs_tolerated(client, caplog) -> None:
    s = client.store
    good = mk(s, "train", "good")
    good.metric(event="epoch", epoch=1, loss=1.0)
    with open(good.dir / "metrics.jsonl", "a") as f:
        f.write("{not json}\n")
        f.write("5\n")
        f.write('{"event":"epoch","epoch":2,"loss":0.5}\n')
        f.write('{"event":"epoch","epoch":3,"lo')  # truncated tail
    with open(good.dir / "metrics.jsonl", "ab") as f:
        pass
    root = s.root
    (root / "bad_json").mkdir()
    (root / "bad_json" / "run.json").write_text("{trunc")
    (root / "list_json").mkdir()
    (root / "list_json" / "run.json").write_text("[1]")
    (root / "2026-01-01T00-00-00_eval_abcd").mkdir()
    (root / "2026-01-01T00-00-00_eval_abcd" / "run.json").write_text(
        json.dumps({"name": "partial", "tags": "oops", "config": {"a": 1}, "status": "bogus"}))
    (root / "stray.txt").write_text("x")
    (root / "binmetrics").mkdir()
    (root / "binmetrics" / "run.json").write_text(json.dumps({"id": "binmetrics", "kind": "train", "created": 5}))
    (root / "binmetrics" / "metrics.jsonl").write_bytes(b'\xff\xfe{"epoch":1}\n{"epoch":2,"v":3}\n')
    s.rescan()

    page = client.get("/api/runs/page").json()
    ids = {i["id"] for i in page["items"]}
    assert good.id in ids and "2026-01-01T00-00-00_eval_abcd" in ids and "binmetrics" in ids
    assert "bad_json" not in ids and "list_json" not in ids and "stray.txt" not in ids
    partial = next(i for i in page["items"] if i["id"] == "2026-01-01T00-00-00_eval_abcd")
    assert partial["kind"] == "eval" and partial["name"] == "partial" and partial["tags"] == [] and partial["status"] == "running"
    d = client.get(f"/api/runs/{good.id}").json()
    assert d["metrics_info"]["rows"] == 2 and d["metrics_info"]["events"] == {"epoch": 2}
    m = client.get(f"/api/runs/{good.id}/metrics").json()
    assert [r["epoch"] for r in m["metrics"]] == [1, 2]
    assert client.get("/api/runs/binmetrics").status_code == 200
    assert client.get("/api/runs/binmetrics/metrics").status_code == 200
    r = client.post("/api/runs/compare", json={"ids": [good.id, "binmetrics"]})
    assert r.status_code == 200 and r.json()["metrics"]["x"] == [1, 2]
    assert client.get("/api/runs/2026-01-01T00-00-00_eval_abcd").status_code == 200


def test_run_without_files_in_detail(client) -> None:
    h = mk(client.store)
    (h.dir / "artifacts").rmdir()
    d = client.get(f"/api/runs/{h.id}").json()
    assert d["artifacts"] == [] and d["metrics_info"]["rows"] == 0


# -- review regressions ------------------------------------------------------------------------------------------------


def test_delete_does_not_hold_the_store_lock_while_removing_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil
    import threading

    store = RunStore(tmp_path / "runs")
    h = mk(store)
    real, free = shutil.rmtree, []

    def rmtree(path, **kw):
        def probe() -> None:
            got = store._lock.acquire(blocking=False)
            free.append(got)
            if got:
                store._lock.release()

        t = threading.Thread(target=probe)
        t.start()
        t.join()
        real(path, **kw)

    monkeypatch.setattr("rcj_sim.server.runs.shutil.rmtree", rmtree)
    store.delete(h.id)
    assert free == [True] and not list((tmp_path / "runs").iterdir())


def test_interrupted_delete_is_cleaned_up_on_start(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    (root / ".deleting_x_abc" / "artifacts").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    (root / ".deleting_link").symlink_to(outside)
    RunStore(root)
    assert not (root / ".deleting_x_abc").exists() and (outside / "keep.txt").exists()


def test_metrics_info_is_cached_until_the_file_changes(tmp_path: Path) -> None:
    from rcj_sim.server import runs_query as rq
    from rcj_sim.server.runs import append_metric

    append_metric(tmp_path, event="epoch", epoch=1)
    assert rq.metrics_info(tmp_path)["rows"] == 1
    hits = rq._scan_metrics.cache_info().hits
    rq.metrics_info(tmp_path)["events"]["tampered"] = 1  # callers get their own copy
    assert rq._scan_metrics.cache_info().hits == hits + 1 and "tampered" not in rq.metrics_info(tmp_path)["events"]
    append_metric(tmp_path, event="epoch", epoch=2)
    assert rq.metrics_info(tmp_path)["rows"] == 2
