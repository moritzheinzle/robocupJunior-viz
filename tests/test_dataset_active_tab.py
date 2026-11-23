"""#98: dataset capture follows the active Vision tab (snapshot at submit, recorded in the run)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rcj_sim.dataset import exporter_3d
from rcj_sim.server.eval_job import graph_hash
from rcj_sim.vision.graph import VisionGraph
from test_dataset_jobs_explorer import PBR, client, root_of, run_job, wait_for  # noqa: F401

BODY = {**PBR, "roi_mode": "vision", "roi_script": "active", "samples": 3, "out_dir": "datasets/act"}
PRESET = "preset:Smiley Adaptive + Ellipse"


def tab_graph(thresh: int) -> dict[str, Any]:
    g = VisionGraph()
    src = g.add_node("source", (0, 0))
    gray = g.add_node("grayscale", (200, 0))
    th = g.add_node("threshold", (400, 0))
    th.params.update({"mode": 0, "thresh": thresh})
    out = g.add_node("output", (600, 0))
    g.add_link(src.outputs[0].id, gray.inputs[0].id)
    g.add_link(gray.outputs[0].id, th.inputs[0].id)
    g.add_link(th.outputs[0].id, out.inputs[0].id)
    return g.to_dict()


def new_tab(client: TestClient, graph: dict[str, Any], name: str = "Mine") -> dict[str, Any]:
    r = client.post("/api/vision/tabs", json={"name": name, "graph": graph})
    assert r.status_code == 200, r.text
    return r.json()  # a new tab becomes the active one


def images(client: TestClient, name: str) -> np.ndarray:
    with np.load(root_of(client) / "datasets" / name / "dataset.npz") as z:
        return z["images"].copy()


def test_active_tab_drives_samples_and_run_records_source(client: TestClient) -> None:
    tab = new_tab(client, tab_graph(10))
    want = graph_hash(VisionGraph.from_dict(tab["graph"]))
    job = run_job(client, BODY, timeout=180)
    assert job["state"] == "succeeded", job
    run = client.get(f"/api/runs/{job['run_id']}").json()
    src = run["config"]["roi_source"]
    assert src == {"kind": "tab", "tab": tab["id"], "name": "Mine", "graph_hash": want}
    assert run["inputs"]["roi_source"] == src and run["summary"]["roi_source"] == src
    log = str(client.get(f"/api/jobs/{job['id']}/log").json())
    assert want in log and "has no web tab" not in log
    act = images(client, "act")
    # same seed, built-in preset: a different pipeline gives different pixels
    assert PRESET in {s["id"] for s in client.get("/api/data/roi-scripts").json()["scripts"]}
    pre_job = run_job(client, {**BODY, "roi_script": PRESET, "out_dir": "datasets/pre"}, timeout=180)
    assert pre_job["state"] == "succeeded", pre_job
    pre = images(client, "pre")
    assert act.shape[1:] == pre.shape[1:] and not (act.shape == pre.shape and np.array_equal(act, pre))
    assert float(act.mean()) > float(pre.mean())  # threshold 10 turns nearly everything white
    pre_src = client.get(f"/api/runs/{pre_job['run_id']}").json()["config"]["roi_source"]
    assert pre_src == {"kind": "preset", "ref": "Smiley Adaptive + Ellipse"}


def test_roi_scripts_reports_active_tab(client: TestClient) -> None:
    tab = new_tab(client, tab_graph(10), name="Shown")
    d = client.get("/api/data/roi-scripts").json()
    assert d["active_tab"] == tab["id"] and d["active_tab_name"] == "Shown"


def test_snapshot_is_isolated_from_later_edits(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    tab = new_tab(client, tab_graph(10))
    original = graph_hash(VisionGraph.from_dict(tab["graph"]))
    seen: list[str] = []
    orig = exporter_3d.iter_export_32x32_dataset

    def spy(*a: Any, **k: Any):
        seen.append(graph_hash(k["graph"]))
        yield from orig(*a, **k)

    monkeypatch.setattr(exporter_3d, "iter_export_32x32_dataset", spy)
    r = client.post("/api/data/generate", json={**BODY, "samples": 400})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    # edit the tab right after submit, while the job is queued or running
    r2 = client.put(f"/api/vision/tabs/{tab['id']}/graph", json={"graph": tab_graph(240)})
    assert r2.status_code == 200, r2.text
    assert graph_hash(VisionGraph.from_dict(client.get(f"/api/vision/tabs/{tab['id']}").json()["graph"])) != original
    assert wait_for(lambda: (client.get(f"/api/jobs/{jid}").json()["progress"] or 0) > 0, 120)
    client.post(f"/api/jobs/{jid}/cancel")
    assert wait_for(lambda: client.get(f"/api/jobs/{jid}").json()["state"] == "cancelled", 60)
    assert seen == [original]
    run = client.get(f"/api/runs/{client.get(f'/api/jobs/{jid}').json()['run_id']}").json()
    assert run["config"]["roi_source"]["graph_hash"] == original


def test_no_usable_active_graph_is_422_at_submit(client: TestClient) -> None:
    new_tab(client, {"nodes": [], "links": []}, name="Empty")
    r = client.post("/api/data/generate", json=BODY)
    assert r.status_code == 422 and "empty graph" in r.json()["detail"]
    g = VisionGraph()
    g.add_node("source", (0, 0))
    new_tab(client, g.to_dict(), name="NoOut")
    r = client.post("/api/data/generate", json=BODY)
    assert r.status_code == 422 and "Output" in r.json()["detail"]
    assert not (root_of(client) / "datasets/act").exists()


def test_fast2d_has_no_roi_pipeline(client: TestClient) -> None:
    new_tab(client, {"nodes": [], "links": []}, name="Empty")
    job = run_job(client, {"mode": "fast2d", "out_dir": "datasets/f", "samples": 5, "size": 32, "roi_script": "active"})
    assert job["state"] == "succeeded", job  # Fast 2D never evaluates a graph, so a bad tab cannot fail it
    assert client.get(f"/api/runs/{job['run_id']}").json()["config"]["roi_source"] == {"kind": "none"}
