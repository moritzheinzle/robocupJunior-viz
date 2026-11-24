"""Vision API (chunk E1): catalog, tabs + autosave, graph PUT validation, param patch (REST and WS), sources,
streams with meta, presets and C++ export."""

from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.topics import TopicBus
from rcj_sim.server.vision_tabs import VisionTabs
from rcj_sim.vision.cpp_export import export_graph_to_cpp
from rcj_sim.vision.graph import VisionGraph
from rcj_sim.vision.nodes import NODE_REGISTRY
from rcj_sim.vision.presets import VISION_PRESETS, build_default_smiley_graph, build_preset_graph
from test_server_streams import WsProbe, decode  # noqa: F401
from test_server_train_tester import make_dataset

REPO = Path(__file__).resolve().parents[1]
COG = VISION_PRESETS.index("Gray+HSV-Sat ROI -> CNN -> Cognitive")


@pytest.fixture
def client(engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # pipelines/datasets go to a throwaway root, never into the repo's assets/
    monkeypatch.setattr(engine, "root_dir", tmp_path)
    make_dataset(tmp_path, "tiny", 32, 2)
    with TestClient(create_app(engine, state_dir=tmp_path / "state")) as c:
        c.root = tmp_path  # type: ignore[attr-defined]
        yield c


def first_tab(c: TestClient) -> dict:
    tid = c.get("/api/vision/tabs").json()["active"]
    return c.get(f"/api/vision/tabs/{tid}").json()


def node_of(tab: dict, op: str) -> dict:
    return next(n for n in tab["graph"]["nodes"] if n["op"] == op)


def sub_out(c: TestClient, tab: dict, key: str = "stream_out"):
    ws = c.websocket_connect("/ws")
    p = WsProbe(ws.__enter__())
    p.send(t="stream.sub", key=tab[key], w=640, h=480)
    return p, ws


def frame_meta(p: WsProbe, timeout: float = 15.0, pred=lambda m: True):
    end = time.time() + timeout
    while time.time() < end:
        fr = p.frame(end - time.time())
        if fr is None:
            break
        hdr, meta, payload = fr
        m = json.loads(meta)
        if pred(m):
            return hdr, m, payload
    raise AssertionError("no matching vision frame")


# -- catalog / sources ----------------------------------------------------------------------------------------------


def test_catalog_has_param_specs(client: TestClient) -> None:
    cat = client.get("/api/vision/nodes").json()["nodes"]
    assert {n["op"] for n in cat} == set(NODE_REGISTRY)
    ell = next(n for n in cat if n["op"] == "ellipse_filter")
    assert ell["params_spec"]["min_circularity"] == {
        "type": "float", "min": 0.05, "max": 1.0, "step": 0.01, "odd": False, "label": None, "options": [], "visible_if": None,
    }
    assert "min_circ" not in ell["params_spec"] and ell["default_params"]["min_circularity"] == 0.45
    assert ell["inputs"][0] == {"name": "Contours", "pin_type": "contours"}
    src = next(n for n in cat if n["op"] == "source")
    assert src["params_spec"]["source_mode"]["options"][0]["label"].startswith("Victim View")


def test_sources_report_unavailable_cm5(client: TestClient) -> None:
    by = {s["key"]: s for s in client.get("/api/vision/sources").json()["sources"]}
    assert {"sim.left", "sim.right", "studio", "dataset", "cm5"} <= set(by)
    assert by["sim.left"]["available"] and by["dataset"]["available"]
    assert not by["cm5"]["available"] and by["cm5"]["state"] == "unavailable" and by["cm5"]["reason"]
    tab = first_tab(client)
    r = client.patch(f"/api/vision/tabs/{tab['id']}", json={"source": {"kind": "cm5"}})
    assert r.status_code == 200 and r.json()["source_status"]
    assert client.patch(f"/api/vision/tabs/{tab['id']}", json={"source": {"kind": "nope"}}).status_code == 422


# -- tabs ---------------------------------------------------------------------------------------------------------------


def test_tab_crud(client: TestClient) -> None:
    t1 = first_tab(client)
    assert t1["stream_out"] == f"vision.out:{t1['id']}" and t1["source"]["kind"] == "sim.left"
    t2 = client.post("/api/vision/tabs", json={"clone_from": t1["id"], "name": "copy"}).json()
    assert t2["id"] != t1["id"] and t2["name"] == "copy" and t2["graph"] == t1["graph"]
    t3 = client.post("/api/vision/tabs", json={"builtin_preset": COG}).json()
    assert node_of(t3, "ellipse_filter")["params"]["min_circularity"] == 0.42
    lst = client.get("/api/vision/tabs").json()
    assert lst["active"] == t3["id"] and [t["id"] for t in lst["tabs"]] == [t1["id"], t2["id"], t3["id"]]
    assert client.post("/api/vision/tabs", json={"clone_from": t1["id"], "builtin_preset": 0}).status_code == 422
    assert client.delete(f"/api/vision/tabs/{t3['id']}").status_code == 200
    assert client.get("/api/vision/tabs").json()["active"] != t3["id"]
    assert client.get(f"/api/vision/tabs/{t3['id']}").status_code == 404
    client.delete(f"/api/vision/tabs/{t2['id']}")
    assert client.delete(f"/api/vision/tabs/{t1['id']}").status_code == 409  # the last tab stays
    r = client.patch(f"/api/vision/tabs/{t1['id']}", json={"name": "renamed", "inspect_node": node_of(t1, "blur")["id"]})
    assert r.json()["name"] == "renamed" and r.json()["inspect_node"] == node_of(t1, "blur")["id"]
    assert client.patch(f"/api/vision/tabs/{t1['id']}", json={"inspect_node": 99999}).status_code == 422


def test_put_graph_cycle_is_422_and_leaves_tab_untouched(client: TestClient) -> None:
    tab = first_tab(client)
    g = copy.deepcopy(tab["graph"])
    clahe, ath = node_of(tab, "clahe"), node_of(tab, "adaptive_thresh")
    g["links"] = [lk for lk in g["links"] if lk["dst_pin"] != clahe["inputs"][0]["id"]]
    g["links"].append({"id": 77777, "src_node": ath["id"], "src_pin": ath["outputs"][0]["id"],
                       "dst_node": clahe["id"], "dst_pin": clahe["inputs"][0]["id"]})
    r = client.put(f"/api/vision/tabs/{tab['id']}/graph", json={"graph": g})
    assert r.status_code == 422 and any("cycle" in e for e in r.json()["detail"])
    after = client.get(f"/api/vision/tabs/{tab['id']}").json()
    assert after["graph"] == tab["graph"] and after["rev"] == tab["rev"]


def test_put_graph_roundtrip_validation_and_rev(client: TestClient) -> None:
    tab = first_tab(client)
    url = f"/api/vision/tabs/{tab['id']}/graph"
    r = client.put(url, json={"graph": tab["graph"]})
    assert r.status_code == 200 and r.json()["graph"] == tab["graph"] and r.json()["rev"] == tab["rev"] + 1
    bad = copy.deepcopy(tab["graph"])
    node_of({"graph": bad}, "clahe")["params"]["clip_limit"] = 9999
    assert client.put(url, json={"graph": bad}).status_code == 422
    unknown = copy.deepcopy(tab["graph"])
    unknown["nodes"][0]["op"] = "no_such_op"
    assert client.put(url, json={"graph": unknown}).status_code == 422
    stale = client.put(url, json={"graph": tab["graph"], "base_rev": 1})
    assert stale.status_code == 409
    ok = copy.deepcopy(tab["graph"])
    node_of({"graph": ok}, "clahe")["params"]["clip_limit"] = 3.0
    r = client.put(url, json={"graph": ok, "base_rev": r.json()["rev"]})
    assert r.status_code == 200 and node_of(r.json(), "clahe")["params"]["clip_limit"] == 3.0


def test_legacy_unspecced_params_roundtrip_through_api(client: TestClient) -> None:
    tab = client.post("/api/vision/tabs", json={"builtin_preset": COG}).json()
    ell = node_of(tab, "ellipse_filter")
    assert ell["params"]["min_circularity"] == 0.42 and ell["params"]["min_inner_contrast"] == 0.0
    assert tab["effective_params"] == {}
    r = client.put(f"/api/vision/tabs/{tab['id']}/graph", json={"graph": tab["graph"]})
    assert r.status_code == 200 and r.json()["graph"] == tab["graph"]
    cpp = client.post(f"/api/vision/tabs/{tab['id']}/cpp").text
    assert cpp == export_graph_to_cpp(build_preset_graph(COG))  # identical to the untouched preset


def test_param_patch_min_circularity_overrides_legacy_min_circ(client: TestClient) -> None:
    tab = client.post("/api/vision/tabs", json={"builtin_preset": COG}).json()
    g = copy.deepcopy(tab["graph"])
    ell = node_of({"graph": g}, "ellipse_filter")
    ell["params"].pop("min_circularity", None)
    ell["params"]["min_circ"] = 0.42
    tab = client.put(f"/api/vision/tabs/{tab['id']}/graph", json={"graph": g}).json()
    assert tab["effective_params"] == {str(ell["id"]): {"min_circularity": 0.42}}
    url = f"/api/vision/tabs/{tab['id']}/nodes/{ell['id']}/params"
    assert "circ < 0.420" in client.post(f"/api/vision/tabs/{tab['id']}/cpp").text
    r = client.patch(url, json={"key": "min_circularity", "value": 0.7})
    assert r.status_code == 200, r.text
    assert r.json()["dropped"] == ["min_circ"] and r.json()["effective_params"] == {} and r.json()["rev"] == tab["rev"] + 1
    now = client.get(f"/api/vision/tabs/{tab['id']}").json()
    p = node_of(now, "ellipse_filter")["params"]
    assert p["min_circularity"] == 0.7 and "min_circ" not in p and p["min_inner_contrast"] == 0.0
    assert now["effective_params"] == {}
    assert "circ < 0.700" in client.post(f"/api/vision/tabs/{tab['id']}/cpp").text  # the control is honoured in C++
    # bad edits
    for body in ({"key": "min_circularity", "value": 5}, {"key": "min_circularity", "value": "x"},
                 {"key": "min_circ", "value": 0.5}, {"key": "nope", "value": 1}):
        assert client.patch(url, json=body).status_code == 422, body
    assert client.patch(f"/api/vision/tabs/{tab['id']}/nodes/9999/params", json={"key": "a", "value": 1}).status_code == 422
    assert client.patch(f"/api/vision/tabs/nope/nodes/1/params", json={"key": "a", "value": 1}).status_code == 404


def test_odd_and_enum_validation(client: TestClient) -> None:
    tab = first_tab(client)
    ath = node_of(tab, "adaptive_thresh")
    url = f"/api/vision/tabs/{tab['id']}/nodes/{ath['id']}/params"
    assert client.patch(url, json={"key": "block_size", "value": 8}).status_code == 422
    assert client.patch(url, json={"key": "block_size", "value": 9}).status_code == 200
    assert client.patch(url, json={"key": "method", "value": 42}).status_code == 422


# -- C++ export ---------------------------------------------------------------------------------------------------------


def test_cpp_export_equals_export_graph_to_cpp(client: TestClient) -> None:
    tab = first_tab(client)
    r = client.post(f"/api/vision/tabs/{tab['id']}/cpp")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"] and ".cpp" in r.headers["content-disposition"]
    assert r.text == export_graph_to_cpp(VisionGraph.from_dict(copy.deepcopy(tab["graph"])))
    # and after an edit it follows the edit
    blur = node_of(tab, "blur")
    key = next(k for k, s in NODE_REGISTRY["blur"].params_spec.items() if s["type"] in ("int", "float"))
    sp = NODE_REGISTRY["blur"].params_spec[key]
    new = sp["max"] if blur["params"][key] != sp["max"] else sp["min"]
    new = int(new) if sp["type"] == "int" else float(new)
    if sp.get("odd") and new % 2 == 0:
        new -= 1
    client.patch(f"/api/vision/tabs/{tab['id']}/nodes/{blur['id']}/params", json={"key": key, "value": new})
    g2 = client.get(f"/api/vision/tabs/{tab['id']}").json()["graph"]
    assert client.post(f"/api/vision/tabs/{tab['id']}/cpp").text == export_graph_to_cpp(VisionGraph.from_dict(g2))


# -- presets ------------------------------------------------------------------------------------------------------------


def test_presets_list_load_save_stay_inside_tmp_root(client: TestClient) -> None:
    pdir = client.root / "assets" / "vision_pipelines"  # type: ignore[attr-defined]
    pdir.mkdir(parents=True)
    shutil.copy(REPO / "assets" / "vision_pipelines" / "smiley_cognitive_full.json", pdir / "smiley_cognitive_full.json")
    pre = client.get("/api/vision/presets").json()["presets"]
    assert [p["name"] for p in pre if p["kind"] == "builtin"] == VISION_PRESETS
    assert {"kind": "file", "name": "smiley_cognitive_full", "index": None} in pre
    tab = first_tab(client)
    url = f"/api/vision/tabs/{tab['id']}/preset"
    r = client.post(f"{url}/load", json={"builtin": 1})
    expect = build_preset_graph(1)
    expect.set_source_mode(2)  # a built-in preset takes the tab's source (sim.left)
    assert r.status_code == 200 and r.json()["graph"] == expect.to_dict() and r.json()["source"]["kind"] == "sim.left"
    r = client.post(f"{url}/load", json={"file": "smiley_cognitive_full"})
    assert r.status_code == 200
    assert r.json()["source"]["kind"] == {0: "studio", 2: "sim.left", 3: "sim.right"}[
        node_of(r.json(), "source")["params"]["source_mode"]
    ]
    saved = json.loads((pdir / "smiley_cognitive_full.json").read_text())
    assert r.json()["graph"] == VisionGraph.from_dict(saved).to_dict()  # legacy file loads as-is
    assert client.post(f"{url}/load", json={"file": "missing"}).status_code == 404
    assert client.post(f"{url}/load", json={"builtin": 999}).status_code == 422
    assert client.post(f"{url}/load", json={}).status_code == 422
    r = client.post(f"{url}/save", json={"name": "mine"})
    assert r.status_code == 200 and r.json()["path"] == "assets/vision_pipelines/mine.json"
    assert json.loads((pdir / "mine.json").read_text()) == client.get(f"/api/vision/tabs/{tab['id']}").json()["graph"]
    r = client.post(f"{url}/save", json={"name": "../../evil"})
    assert r.status_code == 200 and not (client.root / "evil.json").exists()  # type: ignore[attr-defined]
    assert (pdir / ".._.._evil.json").exists() is False and r.json()["path"].startswith("assets/vision_pipelines/")
    assert client.post(f"{url}/save", json={"name": "  .. "}).status_code == 422


# -- autosave ---------------------------------------------------------------------------------------------------------


def test_autosave_and_reload(tmp_path: Path) -> None:
    path = tmp_path / "vision_tabs.json"
    tabs = VisionTabs(path, TopicBus(), debounce_s=0.05)
    t = tabs.add("second", graph=build_preset_graph(COG))
    ell = next(n for n in t.graph.nodes.values() if n.op == "ellipse_filter")
    tabs.patch_param(t.id, ell.id, "min_circularity", 0.6)
    deadline = time.time() + 5
    while tabs.writes == 0 and time.time() < deadline:
        time.sleep(0.02)
    assert path.is_file() and not path.with_name(path.name + ".tmp").exists()
    expect = tabs.detail(t.id)
    tabs.close()
    again = VisionTabs(path, TopicBus())
    assert again.active == t.id and again.ids() == ["t1", "t2"]
    got = again.detail(t.id)
    assert got.graph == expect.graph and got.rev == expect.rev and got.name == "second"
    assert again.add("third").id == "t3"  # ids never repeat
    again.close()


def test_autosave_keeps_legacy_values_and_corrupt_file_falls_back(tmp_path: Path) -> None:
    path = tmp_path / "vision_tabs.json"
    tabs = VisionTabs(path, debounce_s=0.01)
    t = tabs.get("t1")
    blur = next(n for n in t.graph.nodes.values() if n.op == "blur")
    blur.params["legacy_extra"] = 123  # a key without spec, plus an out-of-range spec'd value
    key = next(k for k, s in NODE_REGISTRY["blur"].params_spec.items() if s["type"] == "int")
    blur.params[key] = 10**6
    tabs._touch(t)
    tabs.close()
    again = VisionTabs(path)  # loading never rejects
    b2 = next(n for n in again.get("t1").graph.nodes.values() if n.op == "blur")
    assert b2.params["legacy_extra"] == 123 and b2.params[key] == 10**6
    again.close()
    path.write_text("{ not json", encoding="utf-8")
    fresh = VisionTabs(path)
    assert fresh.ids() == ["t1"]
    fresh.close()


# -- streams / WS ------------------------------------------------------------------------------------------------------


def test_stream_frame_with_roi_meta_and_ws_param_patch_gives_new_frame(client: TestClient, engine: Engine) -> None:
    tab = first_tab(client)
    p, ws = sub_out(client, tab)
    try:
        p.send(t="stream.sub", key=tab["stream_src"], w=640, h=480)
        hdr, m, payload = frame_meta(p, pred=lambda m: m["role"] == "out")
        assert hdr.flags & 0b100 and m["kind"] == "vision" and m["tab"] == tab["id"] and m["source"] == "sim.left"
        assert m["src_w"] == 640 and m["src_h"] == 480 and isinstance(m["boxes"], list) and m["total_ms"] >= 0
        assert {n["id"] for n in m["nodes"]} == {n["id"] for n in tab["graph"]["nodes"]}
        assert decode(payload).ndim == 3
        rev0, seq0 = m["rev"], m["seq"]
        # a src frame arrives too
        _h, ms, _p = frame_meta(p, pred=lambda m: m["role"] == "src")
        assert ms["boxes"] == [] and ms["w"] == 640
        p.drain(0.5)
        # WS patch: validated, applied on the worker, new frame carries the new revision
        ath = node_of(tab, "adaptive_thresh")
        p.send(t="patch", target="vision.node", tab=tab["id"], node=ath["id"], key="block_size", value=15)
        _h, m2, _p = frame_meta(p, pred=lambda m: m["role"] == "out" and m["rev"] > rev0)
        assert m2["seq"] > seq0
        now = client.get(f"/api/vision/tabs/{tab['id']}").json()
        assert node_of(now, "adaptive_thresh")["params"]["block_size"] == 15 and now["rev"] >= m2["rev"]
        # the arena detector evaluates a private copy of the active tab's graph
        det_ath = next(n for n in engine.detection.graph.nodes.values() if n.op == "adaptive_thresh")
        assert det_ath.params["block_size"] == 15
        # invalid patches are rejected without touching the graph
        for bad in ({"key": "block_size", "value": 8}, {"key": "min_circ", "value": 0.3}, {"key": "block_size"}):
            p.send(t="patch", target="vision.node", tab=tab["id"], node=ath["id"], **bad)
            assert p.text("error")["code"] == "bad_message"
        p.send(t="patch", target="vision.node", tab="nope", node=1, key="x", value=1)
        assert p.text("error")["code"] == "bad_message"
        p.send(t="patch", value=1)
        assert p.text("error")["code"] == "bad_message"
        after = client.get(f"/api/vision/tabs/{tab['id']}").json()
        assert node_of(after, "adaptive_thresh")["params"]["block_size"] == 15
    finally:
        ws.__exit__(None, None, None)


def test_ws_patch_min_circularity_takes_effect(client: TestClient) -> None:
    tab = client.post("/api/vision/tabs", json={"builtin_preset": COG}).json()
    ell = node_of(tab, "ellipse_filter")
    p, ws = sub_out(client, tab)
    try:
        frame_meta(p)
        p.send(t="patch", target="vision.node", tab=tab["id"], node=ell["id"], key="min_circularity", value=0.9)
        frame_meta(p, pred=lambda m: m["rev"] > tab["rev"])
        now = client.get(f"/api/vision/tabs/{tab['id']}").json()
        prm = node_of(now, "ellipse_filter")["params"]
        assert prm["min_circularity"] == 0.9 and "min_circ" not in prm
    finally:
        ws.__exit__(None, None, None)


def test_dataset_and_studio_sources_and_tab_topic(client: TestClient) -> None:
    tab = first_tab(client)
    r = client.patch(f"/api/vision/tabs/{tab['id']}", json={"source": {"kind": "dataset", "dataset": "tiny", "sample": 1}})
    assert r.status_code == 200
    p, ws = sub_out(client, tab)
    try:
        p.send(t="sub", topic="vision.tabs")
        _h, m, _p = frame_meta(p, pred=lambda m: m["role"] == "out")
        assert m["source"] == "dataset" and (m["src_w"], m["src_h"]) == (32, 32) and "tiny #1" in m["source_label"]
        topic = next(t for t in p.texts if t.get("t") == "topic")  # recorded while waiting for the frame
        assert topic["name"] == "vision.tabs" and topic["data"]["active"] == tab["id"]
        # switch to the victim studio capture
        client.patch(f"/api/vision/tabs/{tab['id']}", json={"source": {"kind": "studio"}})
        assert client.post("/api/data/studio/capture").status_code == 200
        _h, m, _p = frame_meta(p, pred=lambda m: m["source"] == "studio")
        assert (m["src_w"], m["src_h"]) == (640, 480)
        # the source node mode follows (legacy desktop UI compatibility)
        g = client.get(f"/api/vision/tabs/{tab['id']}").json()
        assert node_of(g, "source")["params"]["source_mode"] == 0
    finally:
        ws.__exit__(None, None, None)


def test_closed_tab_stream_is_gone(client: TestClient) -> None:
    t1 = first_tab(client)
    t2 = client.post("/api/vision/tabs", json={}).json()
    with client.websocket_connect("/ws") as ws:
        p = WsProbe(ws)
        p.send(t="hello")
        assert t2["stream_out"] in p.text("hello")["streams"]
        client.delete(f"/api/vision/tabs/{t2['id']}")
        p.send(t="stream.sub", key=t2["stream_out"])
        assert p.text("error")["code"] == "bad_message"
        p.send(t="stream.sub", key=t1["stream_out"])
        assert p.text("stream.ok")["key"] == t1["stream_out"]


def test_gl_stays_off_the_event_loop_thread() -> None:
    """The API module never imports moderngl; GL work is only reachable from the engine tick."""
    import rcj_sim.server.vision_api as api
    import rcj_sim.server.vision_tabs as tabs_mod
    import rcj_sim.vision.preview_service as ps

    for mod in (api, tabs_mod, ps):
        assert "moderngl" not in Path(mod.__file__).read_text()
