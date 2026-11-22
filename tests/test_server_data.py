"""Victim Studio API (chunk C1): data.studio settings, capture + data.victim stream, victims list, presets."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rcj_sim.core.victim_presets import list_victim_presets, load_victim_preset, save_victim_preset
from rcj_sim.dataset.variance import VictimViewConfig
from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.settings import AppSettings
from test_server_streams import WsProbe, decode, ws_session  # noqa: F401


@pytest.fixture
def client(engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # presets go to a throwaway root, never into the repo's configs/
    monkeypatch.setattr(engine, "root_dir", tmp_path)
    with TestClient(create_app(engine, state_dir=tmp_path / "state")) as c:
        c.root = tmp_path  # type: ignore[attr-defined]
        yield c


# -- imports / architecture ------------------------------------------------------------------------------------


def test_imgui_modules_still_import_and_reexport() -> None:
    import rcj_sim.main  # noqa: F401
    import rcj_sim.ui.panels.victim_panel  # noqa: F401
    from rcj_sim.dataset import presets, variance
    from rcj_sim.ui.panels.dataset_gen_ui import DATASET_GEN_PRESETS
    from rcj_sim.ui.state import (
        LightingVarianceConfig,
        NoiseVarianceConfig,
        RobotPoseRangeConfig,
        SmileyVarianceConfig,
        filter_victims_by_category,
    )

    assert DATASET_GEN_PRESETS is presets.DATASET_GEN_PRESETS
    assert LightingVarianceConfig is variance.LightingVarianceConfig
    assert NoiseVarianceConfig is variance.NoiseVarianceConfig
    assert RobotPoseRangeConfig is variance.RobotPoseRangeConfig
    assert SmileyVarianceConfig is variance.SmileyVarianceConfig
    assert filter_victims_by_category is variance.filter_victims_by_category


def test_variance_and_presets_have_no_ui_imports() -> None:
    import subprocess
    import sys

    code = (
        "import sys; import rcj_sim.dataset.variance, rcj_sim.dataset.presets, rcj_sim.dataset.victim_studio, "
        "rcj_sim.server.data_api; assert not any(m.startswith('imgui_bundle') or m.startswith('rcj_sim.ui') for m in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# -- settings --------------------------------------------------------------------------------------------------


def test_studio_ranges_in_schema_and_validation(client: TestClient) -> None:
    defs = AppSettings.model_json_schema()["$defs"]
    p = defs["PoseRangeSettings"]["properties"]["dist_min_cm"]
    assert p["minimum"] == 1.5 and p["maximum"] == 14.0 and p["step"] == 0.1 and p["unit"] == "cm"
    assert defs["NoiseVarianceSettings"]["properties"]["jpeg_quality_min"]["minimum"] == 40
    assert defs["SmileyStyleSettings"]["properties"]["color_mode"]["enum_labels"]["2"] == "Vibrant Colors"
    assert len(defs["StudioSettings"]["properties"]["classes_preset"]["enum_labels"]) == 9
    spec = client.get("/openapi.json").json()["components"]["schemas"]
    assert spec["LightingVarianceSettings"]["properties"]["kelvin_min"]["maximum"] == 6000.0
    assert "VictimFrameMeta" in spec and "StudioSettings" in spec

    for bad in (
        {"data": {"studio": {"pose": {"dist_min_cm": 0.1}}}},
        {"data": {"studio": {"noise": {"jpeg_quality_min": 10}}}},
        {"data": {"studio": {"category": "nope"}}},
        {"data": {"studio": {"smiley": {"color_mode": 9}}}},
        {"data": {"studio": {"classes_preset": 99}}},
    ):
        assert client.patch("/api/settings", json=bad).status_code == 422, bad
    r = client.patch("/api/settings", json={"data": {"studio": {"pose": {"yaw_max_deg": 30}, "category": "smiley"}}})
    assert r.status_code == 200 and r.json()["data"]["studio"]["pose"]["yaw_max_deg"] == 30


# -- capture + stream ------------------------------------------------------------------------------------------


def test_victims_list(client: TestClient) -> None:
    j = client.get("/api/data/studio/victims").json()
    assert len(j["victims"]) >= 1 and len(j["class_presets"]) == 9
    v = j["victims"][0]
    assert {"id", "type", "subtype", "tile", "wall_side", "category"} <= v.keys() and len(v["tile"]) == 3


def test_capture_returns_meta_and_frame_over_ws(client: TestClient, engine: Engine) -> None:
    client.patch("/api/settings", json={"data": {"studio": {"category": "smiley", "vary_image": False}}})
    with ws_session(engine) as p:
        p.send(t="stream.sub", key="data.victim", w=640, h=480)
        p.drain(0.3)  # nothing captured yet is fine
        t0 = time.perf_counter()
        r = client.post("/api/data/studio/capture")
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["mode"] == "maze" and j["category"] == "smiley" and j["victim_type"] == "smiley"
        assert j["pose"]["dist_cm"] > 0 and j["w"] == 640 and j["h"] == 480
        assert j["bbox"] is None or (j["bbox"][0] < j["bbox"][2] and j["bbox"][1] < j["bbox"][3])
        fr = p.frame(10.0)
        assert fr is not None, "capture did not produce a frame"
        hdr, meta, payload = fr
        assert hdr.flags & 0b100 and (hdr.width, hdr.height) == (640, 480)
        m = json.loads(meta)
        assert m["kind"] == "victim" and m["capture_seq"] == j["capture_seq"] and m["victim_id"] == j["victim_id"]
        assert m["label"] == j["victim_subtype"] and m["bbox"] == j["bbox"]
        assert {"pose", "lighting", "noise"} <= m.keys() and m["lighting"]["kelvin"] > 0
        assert decode(payload).shape == (480, 640, 3)
        assert time.perf_counter() - t0 < 5.0


def test_capture_seed_reproducible_and_fast(client: TestClient) -> None:
    client.patch("/api/settings", json={"data": {"studio": {"category": "all", "vary_image": False}}})
    a = client.post("/api/data/studio/capture?seed=1234").json()
    b = client.post("/api/data/studio/capture?seed=1234").json()
    for k in ("victim_id", "pose", "lighting", "noise", "bbox", "seed"):
        assert a[k] == b[k], k
    c = client.post("/api/data/studio/capture?seed=99").json()
    assert (c["pose"], c["victim_id"]) != (a["pose"], a["victim_id"])
    times = sorted(client.post("/api/data/studio/capture?seed=7").json()["ms"] for _ in range(5))
    print("capture ms", times)
    assert times[0] < 200  # budget is ~30 ms on a real GPU; llvmpipe CI is much slower


def test_capture_explicit_target_and_studio_mode(client: TestClient) -> None:
    vid = client.get("/api/data/studio/victims").json()["victims"][0]["id"]
    client.patch("/api/settings", json={"data": {"studio": {"target": vid, "vary_image": False}}})
    j = client.post("/api/data/studio/capture?seed=5").json()
    assert j["victim_id"] == vid
    client.patch("/api/settings", json={"data": {"studio": {"target": None, "studio_3tile": True, "vary_image": True}}})
    j = client.post("/api/data/studio/capture?seed=5").json()
    assert j["mode"] == "studio" and j["studio_config"].startswith("3-Tile")
    assert j["victim_id"].startswith("synth_")


def test_capture_empty_category_is_409(client: TestClient, engine: Engine) -> None:
    n_fake = len([v for v in client.get("/api/data/studio/victims").json()["victims"] if v["category"] == "fake"])
    client.patch("/api/settings", json={"data": {"studio": {"category": "fake", "studio_3tile": False}}})
    if n_fake == 0:
        assert client.post("/api/data/studio/capture").status_code == 409


# -- presets ---------------------------------------------------------------------------------------------------


def test_presets_crud_roundtrip_never_writes_last(client: TestClient) -> None:
    root: Path = client.root  # type: ignore[attr-defined]
    client.patch(
        "/api/settings",
        json={"data": {"studio": {"pose": {"dist_min_cm": 4.5}, "smiley": {"rot_max_deg": 120}, "category": "cognitive",
                                  "studio_3tile": True, "classes_preset": 4}}},
    )
    r = client.post("/api/data/presets/victim", json={"name": "Hard 360"})
    assert r.status_code == 200 and "Hard_360" in r.json()["names"]
    assert client.get("/api/data/presets/victim").json()["names"] == ["Hard_360"]
    assert (root / "configs" / "victim_presets" / "Hard_360.json").is_file()

    # change everything, then apply the preset: data.studio is patched back
    client.patch(
        "/api/settings",
        json={"data": {"studio": {"pose": {"dist_min_cm": 9.0}, "smiley": {"rot_max_deg": 10}, "category": "all",
                                  "studio_3tile": False, "classes_preset": 0}}},
    )
    r = client.post("/api/data/presets/victim/Hard_360/apply")
    assert r.status_code == 200
    s = client.get("/api/settings").json()["data"]["studio"]
    assert s["pose"]["dist_min_cm"] == 4.5 and s["smiley"]["rot_max_deg"] == 120 and s["category"] == "cognitive"
    assert s["studio_3tile"] is True and s["classes_preset"] == 4 and r.json() == s

    assert client.post("/api/data/presets/victim/nope/apply").status_code == 404
    assert client.delete("/api/data/presets/victim/Hard_360").json()["names"] == []
    assert client.delete("/api/data/presets/victim/Hard_360").status_code == 404
    assert client.delete("/api/data/presets/victim/_last").status_code == 404
    assert not (root / "configs" / "victim_presets" / "_last.json").exists()


def test_preset_file_is_imgui_compatible(tmp_path: Path) -> None:
    """The same core functions serve a plain config object and the ImGui adapter (shared file format)."""
    from rcj_sim.ui.state import UIState
    from rcj_sim.ui.victim_preset_adapter import load_victim_preset as ui_load

    cfg = VictimViewConfig()
    cfg.pose_range.dist_min_cm = 3.3
    cfg.dataset["dataset_samples"] = 321
    save_victim_preset(tmp_path, "plain", cfg)
    assert list_victim_presets(tmp_path) == ["plain"] and not (tmp_path / "configs/victim_presets/_last.json").exists()
    back = VictimViewConfig()
    assert load_victim_preset(tmp_path, "plain", back) and back.pose_range.dist_min_cm == 3.3
    assert back.dataset["dataset_samples"] == 321
    st = UIState()
    assert ui_load(tmp_path, "plain", st, also_last=False)
    assert st.pose_range.dist_min_cm == 3.3 and st.dataset_samples == 321


def test_capture_victim_view_imgui_path(engine: Engine) -> None:
    """The ImGui call shape: UIState adapter, global RNG, no readback."""
    from rcj_sim.dataset.victim_studio import VictimStudioConfig, capture_victim_view
    from rcj_sim.ui.state import UIState

    cfg = VictimStudioConfig.from_ui_state(UIState())
    cap = engine.call(lambda a: capture_victim_view(a, cfg, read_image=False)).result(30)
    assert cap.image is None and cap.pose.dist_m > 0 and "Victim:" in cap.info_text()
