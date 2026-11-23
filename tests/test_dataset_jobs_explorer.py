"""Dataset generation jobs (C2) and the dataset explorer (C3): jobs, runs, presets, atlas, relabel/delete, audit fixes."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rcj_sim.dataset import explorer
from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from test_server_streams import ws_session


def wait_for(pred: Callable[[], bool], timeout: float = 90.0, step: float = 0.05) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return False


@pytest.fixture
def client(engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "root_dir", tmp_path)
    with TestClient(create_app(engine, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs")) as c:
        c.root = tmp_path  # type: ignore[attr-defined]
        yield c


def root_of(c: TestClient) -> Path:
    return c.root  # type: ignore[attr-defined]


def run_job(client: TestClient, body: dict | None = None, timeout: float = 120.0) -> dict:
    r = client.post("/api/data/generate", json=body)
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    assert wait_for(lambda: client.get(f"/api/jobs/{jid}").json()["state"] in ("succeeded", "failed", "cancelled"), timeout)
    return client.get(f"/api/jobs/{jid}").json()


def make_dataset(root: Path, name: str, size: int, labels: list[str]) -> Path:
    d = root / "datasets" / name
    lines, imgs, lbls = [], [], []
    for i, lb in enumerate(labels):
        (d / lb).mkdir(parents=True, exist_ok=True)
        im = np.full((size, size), 10 + i * 20, dtype=np.uint8)
        cv2.imwrite(str(d / lb / f"{i:05d}.png"), im)
        lines.append(json.dumps({"file": f"{lb}/{i:05d}.png", "label": lb, "victim_id": f"v{i}"}))
        imgs.append(im)
        lbls.append(lb)
    (d / "metadata.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(d / "dataset.npz", images=np.stack(imgs), labels=np.array(lbls))
    return d


def no_staging(root: Path) -> bool:
    return not [p for p in (root / "datasets").iterdir() if p.name.startswith(".")]


# -- explorer (C3) ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("size", [32, 64])
def test_explorer_native_size_atlas_relabel_delete(client: TestClient, size: int) -> None:
    ds_dir = make_dataset(root_of(client), f"fx{size}", size, ["happy", "sad", "happy", "neutral", "sad", "happy"])
    lst = client.get("/api/datasets").json()
    info = next(d for d in lst if d["name"] == f"fx{size}")
    assert info["count"] == 6 and info["size"] == [size, size] and info["classes"] == {"happy": 3, "neutral": 1, "sad": 2}
    assert info["has_npz"] and info["bytes"] > 0

    page = client.get(f"/api/datasets/fx{size}/samples", params={"class": "happy", "limit": 2}).json()
    assert page["total"] == 3 and [s["id"] for s in page["samples"]] == [0, 2]
    assert client.get(f"/api/datasets/fx{size}/samples", params={"q": "v3"}).json()["total"] == 1

    r = client.get(f"/api/datasets/fx{size}/atlas", params={"limit": 6, "size": 48, "cols": 4})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    im = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert im.shape == (2 * 48, 4 * 48) and r.headers["x-atlas-count"] == "6"
    assert int(im[5, 5]) == 10 and int(im[5, 48 + 5]) == 30  # cells are row-major in sample order
    etag = r.headers["etag"]
    assert "cache-control" in r.headers
    q = {"limit": 6, "size": 48, "cols": 4}
    assert client.get(f"/api/datasets/fx{size}/atlas", params=q, headers={"If-None-Match": etag}).status_code == 304
    imm = client.get(f"/api/datasets/fx{size}/atlas", params={**q, "rev": info["rev"]})
    assert "immutable" in imm.headers["cache-control"]

    full = client.get(f"/api/datasets/fx{size}/samples/1/image")
    assert cv2.imdecode(np.frombuffer(full.content, np.uint8), cv2.IMREAD_GRAYSCALE).shape == (size, size)
    assert client.get(f"/api/datasets/fx{size}/samples/99/image").status_code == 422

    # relabel 0 and 1 -> neutral: files move, metadata + npz stay consistent, native size kept
    out = client.post(f"/api/datasets/fx{size}/relabel", json={"ids": [0, 1], "label": "neutral", "rev": info["rev"]}).json()
    assert out["changed"] == 2 and out["dataset"]["classes"] == {"happy": 2, "neutral": 3, "sad": 1}
    assert client.post(f"/api/datasets/fx{size}/relabel", json={"ids": [0], "label": "x", "rev": info["rev"]}).status_code == 409
    assert client.post(f"/api/datasets/fx{size}/relabel", json={"ids": [0], "label": "../evil"}).status_code == 422
    assert (ds_dir / "neutral" / "00000.png").exists() and not (ds_dir / "happy" / "00000.png").exists()
    meta = [json.loads(ln) for ln in (ds_dir / "metadata.jsonl").read_text().splitlines()]
    with np.load(ds_dir / "dataset.npz") as d:
        assert d["images"].shape == (6, size, size) and list(d["labels"]) == [m["label"] for m in meta]

    cur = client.get(f"/api/datasets/fx{size}").json()["rev"]
    out = client.post(f"/api/datasets/fx{size}/delete", json={"ids": [2, 5], "rev": cur}).json()
    assert out["changed"] == 2 and out["dataset"]["count"] == 4
    meta = [json.loads(ln) for ln in (ds_dir / "metadata.jsonl").read_text().splitlines()]
    assert len(meta) == 4 and not (ds_dir / "happy" / "00002.png").exists()
    with np.load(ds_dir / "dataset.npz") as d:
        assert d["images"].shape == (4, size, size)  # 64 px stays 64 px (audit item 6)
        assert list(d["labels"]) == [m["label"] for m in meta]
        assert [int(x[0, 0]) for x in d["images"]] == [10, 30, 70, 90]


def test_explorer_unknown_and_npz_only(client: TestClient) -> None:
    root = root_of(client)
    assert client.get("/api/datasets/nope").status_code == 404
    d = root / "datasets" / "onlynpz"
    d.mkdir(parents=True)
    imgs = np.stack([np.full((64, 64), v, np.uint8) for v in (1, 2, 3)])
    np.savez_compressed(d / "dataset.npz", images=imgs, labels=np.array(["a", "b", "a"]))
    assert client.get("/api/datasets/onlynpz").json()["size"] == [64, 64]
    assert client.post("/api/datasets/onlynpz/relabel", json={"ids": [1], "label": "a"}).json()["dataset"]["classes"] == {"a": 3}
    assert client.post("/api/datasets/onlynpz/delete", json={"ids": [0]}).json()["dataset"]["count"] == 2
    with np.load(d / "dataset.npz") as z:
        assert z["images"].shape == (2, 64, 64) and [int(x[0, 0]) for x in z["images"]] == [2, 3]
    assert not (d / "metadata.jsonl").exists()


def test_explorer_module_mixed_sizes_drop_npz(tmp_path: Path) -> None:
    d = make_dataset(tmp_path, "mix", 32, ["a", "b", "a"])
    cv2.imwrite(str(d / "a" / "00002.png"), np.zeros((64, 64), np.uint8))  # one image has another size
    (d / "dataset.npz").unlink()  # force a rebuild from the PNGs
    ds = explorer.Dataset.load(d)
    ds.relabel([0], "b")
    assert not (d / "dataset.npz").exists()  # ragged shapes cannot be stacked; nothing is resized
    assert ds.image(2).shape == (64, 64)


# -- presets ---------------------------------------------------------------------------------------------------


def test_generate_presets_roundtrip(client: TestClient) -> None:
    root = root_of(client)
    lst = client.get("/api/data/presets/generate").json()["presets"]
    builtin = [p["name"] for p in lst if p["builtin"]]
    assert "CM5 64x64 Otsu BW (High-Contrast)" in builtin and len(builtin) == 5
    r = client.post("/api/data/presets/generate/CM5 64x64 Otsu BW (High-Contrast)/apply")
    assert r.status_code == 200, r.text
    g = client.get("/api/settings").json()["data"]
    assert g["generate"]["size"] == 64 and g["generate"]["format"] == "otsu" and g["generate"]["samples"] == 3000
    assert g["generate"]["classes_preset"] == 1 and g["studio"]["smiley"]["color_mode"] == 1
    pbr = client.post("/api/data/presets/generate/3D PBR Studio + Vision ROI (Hard)/apply").json()["generate"]
    assert pbr["mode"] == "pbr3d" and pbr["difficulty"] == "hard" and pbr["studio_3tile"] is True

    client.patch("/api/settings", json={"data": {"generate": {"samples": 77, "mode": "fast2d"}}})
    assert client.post("/api/data/presets/generate", json={"name": "mine"}).status_code == 200
    assert (root / "datasets" / "presets" / "mine.json").is_file()
    assert [p["name"] for p in client.get("/api/data/presets/generate").json()["presets"] if not p["builtin"]] == ["mine"]
    client.patch("/api/settings", json={"data": {"generate": {"samples": 5}}})
    client.post("/api/data/presets/generate/mine/apply")
    assert client.get("/api/settings").json()["data"]["generate"]["samples"] == 77
    assert client.post("/api/data/presets/generate", json={"name": "Quick Smoke Test (200 Samples)"}).status_code == 409
    assert client.delete("/api/data/presets/generate/Quick Smoke Test (200 Samples)").status_code == 403
    assert client.delete("/api/data/presets/generate/mine").status_code == 200
    assert client.delete("/api/data/presets/generate/mine").status_code == 404
    assert client.post("/api/data/presets/generate/nope/apply").status_code == 404
    # an old legacy desktop UI dump in datasets/presets is understood too
    (root / "datasets" / "presets" / "old.json").write_text(json.dumps({"dataset_gen_mode": 0, "dataset_samples": 33, "dataset_gt_bw": 1}))
    client.post("/api/data/presets/generate/old/apply")
    gg = client.get("/api/settings").json()["data"]["generate"]
    assert gg["samples"] == 33 and gg["format"] == "otsu"


def test_generate_settings_ranges_and_validation(client: TestClient) -> None:
    from rcj_sim.server.settings import AppSettings

    p = AppSettings.model_json_schema()["$defs"]["GenerateSettings"]["properties"]
    assert p["persp_deg"]["maximum"] == 45.0 and p["jpeg_min"]["minimum"] == 30 and p["format"]["enum_labels"]["otsu"] == "Otsu BW"
    for bad in ({"size": 48}, {"format": "bw"}, {"samples": 0}, {"jpeg_min": 5}, {"mode": "x"}):
        assert client.patch("/api/settings", json={"data": {"generate": bad}}).status_code == 422, bad
    assert client.post("/api/data/generate", json={"out_dir": "../escape"}).status_code == 422
    assert client.post("/api/data/generate", json={"out_dir": "datasets/a/b"}).status_code == 422
    assert client.post("/api/data/generate", json={"roi_script": "nope"}).status_code == 422
    assert client.get("/api/data/roi-scripts").json()["scripts"][0]["id"] == "active"


# -- fast2d job ------------------------------------------------------------------------------------------------

F2D = {"mode": "fast2d", "out_dir": "datasets/f2d", "samples": 20, "size": 32, "classes_preset": 1, "seed": 5}


def test_fast2d_job_creates_dataset_and_run(client: TestClient) -> None:
    root = root_of(client)
    job = run_job(client, F2D)
    assert job["state"] == "succeeded", job
    assert job["executor"] == "process" and job["run_id"]
    ds = client.get("/api/datasets/f2d").json()
    assert ds["count"] == 20 and ds["size"] == [32, 32] and set(ds["classes"]) == {"happy", "sad", "neutral", "cognitive", "unknown"}
    run = client.get(f"/api/runs/{job['run_id']}").json()
    assert run["kind"] == "dataset" and run["status"] == "succeeded" and run["config"]["samples"] == 20
    assert run["summary"]["counts"] == ds["classes"] and run["summary"]["total"] == 20 and run["summary"]["content_hash"]
    metrics = client.get(f"/api/runs/{run['id']}/metrics").json()["metrics"]
    assert {m["label"]: m["count"] for m in metrics if m.get("event") == "class_count"} == ds["classes"]
    prev = client.get(f"/api/runs/{run['id']}/artifacts/preview.png")
    assert cv2.imdecode(np.frombuffer(prev.content, np.uint8), cv2.IMREAD_GRAYSCALE).shape == (3 * 64, 8 * 64)
    summ = client.get(f"/api/runs/{run['id']}/artifacts/dataset.json").json()
    assert summ["total"] == 20 and summ["config"]["out_dir"] == "datasets/f2d"
    assert no_staging(root)


def test_fast2d_append_and_overwrite(client: TestClient) -> None:
    root = root_of(client)
    assert run_job(client, F2D)["state"] == "succeeded"
    assert run_job(client, {**F2D, "append": True, "seed": 6, "samples": 10})["state"] == "succeeded"
    assert client.get("/api/datasets/f2d").json()["count"] == 30
    with np.load(root / "datasets/f2d/dataset.npz") as z:
        assert len(z["images"]) == 30
    assert run_job(client, {**F2D, "samples": 8})["state"] == "succeeded"  # no append: replaces
    assert client.get("/api/datasets/f2d").json()["count"] == 8


def test_format_otsu_differs_from_gray(client: TestClient) -> None:
    root = root_of(client)
    for fmt in ("gray", "otsu"):
        assert run_job(client, {**F2D, "out_dir": f"datasets/{fmt}", "format": fmt, "samples": 10})["state"] == "succeeded"
    with np.load(root / "datasets/gray/dataset.npz") as a, np.load(root / "datasets/otsu/dataset.npz") as b:
        assert len(np.unique(b["images"])) <= 2  # Otsu output is pure black/white
        assert len(np.unique(a["images"])) > 2
        assert not np.array_equal(a["images"], b["images"])


def test_five_class_preset_generates_all_ring_counts(client: TestClient) -> None:
    """Audit item 7: the 5-class preset must cycle through 1..5 rings, not only 4."""
    root = root_of(client)
    assert run_job(client, {**F2D, "out_dir": "datasets/rings", "samples": 50})["state"] == "succeeded"
    kinds = {json.loads(ln)["subtype"] for ln in (root / "datasets/rings/metadata.jsonl").read_text().splitlines()}
    assert {f"cognitive_{n}rings" for n in range(1, 6)} <= kinds


def test_cancel_leaves_no_partial_dataset(client: TestClient) -> None:
    root = root_of(client)
    make_dataset(root, "keep", 32, ["a", "b"])  # an existing dataset must survive a cancelled overwrite
    before = (root / "datasets/keep/metadata.jsonl").read_text()
    big = {**F2D, "out_dir": "datasets/keep", "samples": 100000}
    jid = client.post("/api/data/generate", json=big).json()["id"]
    assert wait_for(lambda: (client.get(f"/api/jobs/{jid}").json()["progress"] or 0) > 0, 60)
    assert client.post("/api/data/generate", json=big).status_code == 409  # same target is already being generated
    assert client.post(f"/api/jobs/{jid}/cancel").status_code == 200
    assert wait_for(lambda: client.get(f"/api/jobs/{jid}").json()["state"] == "cancelled", 30)
    assert (root / "datasets/keep/metadata.jsonl").read_text() == before
    assert no_staging(root)
    # a cancelled fresh dataset leaves nothing at all
    jid = client.post("/api/data/generate", json={**big, "out_dir": "datasets/fresh"}).json()["id"]
    assert wait_for(lambda: (client.get(f"/api/jobs/{jid}").json()["progress"] or 0) > 0, 60)
    client.post(f"/api/jobs/{jid}/cancel")
    assert wait_for(lambda: client.get(f"/api/jobs/{jid}").json()["state"] == "cancelled", 30)
    assert not (root / "datasets/fresh").exists()
    assert no_staging(root)


def test_generation_publishes_datasets_changed(client: TestClient, engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="sub", topic="events")
        assert run_job(client, {**F2D, "samples": 4})["state"] == "succeeded"
        p.drain(1.0)
        assert any(m.get("name") == "events" and m["data"].get("kind") == "datasets.changed" for m in p.texts)


# -- pbr3d job -------------------------------------------------------------------------------------------------

PBR = {"mode": "pbr3d", "out_dir": "datasets/pbr", "samples": 2, "size": 32, "classes_preset": 3, "studio_3tile": True,
       "vary_image": True, "roi_mode": "ground_truth", "seed": 3}


def test_pbr3d_job_tiny(client: TestClient) -> None:
    job = run_job(client, PBR, timeout=180)
    assert job["state"] == "succeeded", job
    assert job["executor"] == "gl" and job["resources"] == ["scene"] and job["run_id"]
    ds = client.get("/api/datasets/pbr").json()
    assert ds["count"] >= 1 and ds["size"] == [32, 32]
    run = client.get(f"/api/runs/{job['run_id']}").json()
    assert run["kind"] == "dataset" and run["summary"]["counts"] == ds["classes"]
    assert run["config"]["variance"]["pose"]["dist_max_cm"] > 0  # the data.studio variance is part of the run
    assert client.get(f"/api/runs/{run['id']}/artifacts/preview.png").status_code == 200


@pytest.mark.slow
def test_pbr3d_job_ten_samples_and_otsu(client: TestClient) -> None:
    job = run_job(client, {**PBR, "samples": 10, "format": "otsu", "size": 64}, timeout=300)
    assert job["state"] == "succeeded", job
    with np.load(root_of(client) / "datasets/pbr/dataset.npz") as z:
        assert z["images"].shape[1:] == (64, 64) and len(np.unique(z["images"])) <= 2  # format otsu is honoured


def test_pbr3d_cancel_rolls_back(client: TestClient) -> None:
    root = root_of(client)
    jid = client.post("/api/data/generate", json={**PBR, "samples": 500}).json()["id"]
    assert wait_for(lambda: (client.get(f"/api/jobs/{jid}").json()["progress"] or 0) > 0, 120)
    client.post(f"/api/jobs/{jid}/cancel")
    assert wait_for(lambda: client.get(f"/api/jobs/{jid}").json()["state"] == "cancelled", 60)
    assert not (root / "datasets/pbr").exists()
    assert no_staging(root)


def test_pbr3d_fake_patches_use_requested_size(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Audit item 4: the 3D exporter's fake patches follow ``size`` (it used to hardcode 32)."""
    from rcj_sim.dataset import exporter_3d

    seen: list[int] = []
    orig = exporter_3d.generate_grayscale_fake_patch

    def spy(size, *a, **k):
        seen.append(size)
        return orig(size, *a, **k)

    monkeypatch.setattr(exporter_3d, "generate_grayscale_fake_patch", spy)
    body = {**PBR, "out_dir": "datasets/fk", "samples": 6, "size": 64, "classes_preset": 8, "include_wall_fakes": False}
    assert run_job(client, body, timeout=180)["state"] == "succeeded"
    assert seen and set(seen) == {64}
    assert client.get("/api/datasets/fk").json()["size"] == [64, 64]


def test_pose_sampler_without_clear_pose_does_not_raise() -> None:
    """Audit item 3: ``cam_y`` must be bound even when both pose search loops fail."""
    import random
    from types import SimpleNamespace

    from rcj_sim.core.maze_schema import load_maze
    from rcj_sim.dataset.pose_sampler import sample_victim_render_pose
    from rcj_sim.dataset.variance import LightingVarianceConfig, NoiseVarianceConfig, RobotPoseRangeConfig
    from rcj_sim.render.pbr_renderer import LightingSettings

    maze = load_maze(Path(__file__).resolve().parents[1] / "assets" / "sample_maze.json")
    v = maze.victims[0]
    tile = next(iter(maze.tiles.values()))
    blocker = SimpleNamespace(min_x=-1e3, max_x=1e3, min_z=-1e3, max_z=1e3, elevation_y=tile.elevation_m)  # everything blocked
    sp = sample_victim_render_pose(
        maze, v, [blocker], RobotPoseRangeConfig(), LightingVarianceConfig(), NoiseVarianceConfig(), LightingSettings(),
        rng=random.Random(1),
    )
    assert sp.c_pos is not None
