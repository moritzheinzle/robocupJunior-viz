"""CNN training process job (D1) and ONNX tester API (D2): config + job wiring (stubbed trainer), a real 1-epoch run
(slow), cancel, the model cache, predict/evaluate, and the labels.json ``preprocess`` handling."""

from __future__ import annotations

import base64
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rcj_sim.dataset import cnn_trainer
from rcj_sim.dataset.cnn_trainer import OnnxNetWrapper, load_onnx_classifier, predict_onnx_sample
from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.settings import AppSettings

REPO = Path(__file__).resolve().parents[1]
CLASSES3 = ("happy", "sad", "neutral")


def wait_for(pred: Callable[[], bool], timeout: float = 90.0, step: float = 0.05) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return False


def make_dataset(root: Path, name: str, size: int, per_class: int, classes: tuple[str, ...] = CLASSES3) -> Path:
    """A tiny separable dataset (bright left / right / top half) in the explorer's metadata.jsonl layout."""
    rng = np.random.default_rng(0)
    d = root / "datasets" / name
    lines = []
    for ci, lb in enumerate(classes):
        (d / lb).mkdir(parents=True, exist_ok=True)
        for k in range(per_class):
            im = np.full((size, size), 40, np.uint8)
            h = size // 2
            if ci % 3 == 0:
                im[:, :h] = 200
            elif ci % 3 == 1:
                im[:, h:] = 200
            else:
                im[:h, :] = 200
            im = np.clip(im + rng.normal(0, 8, im.shape), 0, 255).astype(np.uint8)
            f = f"{lb}/{k:04d}.png"
            cv2.imwrite(str(d / f), im)
            lines.append(json.dumps({"file": f, "label": lb}))
    (d / "metadata.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


@pytest.fixture
def client(engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "root_dir", tmp_path)
    with TestClient(create_app(engine, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs")) as c:
        c.root = tmp_path  # type: ignore[attr-defined]
        yield c


def root_of(c: TestClient) -> Path:
    return c.root  # type: ignore[attr-defined]


def finish(client: TestClient, job_id: str, timeout: float = 120.0) -> dict[str, Any]:
    assert wait_for(lambda: client.get(f"/api/jobs/{job_id}").json()["state"] in ("succeeded", "failed", "cancelled"), timeout)
    return client.get(f"/api/jobs/{job_id}").json()


def install_models(root: Path) -> None:
    """The committed 64px 5-class ResNet (models/) into the test root."""
    (root / "models").mkdir(exist_ok=True)
    for f in ("resnet_64x64_gray.onnx", "resnet_64x64_gray.labels.json"):
        shutil.copy2(REPO / "models" / f, root / "models" / f)


# -- D1: settings, archs, presets, job wiring (no real training) -----------------------------------------------


def test_train_settings_schema_and_validation(client: TestClient) -> None:
    props = AppSettings.model_json_schema()["$defs"]["TrainSettings"]["properties"]
    assert props["epochs"]["minimum"] == 1 and props["epochs"]["maximum"] == 300
    assert props["lr"]["maximum"] == 5e-2
    assert props["arch"]["enum_labels"]["tiny"].startswith("TinySmileyCNN")
    assert client.get("/api/settings").json()["train"]["arch"] == "resnet_tiny"
    for bad in ({"epochs": 0}, {"arch": "vgg"}, {"input_size": 48}, {"patience": 99}, {"lr": 1.0}):
        assert client.patch("/api/settings", json={"train": bad}).status_code == 422, bad
    assert client.patch("/api/settings", json={"train": {"epochs": 3, "dataset": "x"}}).status_code == 200
    archs = client.get("/api/train/archs").json()["archs"]
    assert [a["key"] for a in archs] == [m.key for m in cnn_trainer.MODEL_REGISTRY]
    assert archs[0]["default_input_size"] == 32


def test_train_presets_crud_and_legacy_compat(client: TestClient) -> None:
    root = root_of(client)
    pdir = root / "models" / "presets"
    pdir.mkdir(parents=True)
    shutil.copy2(REPO / "models" / "presets" / "64resnet.json", pdir / "64resnet.json")
    assert [p["name"] for p in client.get("/api/train/presets").json()["presets"]] == ["64resnet"]
    applied = client.post("/api/train/presets/64resnet/apply").json()
    assert applied["arch"] == "resnet_tiny" and applied["input_size"] == 64 and applied["dataset"] == "smiley_32x32"
    assert applied["epochs"] == 25 and applied["class_weighted"] is True
    client.patch("/api/settings", json={"train": {"arch": "tiny", "input_size": 32, "preprocess": "otsu", "epochs": 7}})
    assert client.post("/api/train/presets", json={"name": "my tiny"}).status_code == 200
    saved = json.loads((pdir / "my_tiny.json").read_text())  # the legacy desktop UI format (cnn_panel can load it)
    assert saved["arch_idx"] == 0 and saved["input_size_idx"] == 0 and saved["preprocess_idx"] == 1 and saved["epochs"] == 7
    client.post("/api/train/presets/64resnet/apply")
    got = client.post("/api/train/presets/my_tiny/apply").json()
    assert got["arch"] == "tiny" and got["preprocess"] == "otsu" and got["epochs"] == 7
    assert client.post("/api/train/presets/nope/apply").status_code == 404
    names = [p["name"] for p in client.delete("/api/train/presets/my_tiny").json()["presets"]]
    assert names == ["64resnet"] and client.delete("/api/train/presets/my_tiny").status_code == 404


def test_train_job_wiring_with_stubbed_submit(client: TestClient, engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    root = root_of(client)
    make_dataset(root, "tiny", 32, 4)
    runs = client.app.state.runs  # type: ignore[attr-defined]
    ds_run = runs.create("dataset", "tiny")
    ds_run.finish("succeeded", {"dataset": "tiny", "content_hash": "abc"})
    captured: dict[str, Any] = {}

    monkeypatch.setattr(engine.jobs, "submit", lambda spec, fn: captured.update(spec=spec, fn=fn) or {
        "id": "x", "kind": spec.kind, "title": spec.title, "executor": spec.executor, "resources": sorted(spec.resources),
        "state": "queued", "created_at": 0.0})
    body = {"dataset": "tiny", "arch": "tiny", "input_size": 32, "epochs": 2, "preprocess": "otsu", "auto_name": True}
    r = client.post("/api/train", json=body)
    assert r.status_code == 200, r.text
    spec, fn = captured["spec"], captured["fn"]
    assert fn is cnn_trainer.run_train and spec.kind == "train" and spec.executor == "process"
    assert spec.resources == {"gpu-train"}
    cfg = spec.params["cfg"]
    assert cfg["arch"] == "tiny" and cfg["epochs"] == 2 and cfg["preprocess"] == "otsu" and cfg["input_size"] == 32
    assert cfg["out_onnx"] == str(root / "models" / "tiny_32x32_otsu.onnx")
    assert cfg["dataset_dir"] == str(root / "datasets" / "tiny")
    assert spec.run.kind == "train" and spec.run.parents == [ds_run.id]
    assert spec.run.inputs["dataset"] == "tiny" and spec.run.inputs["dataset_hash"]
    # validation
    assert client.post("/api/train", json={**body, "dataset": "missing"}).status_code == 404
    assert client.post("/api/train", json={**body, "dataset": "../x"}).status_code == 404
    assert client.post("/api/train", json={**body, "auto_name": False, "out_onnx": "../evil.onnx"}).status_code == 422
    assert client.post("/api/train", json={**body, "auto_name": False, "out_onnx": "models/x.txt"}).status_code == 422
    assert client.post("/api/train", json={**body, "epochs": 0}).status_code == 422


def test_run_train_params_roundtrip() -> None:
    cfg = cnn_trainer.TrainConfig.from_dict({"epochs": 3, "arch": "tiny", "bogus": 1})
    assert cfg.epochs == 3 and cfg.arch == "tiny"


# -- D1: a real training run ---------------------------------------------------------------------------------


@pytest.mark.slow
def test_train_one_epoch_run_artifacts_and_engine_ticks(client: TestClient, engine: Engine) -> None:
    root = root_of(client)
    make_dataset(root, "tiny", 32, 14)
    runs = client.app.state.runs  # type: ignore[attr-defined]
    ds_run = runs.create("dataset", "tiny")
    ds_run.finish("succeeded", {"dataset": "tiny"})
    body = {"dataset": "tiny", "arch": "tiny", "input_size": 32, "epochs": 1, "batch_size": 16, "auto_name": True}
    engine.call(lambda a: setattr(a.robot, "auto_explore", True)).result(10)  # an animating sim: one tick per frame
    time.sleep(0.2)
    t0, ticks0 = time.monotonic(), engine.tick_count
    job = client.post("/api/train", json=body).json()
    assert job["executor"] == "process" and job["resources"] == ["gpu-train"]
    seen_detail: list[dict] = []
    deadline = time.monotonic() + 180
    while client.get(f"/api/jobs/{job['id']}").json()["state"] in ("queued", "running") and time.monotonic() < deadline:
        d = engine.jobs.detail(job["id"])
        if d:
            seen_detail.append(d)
        time.sleep(0.05)
    elapsed, ticks = time.monotonic() - t0, engine.tick_count - ticks0
    engine.call(lambda a: setattr(a.robot, "auto_explore", False)).result(10)
    done = client.get(f"/api/jobs/{job['id']}").json()
    assert done["state"] == "succeeded", done
    assert done["progress_text"].startswith("Done"), done["progress_text"]
    assert ticks / elapsed >= 20.0, f"engine starved while training: {ticks} ticks in {elapsed:.1f}s"
    assert seen_detail and {"phase", "epoch", "epochs", "eta_s"} <= set(seen_detail[-1])

    run = client.get(f"/api/runs/{done['run_id']}").json()
    assert run["kind"] == "train" and run["status"] == "succeeded" and run["parents"] == [ds_run.id]
    assert run["summary"]["epochs_run"] == 1 and run["summary"]["classes"] == sorted(CLASSES3)
    rows = client.get(f"/api/runs/{run['id']}/metrics").json()["metrics"]
    ep = [m for m in rows if m.get("event") == "epoch"]
    assert len(ep) == 1 and {"epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr"} <= set(ep[0])
    final = [m for m in rows if m.get("event") == "final"][0]
    assert set(final["f1"]) == set(CLASSES3) and final["params"] > 0
    assert (Path(root) / "runs" / run["id"] / "metrics.jsonl").is_file()

    def art(name: str) -> bytes:
        r = client.get(f"/api/runs/{run['id']}/artifacts/{name}")
        assert r.status_code == 200, name
        return r.content

    assert art("model.onnx")[:1]
    assert json.loads(art("labels.json"))["preprocess"] == "gray"
    assert json.loads(art("confusion.json"))["classes"] == sorted(CLASSES3)
    assert {r["class"] for r in json.loads(art("per_class.json"))} == set(CLASSES3)
    bench = json.loads(art("bench.json"))
    assert bench["params"] > 0 and bench["onnx_kb"] > 0 and bench["ms_per_roi"] >= 0
    out = root / "models" / "tiny_32x32_gray.onnx"
    assert out.is_file() and out.with_suffix(".labels.json").is_file()

    # D2 on the trained model: artifacts-style model.onnx + labels.json (no <name>.labels.json sidecar)
    mid = f"run:{run['id']}"
    listed = {m["id"]: m for m in client.get("/api/tester/models").json()["models"]}
    assert listed[mid]["classes"] == sorted(CLASSES3) and listed[mid]["input_size"] == 32 and listed[mid]["source"] == "run"
    assert "models/tiny_32x32_gray.onnx" in listed
    p = client.post("/api/tester/predict", json={"model": mid, "dataset": "tiny", "sample_id": 0}).json()
    assert [c["label"] for c in p["probs"]] == sorted(CLASSES3) and abs(sum(c["prob"] for c in p["probs"]) - 1) < 1e-4
    ev = finish(client, client.post("/api/tester/evaluate", json={"model": mid, "dataset": "tiny"}).json()["id"])
    assert ev["state"] == "succeeded"
    erun = client.get(f"/api/runs/{ev['run_id']}").json()
    assert erun["kind"] == "eval-model" and run["id"] in erun["parents"] and ds_run.id in erun["parents"]


@pytest.mark.slow
def test_train_cancel_kills_child(client: TestClient, engine: Engine) -> None:
    root = root_of(client)
    make_dataset(root, "tiny", 32, 14)
    body = {"dataset": "tiny", "arch": "tiny", "input_size": 32, "epochs": 300, "batch_size": 8, "auto_name": True}
    job = client.post("/api/train", json=body).json()
    rid = None

    def first_epoch() -> bool:
        nonlocal rid
        j = client.get(f"/api/jobs/{job['id']}").json()
        rid = j["run_id"]
        if j["state"] == "failed":
            pytest.fail(j["error"])
        return bool(rid) and any(m.get("event") == "epoch" for m in client.get(f"/api/runs/{rid}/metrics").json()["metrics"])

    assert wait_for(first_epoch, 120)
    t0 = time.monotonic()
    assert client.post(f"/api/jobs/{job['id']}/cancel").status_code == 200
    done = finish(client, job["id"], 30)
    assert done["state"] == "cancelled"
    assert time.monotonic() - t0 <= engine.jobs.process_grace_s + 2.0
    assert wait_for(lambda: job["id"] not in engine.jobs._procs, 5)
    assert client.get(f"/api/runs/{rid}").json()["status"] == "cancelled"
    assert not (root / "models" / "tiny_32x32_gray.onnx").exists()


# -- D2: tester --------------------------------------------------------------------------------------------------


def test_tester_models_load_cache_and_predict(client: TestClient, engine: Engine) -> None:
    root = root_of(client)
    install_models(root)
    make_dataset(root, "d64", 64, 2, ("happy", "sad", "neutral", "cognitive", "unknown"))
    svc = client.app.state.tester  # type: ignore[attr-defined]
    models = client.get("/api/tester/models").json()["models"]
    assert [m["id"] for m in models] == ["models/resnet_64x64_gray.onnx"]
    m = models[0]
    assert m["classes"] == ["cognitive", "happy", "neutral", "sad", "unknown"] and m["input_size"] == 64
    assert m["preprocess"] == "gray" and m["arch"] == "resnet_tiny" and m["size_kb"] > 10 and not m["loaded"]

    r = client.post("/api/tester/load", json={"path": m["id"]})
    assert r.status_code == 200 and r.json()["loaded"] is True
    n = svc.cache.loads
    body = {"model": m["id"], "dataset": "d64", "sample_id": 1, "perturb": {"noise": 10, "brightness": 20, "rotation": 15, "blur": 3, "hflip": True}}
    p = client.post("/api/tester/predict", json=body)
    assert p.status_code == 200, p.text
    p = p.json()
    assert svc.cache.loads == n  # served from the cache
    assert p["true_label"] == "happy" and p["pred"] in m["classes"] and 0 <= p["conf"] <= 1 and p["infer_ms"] >= 0
    assert abs(sum(c["prob"] for c in p["probs"]) - 1.0) < 1e-4
    img = cv2.imdecode(np.frombuffer(base64.b64decode(p["image_png_b64"]), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert img.shape == (64, 64)
    clean = client.post("/api/tester/predict", json={**body, "perturb": {}}).json()
    cimg = cv2.imdecode(np.frombuffer(base64.b64decode(clean["image_png_b64"]), np.uint8), cv2.IMREAD_GRAYSCALE)
    assert not np.array_equal(img, cimg)  # the perturbation shows in the returned image
    # uploaded image instead of a dataset sample
    ok, png = cv2.imencode(".png", np.full((40, 40), 128, np.uint8))
    up = client.post("/api/tester/predict", json={"model": m["id"], "image_b64": base64.b64encode(png.tobytes()).decode()})
    assert up.status_code == 200 and up.json()["true_label"] is None
    # errors
    assert client.post("/api/tester/predict", json={"model": m["id"]}).status_code == 422
    assert client.post("/api/tester/predict", json={**body, "image_b64": "x"}).status_code == 422
    assert client.post("/api/tester/predict", json={"model": "models/none.onnx", "dataset": "d64", "sample_id": 0}).status_code == 404
    assert client.post("/api/tester/predict", json={"model": "/etc/passwd", "dataset": "d64", "sample_id": 0}).status_code == 422
    assert client.post("/api/tester/predict", json={"model": m["id"], "dataset": "nope", "sample_id": 0}).status_code == 404
    assert client.post("/api/tester/predict", json={**body, "perturb": {"noise": 99}}).status_code == 422
    assert client.post("/api/tester/load", json={}).status_code == 422
    assert client.post("/api/tester/load", json={"run_id": "nope"}).status_code == 404


def test_model_cache_lru_and_mtime(tmp_path: Path) -> None:
    from rcj_sim.server.tester import ModelCache

    install_models(tmp_path)
    src = tmp_path / "models" / "resnet_64x64_gray.onnx"
    paths = []
    for i in range(3):
        p = tmp_path / "models" / f"m{i}.onnx"
        shutil.copy2(src, p)
        shutil.copy2(src.with_suffix(".labels.json"), p.with_suffix(".labels.json"))
        paths.append(p)
    cache = ModelCache(size=2)
    cache.get(paths[0])
    cache.get(paths[0])
    assert cache.loads == 1
    cache.get(paths[1])
    cache.get(paths[2])  # evicts paths[0]
    assert not cache.is_loaded(paths[0]) and cache.is_loaded(paths[1]) and cache.is_loaded(paths[2])
    cache.get(paths[2])
    assert cache.loads == 3
    time.sleep(0.01)
    paths[2].touch()  # new mtime: reloaded, the stale entry is dropped
    cache.get(paths[2])
    assert cache.loads == 4 and len(cache._items) == 2
    # the export replaces the onnx first: a model cached before its labels land must not keep the old classes
    side = paths[2].with_suffix(".labels.json")
    meta = json.loads(side.read_text())
    meta["classes"] = [f"new_{c}" for c in meta["classes"]]
    time.sleep(0.01)
    side.write_text(json.dumps(meta))
    assert cache.get(paths[2]).classes == meta["classes"]
    assert cache.loads == 5 and len(cache._items) == 2


@pytest.mark.parametrize("content", ['{"input_size_idx": null}', "[]"])
def test_malformed_train_preset_is_422(client: TestClient, content: str) -> None:
    pdir = root_of(client) / "models" / "presets"
    pdir.mkdir(parents=True)
    (pdir / "bad.json").write_text(content)
    assert client.post("/api/train/presets/bad/apply").status_code == 422


def test_evaluate_job_run_and_artifacts(client: TestClient) -> None:
    root = root_of(client)
    install_models(root)
    make_dataset(root, "d64", 64, 4, ("happy", "sad", "neutral", "cognitive", "unknown"))
    runs = client.app.state.runs  # type: ignore[attr-defined]
    ds_run = runs.create("dataset", "d64")
    ds_run.finish("succeeded", {"dataset": "d64"})
    r = client.post("/api/tester/evaluate", json={"model": "models/resnet_64x64_gray.onnx", "dataset": "d64", "conf_thresh": 0.9})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["kind"] == "eval.model" and job["executor"] == "thread"
    done = finish(client, job["id"])
    assert done["state"] == "succeeded", done
    run = client.get(f"/api/runs/{done['run_id']}").json()
    assert run["kind"] == "eval-model" and run["parents"] == [ds_run.id] and run["status"] == "succeeded"
    s = run["summary"]
    assert s["total"] == 20 and 0.0 <= s["accuracy"] <= 1.0 and s["n_errors"] == round(20 * (1 - s["accuracy"]))
    assert s["preprocess"] == "gray" and s["input_size"] == 64
    errors = client.get(f"/api/runs/{run['id']}/artifacts/errors.json").json()
    assert len(errors) == s["n_errors"]
    for e in errors:
        assert set(e) == {"id", "true", "pred", "conf"} and e["true"] != e["pred"] and 0 <= e["id"] < 20
    cm = client.get(f"/api/runs/{run['id']}/artifacts/confusion.json").json()
    assert sum(map(sum, cm["matrix"])) == 20 and len(cm["classes"]) == len(cm["matrix"])
    pc = client.get(f"/api/runs/{run['id']}/artifacts/per_class.json").json()
    assert {"class", "precision", "recall", "f1", "support"} <= set(pc[0])
    assert client.get(f"/api/runs/{run['id']}/artifacts/evaluation.json").json()["accuracy"] == s["accuracy"]
    assert any(m.get("event") == "eval" for m in client.get(f"/api/runs/{run['id']}/metrics").json()["metrics"])
    assert client.post("/api/tester/evaluate", json={"model": "models/resnet_64x64_gray.onnx", "dataset": "zz"}).status_code == 404


# -- preprocess handling (APP_AUDIT item 11) -----------------------------------------------------------------------


class _RecordingNet:
    def __init__(self) -> None:
        self.blob: np.ndarray | None = None

    def setInput(self, blob: np.ndarray) -> None:  # noqa: N802 (cv2 API)
        self.blob = blob

    def forward(self) -> np.ndarray:
        return np.array([[0.0, 1.0]], dtype=np.float32)


def _gradient() -> np.ndarray:
    return np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (32, 1))


def test_predict_applies_otsu_preprocess() -> None:
    gray_net, otsu_net = _RecordingNet(), _RecordingNet()
    predict_onnx_sample(OnnxNetWrapper(gray_net, "gray"), _gradient(), ["a", "b"], 32)
    predict_onnx_sample(OnnxNetWrapper(otsu_net, "otsu"), _gradient(), ["a", "b"], 32)
    assert len(np.unique(gray_net.blob)) > 2
    assert set(np.unique(otsu_net.blob).tolist()) == {0.0, 1.0}  # thresholded, scaled to [0, 1]


def test_load_onnx_classifier_honours_labels_preprocess(tmp_path: Path) -> None:
    install_models(tmp_path)
    onnx = tmp_path / "models" / "resnet_64x64_gray.onnx"
    side = onnx.with_suffix(".labels.json")
    meta = json.loads(side.read_text())
    assert load_onnx_classifier(onnx)[0].preprocess == "gray"
    side.write_text(json.dumps({**meta, "preprocess": "OTSU"}))
    net, classes, size = load_onnx_classifier(onnx)
    assert net.preprocess == "otsu" and size == 64 and classes == meta["classes"]
    # run artifacts: model.onnx next to labels.json (no <name>.labels.json)
    art = tmp_path / "art"
    art.mkdir()
    shutil.copy2(onnx, art / "model.onnx")
    (art / "labels.json").write_text(json.dumps({**meta, "preprocess": "otsu"}))
    net, classes, _ = load_onnx_classifier(art / "model.onnx")
    assert net.preprocess == "otsu" and classes == meta["classes"]
    blob = {}
    real = net.net

    class Spy:
        def setInput(self, b):  # noqa: N802
            blob["b"] = b
            real.setInput(b)

        def forward(self):
            return real.forward()

    predict_onnx_sample(OnnxNetWrapper(Spy(), net.preprocess), cv2.resize(_gradient(), (64, 64)), classes, 64)
    assert set(np.unique(blob["b"]).tolist()) <= {0.0, 1.0}


# -- regressions -------------------------------------------------------------------------------------------------


def test_failed_export_keeps_existing_model(tmp_path: Path) -> None:
    from rcj_sim.dataset.cnn_trainer import export_tiny_cnn_onnx, get_model_spec

    out = tmp_path / "m.onnx"
    labels = out.with_suffix(".labels.json")
    out.write_bytes(b"previous model")
    labels.write_text("previous labels", encoding="utf-8")
    model = get_model_spec("tiny").builder(2, 32)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        export_tiny_cnn_onnx(model, out, ["a", "b", "c"], 32, arch="tiny")  # 3 labels for a 2-class model
    assert out.read_bytes() == b"previous model"
    assert labels.read_text(encoding="utf-8") == "previous labels"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.labels.json", "m.onnx"]  # staging dir removed


@pytest.mark.parametrize("payload", ["", "data:image/png;base64,"])
def test_decode_image_rejects_empty(payload: str) -> None:
    from rcj_sim.server.tester import BadInput, decode_image

    with pytest.raises(BadInput):
        decode_image(payload)
