"""Train wizard (#149): auto-pick, the chained generate -> train -> evaluate job, cancel cleanup, stage failure and
unique names. The real flow uses a tiny dataset and one epoch."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rcj_sim.dataset import auto_train
from rcj_sim.server import train_wizard
from rcj_sim.server.engine import Engine
from rcj_sim.server.jobs import JobSpec

from test_server_train_tester import client, finish, root_of, wait_for  # noqa: F401  (fixtures)


# -- auto-pick (pure) ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("samples", "epochs", "batch"), [(1, 15, 32), (1500, 15, 32), (2499, 15, 32), (2500, 20, 64), (9999, 20, 64), (10000, 30, 128), (20000, 30, 128)]
)
def test_auto_pick_tiers(samples: int, epochs: int, batch: int) -> None:
    p = auto_train.auto_pick(samples)
    assert (p.epochs, p.batch_size) == (epochs, batch)
    assert p.arch == "resnet_tiny" and p.input_size == 64 and p.preprocess == "gray"
    assert p.patience > 0  # early stopping is always on


def test_auto_pick_is_monotone_and_deterministic() -> None:
    plans = [auto_train.auto_pick(n) for n in range(1, 30000, 250)]
    assert [p.epochs for p in plans] == sorted(p.epochs for p in plans)
    assert [p.batch_size for p in plans] == sorted(p.batch_size for p in plans)
    assert auto_train.auto_pick(6000) == auto_train.auto_pick(6000)


@pytest.mark.parametrize(("n", "held"), [(10, 300), (1500, 300), (6000, 1200), (20000, 2000)])
def test_heldout_size(n: int, held: int) -> None:
    assert auto_train.heldout_samples(n) == held


def test_plans_endpoint(client: TestClient) -> None:  # noqa: F811
    d = client.get("/api/train/wizard/plans").json()
    assert [p["size"] for p in d["plans"]] == ["small", "medium", "large"]
    assert d["plans"][0]["samples"] == auto_train.SIZES["small"] and d["plans"][0]["settings"]["arch"] == "resnet_tiny"
    assert len(d["classes"]) == 5 and d["plans"][0]["time_estimate"]


# -- unique names ----------------------------------------------------------------------------------------------


def test_unique_names_never_collide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_wizard.time, "strftime", lambda _f: "20260101-000000")
    tokens = iter(["aaaa", "aaaa", "bbbb"])
    monkeypatch.setattr(train_wizard.secrets, "token_hex", lambda _n: next(tokens))
    (tmp_path / "datasets" / "wiz_20260101-000000_aaaa").mkdir(parents=True)
    ds, held = train_wizard.unique_names(tmp_path)
    assert ds == "wiz_20260101-000000_bbbb" and held == ds + "_heldout"
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / f"{ds}.onnx").write_bytes(b"x")
    more = iter(["bbbb", "cccc"])
    monkeypatch.setattr(train_wizard.secrets, "token_hex", lambda _n: next(more))
    assert train_wizard.unique_names(tmp_path)[0].endswith("cccc")


# -- the chained job -------------------------------------------------------------------------------------------


@pytest.fixture
def tiny_plan(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(auto_train.SIZES, "small", 60)
    monkeypatch.setattr(train_wizard, "heldout_samples", lambda _n: 40)
    monkeypatch.setattr(
        train_wizard, "auto_pick", lambda _n: auto_train.AutoPlan("resnet_tiny", 64, "gray", epochs=1, batch_size=16, patience=2)
    )


def leftovers(root: Path) -> list[str]:
    out: list[str] = []
    for sub in ("datasets", "models"):
        d = root / sub
        if d.is_dir():
            out += [p.name for p in d.iterdir() if p.name.startswith((".gen-", ".old-", ".export-", "wiz_"))]
    return out


@pytest.mark.slow
def test_wizard_end_to_end_tiny(client: TestClient, tiny_plan: None) -> None:  # noqa: F811
    root = root_of(client)
    job = client.post("/api/train/wizard", json={"size": "small"}).json()
    info = finish(client, job["id"], timeout=300)
    assert info["state"] == "succeeded", info
    # exactly one user-visible job: the children are hidden
    assert [j["kind"] for j in client.get("/api/jobs").json()] == ["train.wizard"]
    res = client.get(f"/api/train/wizard/{info['run_id']}").json()
    assert res["dataset"].startswith("wiz_") and res["heldout_dataset"] == res["dataset"] + "_heldout"
    assert "held-out" in res["evaluated_on"] and res["total"] == 40
    assert 0.0 <= res["accuracy"] <= 1.0 and len(res["classes"]) == 5
    assert len(res["confusion"]) == 5 and sum(map(sum, res["confusion"])) == 40
    assert {r["class_name"] for r in res["per_class"]} == set(res["classes"])
    assert (root / res["model"]).is_file() and (root / "datasets" / res["dataset"]).is_dir()
    # a recorded run linking dataset, train and eval runs
    run = client.app.state.runs.get(info["run_id"])  # type: ignore[attr-defined]
    assert run.kind == "train-wizard" and run.status == "succeeded"
    assert {res["dataset_run"], res["train_run"], res["eval_run"]} <= set(run.parents)
    assert run.inputs["model"] == res["model"]
    # held-out seed differs from the training seed
    cfg = client.app.state.runs.get(res["dataset_run"]).config  # type: ignore[attr-defined]
    held_cfg = client.app.state.runs.get(run.parents[1]).config  # type: ignore[attr-defined]
    assert cfg["seed"] != held_cfg["seed"]


@pytest.mark.slow
def test_wizard_cancel_during_train_leaves_nothing(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setitem(auto_train.SIZES, "small", 400)
    monkeypatch.setattr(train_wizard, "heldout_samples", lambda _n: 40)
    monkeypatch.setattr(
        train_wizard, "auto_pick", lambda _n: auto_train.AutoPlan("resnet_tiny", 64, "gray", epochs=200, batch_size=16, patience=0)
    )
    root = root_of(client)
    job = client.post("/api/train/wizard", json={"size": "small"}).json()
    jid = job["id"]
    assert wait_for(lambda: client.get(f"/api/jobs/{jid}").json()["progress_text"].startswith("Train"), 120)
    assert client.post(f"/api/jobs/{jid}/cancel").status_code == 200
    info = finish(client, jid, timeout=60)
    assert info["state"] == "cancelled"
    assert wait_for(lambda: not leftovers(root), 10), leftovers(root)


def test_wizard_cancel_during_generate_leaves_nothing(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setitem(auto_train.SIZES, "small", 20000)
    root = root_of(client)
    jid = client.post("/api/train/wizard", json={"size": "small"}).json()["id"]
    assert wait_for(lambda: client.get(f"/api/jobs/{jid}").json()["state"] == "running", 10)
    time.sleep(1.0)
    client.post(f"/api/jobs/{jid}/cancel")
    info = finish(client, jid, timeout=60)
    assert info["state"] == "cancelled"
    assert wait_for(lambda: not leftovers(root), 10), leftovers(root)


# -- stage failure ---------------------------------------------------------------------------------------------


def _failing_spec(*_a: Any, **_k: Any) -> JobSpec:
    return JobSpec(kind="test.fail", title="boom", executor="thread", hidden=True)


def _boom(_ctx: Any) -> None:
    raise RuntimeError("boom")


def test_stage_failure_names_the_stage(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(train_wizard, "fast2d_spec", _failing_spec)
    monkeypatch.setattr(train_wizard, "run_fast2d", _boom)
    root = root_of(client)
    jid = client.post("/api/train/wizard", json={"size": "small"}).json()["id"]
    info = finish(client, jid, timeout=30)
    assert info["state"] == "failed"
    assert "Stage 'generate' failed" in info["error"] and "boom" in info["error"]
    assert not (root / "models").exists() or not list((root / "models").glob("wiz_*"))
    run = client.app.state.runs.get(info["run_id"])  # type: ignore[attr-defined]
    assert run.status == "failed" and "generate" in run.summary["error"]
    assert client.get(f"/api/train/wizard/{info['run_id']}").status_code == 404


def test_cleanup_keeps_another_trainings_export(tmp_path: Path) -> None:
    from rcj_sim.server.train_wizard import cleanup

    models = tmp_path / "models"
    (models / ".export-wiz_a-x1").mkdir(parents=True)
    (models / ".export-manual-x2").mkdir()
    cleanup(tmp_path, [], "wiz_a")
    assert not (models / ".export-wiz_a-x1").exists()
    assert (models / ".export-manual-x2").is_dir()


def test_second_wizard_is_rejected_while_one_runs(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    import rcj_sim.server.train_wizard as tw

    release = threading.Event()

    def blocked(*_a, **_k):
        def job(ctx):
            while not (release.is_set() or ctx.cancelled.is_set()):
                time.sleep(0.01)
            return {}
        return job

    monkeypatch.setattr(tw, "make_wizard_job", blocked)
    first = client.post("/api/train/wizard", json={"size": "small"})
    assert first.status_code == 200
    try:
        assert client.post("/api/train/wizard", json={"size": "small"}).status_code == 409
    finally:
        release.set()
    assert wait_for(lambda: client.get(f"/api/jobs/{first.json()['id']}").json()["state"] == "succeeded")
