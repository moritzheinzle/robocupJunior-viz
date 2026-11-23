"""Benchmark (#148): matrix validation, aggregation (never-found, n/a), and a small real GL run."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rcj_sim.core.benchmark import aggregate, cell_from_result
from rcj_sim.server.app import create_app
from rcj_sim.server.benchmark_api import validate_matrix
from rcj_sim.server.engine import Engine
from test_server_eval import COMBOS, wait_for

MAZE = "assets/practice-2027.rcjmaze.json"
BODY = {"pipelines": COMBOS, "mazes": [MAZE], "lighting": ["default", "dim"], "max_sim_s": 4.0}


def _res(name: str, matches: list[dict], expected: int, f1: float = 0.5, ms: float = 2.0, **kw):
    tp = sum(1 for m in matches if m["status"] == "MATCH")
    return SimpleNamespace(
        combo_name=name, victim_matches=matches, victims_expected=expected, tp=tp, fp=kw.get("fp", 0), fn=expected - tp,
        precision=1.0, recall=0.5, f1=f1, avg_vision_ms=ms, sim_time_s=10.0, coverage_pct=50.0,
    )


def _m(status: str, t: float = 0.0, gt_type: str = "cognitive", sub_ok=None):
    return {"status": status, "gt": "g", "detected": "d", "sim_time_s": t, "gt_type": gt_type, "sub_ok": sub_ok}


def test_matrix_validation() -> None:
    assert validate_matrix(2, 2, 2) == 8
    with pytest.raises(ValueError, match="limit is 96"):
        validate_matrix(10, 4, 3)


def test_cell_never_found_and_na_sub_accuracy() -> None:
    res = _res("A", [_m("MATCH", 5.0, "harmed"), _m("MISSED")], expected=2)
    cell = cell_from_result(res, "m", "default")
    assert cell["found"] == 1 and cell["never_found"] == 1 and cell["found_rate"] == 0.5
    assert cell["mean_time_found_s"] == 5.0
    assert cell["sub_accuracy"] is None and cell["sub_matched"] == 0  # n/a, not 0
    none = cell_from_result(_res("A", [_m("MISSED")], expected=1), "m", "default")
    assert none["mean_time_found_s"] is None and none["found_rate"] == 0.0


def test_aggregate_pools_and_sorts() -> None:
    a1 = cell_from_result(_res("A", [_m("MATCH", 4.0, sub_ok=True), _m("MISSED")], 2, f1=0.8, ms=2), "m1", "default")
    a2 = cell_from_result(_res("A", [_m("MATCH", 8.0, sub_ok=False), _m("MATCH", 6.0, sub_ok=True)], 2, f1=0.4, ms=4), "m2", "default")
    b = cell_from_result(_res("B", [_m("MISSED")], 1, f1=0.1), "m1", "default")
    board = aggregate([b, a1, a2])
    assert [r["pipeline"] for r in board] == ["A", "B"]
    top = board[0]
    assert top["f1"]["mean"] == pytest.approx(0.6) and top["f1"]["std"] == pytest.approx(0.2) and top["f1"]["n"] == 2
    assert top["found"] == 3 and top["expected"] == 4 and top["never_found"] == 1
    assert top["mean_time_found_s"] == pytest.approx(6.0)  # over found victims only
    assert top["sub_accuracy"] == pytest.approx(2 / 3) and top["sub_matched"] == 3
    assert board[1]["sub_accuracy"] is None and board[1]["mean_time_found_s"] is None


@pytest.fixture
def client(engine: Engine, tmp_path: Path):
    engine.input.release_all()
    with TestClient(create_app(engine, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs")) as c:
        yield c
    engine.input.release_all()


def _wait(client: TestClient, job_id: str) -> dict:
    assert wait_for(lambda: client.get(f"/api/jobs/{job_id}").json()["state"] in ("succeeded", "failed", "cancelled"), timeout=180)
    return client.get(f"/api/jobs/{job_id}").json()


def test_request_validation(client: TestClient) -> None:
    assert client.get("/api/benchmark/options").json()["max_cells"] == 96
    assert client.post("/api/benchmark", json={**BODY, "lighting": ["nope"]}).status_code == 422
    assert client.post("/api/benchmark", json={**BODY, "pipelines": ["nope"]}).status_code == 422
    assert client.post("/api/benchmark", json={**BODY, "mazes": ["assets/missing.json"]}).status_code == 422
    assert client.post("/api/benchmark", json={**BODY, "mazes": ["/etc/passwd"]}).status_code == 422
    assert client.post("/api/benchmark", json={**BODY, "pipelines": []}).status_code == 422
    assert client.get("/api/benchmark/nope").status_code == 404


def test_benchmark_runs_and_leaves_live_maze_alone(client: TestClient) -> None:
    before = client.get("/api/maze").json()
    r = client.post("/api/benchmark", json=BODY)
    assert r.status_code == 200, r.text
    job = _wait(client, r.json()["id"])
    assert job["state"] == "succeeded", job
    assert job["resources"] == ["scene"]
    res = client.get(f"/api/benchmark/{job['run_id']}").json()
    assert len(res["cells"]) == 4 and len(res["leaderboard"]) == 2
    assert {(c["maze"], c["lighting"]) for c in res["cells"]} == {(MAZE, "default"), (MAZE, "dim")}
    assert all(a["cells"] == 2 for a in res["leaderboard"])
    run = client.get(f"/api/runs/{job['run_id']}").json()
    assert run["kind"] == "benchmark" and run["status"] == "succeeded"
    assert client.get("/api/maze").json() == before


def test_cancel(client: TestClient) -> None:
    job = client.post("/api/benchmark", json={**BODY, "max_sim_s": 60.0}).json()
    assert wait_for(lambda: client.get(f"/api/jobs/{job['id']}").json()["state"] == "running", timeout=30)
    client.post(f"/api/jobs/{job['id']}/cancel")
    done = _wait(client, job["id"])
    assert done["state"] == "cancelled"
    assert client.get(f"/api/benchmark/{done['run_id']}").status_code == 404
