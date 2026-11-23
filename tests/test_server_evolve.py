"""Evolve API (chunk E3): benchmark builders + cache, evolution thread job (detail, metrics, Pareto), cancel / stop /
pause latency and partial results, candidate actions (to-vision new/replace, cpp, save) and the preview stream."""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rcj_sim.evolution import BenchmarkSample, ShapedVisionEvaluator
from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.evolve_bench import BenchmarkCache, BenchmarkEntry, BenchmarkTooLarge, benchmark_key
from rcj_sim.server.schemas.evolve import BenchmarkMode, BenchmarkRequest
from rcj_sim.server.vision_tabs import MAX_TABS
from test_server_streams import WsProbe

REPO = Path(__file__).resolve().parents[1]


def wait_for(pred: Callable[[], bool], timeout: float = 60.0, step: float = 0.02) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return False


@pytest.fixture
def client(engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(engine, "root_dir", tmp_path)  # saved pipelines / models resolve into a throwaway root
    with TestClient(create_app(engine, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs")) as c:
        c.root = tmp_path  # type: ignore[attr-defined]
        c.engine = engine  # type: ignore[attr-defined]
        yield c
    for s in engine.evolve.sessions():  # one evolution at a time: never leak a running one into the next test
        if not s.terminal():
            engine.jobs.cancel(s.job_id)
            wait_for(s.terminal, 15)


def job_state(c: TestClient, job_id: str) -> str:
    return c.get(f"/api/jobs/{job_id}").json()["state"]


def wait_job(c: TestClient, job_id: str, timeout: float = 60.0) -> str:
    assert wait_for(lambda: job_state(c, job_id) in ("succeeded", "failed", "cancelled"), timeout), "job did not end"
    return job_state(c, job_id)


def build_synth(c: TestClient, **kw) -> str:
    body = {"mode": "synthetic", "num_samples": 10, "holdout_frac": 0.2, "seed": 1, **kw}
    r = c.post("/api/evolve/benchmarks", json=body)
    assert r.status_code == 200, r.text
    b = r.json()
    if b["job"] is not None:
        assert wait_job(c, b["job"]["id"]) == "succeeded", c.get(f"/api/jobs/{b['job']['id']}").json()
    return b["benchmark_id"]


def start(c: TestClient, bench: str, **cfg) -> str:
    cfg = {"population_size": 6, "max_generations": 2, "num_nodes": 8, "elite_count": 2, "workers": 2, **cfg}
    r = c.post("/api/evolve", json={"config": cfg, "benchmark_id": bench})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def detail(c: TestClient, job: str) -> dict:
    return c.get(f"/api/evolve/{job}").json()


@pytest.fixture
def slow_eval(monkeypatch: pytest.MonkeyPatch):
    """Every candidate evaluation takes at least ``delay`` seconds (so a generation lasts seconds)."""
    orig = ShapedVisionEvaluator.evaluate
    state = {"delay": 0.15}

    def slow(self, cand, samples, cfg):  # noqa: ANN001
        time.sleep(state["delay"])
        return orig(self, cand, samples, cfg)

    monkeypatch.setattr(ShapedVisionEvaluator, "evaluate", slow)
    return state


# -- backends / validation ------------------------------------------------------------------------------------------


def test_backends_and_validation(client: TestClient) -> None:
    b = client.get("/api/evolve/backends").json()
    assert {x["name"] for x in b["backends"]} >= {"cgp_nsga2", "random_baseline"}
    assert b["benchmark_modes"] == ["synthetic", "pack3d", "maze"]
    bench = build_synth(client)

    def bad(cfg: dict, status: int = 422, **extra) -> str:
        r = client.post("/api/evolve", json={"config": cfg, "benchmark_id": extra.get("bench", bench)})
        assert r.status_code == status, r.text
        return r.text

    bad({"population_size": 2})
    bad({"population_size": 500})
    bad({"max_generations": 0})
    bad({"workers": 64})
    bad({"mutation_rate": 5})
    bad({"population_size": 6, "elite_count": 9})
    bad({"backend": "nope"})
    bad({"surprise": 1})
    assert "outside" in bad({"onnx_path": "../../etc/passwd"})
    assert "outside" in bad({"onnx_path": "/etc/passwd"})
    assert "no model" in bad({"target_mode": "end_to_end", "onnx_path": "models/missing.onnx"})
    bad({}, 404, bench="deadbeef")
    assert client.post("/api/evolve", json={"config": {}, "benchmark_id": bench, "seed_tab": "t999"}).status_code == 404
    assert client.post("/api/evolve/benchmarks", json={"mode": "synthetic", "num_samples": 2}).status_code == 422
    assert client.post("/api/evolve/benchmarks", json={"mode": "synthetic", "num_samples": 9999}).status_code == 422
    assert client.post("/api/evolve/benchmarks", json={"mode": "synthetic", "holdout_frac": 0.9}).status_code == 422
    assert client.post("/api/evolve/benchmarks", json={"mode": "bogus"}).status_code == 422
    assert client.get("/api/evolve/nope").status_code == 404
    assert client.get("/api/evolve/benchmarks/nope").status_code == 404
    # nothing ran
    assert client.get("/api/evolve").json()["sessions"] == []


# -- benchmark cache --------------------------------------------------------------------------------------------------


def _entry(key: str, mb: float) -> BenchmarkEntry:
    n = int(mb * 2**20)
    s = BenchmarkSample(np.zeros((n // 3, 1, 3), np.uint8), None, "negative")
    return BenchmarkEntry(key, BenchmarkRequest(), [s])


def test_cache_bounds_lru_and_keys() -> None:
    c = BenchmarkCache(max_bytes=10 * 2**20, max_entries=3)
    for k in "abc":
        c.put(_entry(k, 1))
    c.get("a")  # a is now the most recently used
    assert c.put(_entry("d", 1)) == ["b"]  # entry bound: the least recently used goes
    assert [e.id for e in c.entries()] == ["c", "a", "d"]
    assert c.put(_entry("e", 8)) == ["c"]  # byte bound: 3 + 8 MB > 10 MB evicts the oldest
    assert c.total_bytes() <= 10 * 2**20 and [e.id for e in c.entries()] == ["a", "d", "e"]
    with pytest.raises(BenchmarkTooLarge):
        c.put(_entry("big", 11))
    assert c.peek("big") is None

    base = BenchmarkRequest(mode=BenchmarkMode.synthetic, num_samples=10, seed=1)
    k = benchmark_key(base)
    assert k == benchmark_key(base.model_copy(update={"force": True}))  # force is not content
    for change in ({"num_samples": 11}, {"seed": 2}, {"holdout_frac": 0.3}, {"mode": BenchmarkMode.pack3d}):
        assert benchmark_key(base.model_copy(update=change)) != k, change
    p3 = base.model_copy(update={"mode": BenchmarkMode.pack3d})
    assert benchmark_key(p3, "scene-a") != benchmark_key(p3, "scene-b")  # the scene is part of a 3D key
    assert benchmark_key(base, "scene-a") == benchmark_key(base, "scene-b")  # synthetic does not depend on it
    mz = base.model_copy(update={"mode": BenchmarkMode.maze})
    assert benchmark_key(mz, "s") != benchmark_key(mz.model_copy(update={"maze_sim_s": 30.0}), "s")


def test_synthetic_benchmark_build_and_cache(client: TestClient) -> None:
    body = {"mode": "synthetic", "num_samples": 10, "holdout_frac": 0.2, "seed": 3}
    r = client.post("/api/evolve/benchmarks", json=body).json()
    assert r["cached"] is False and r["job"]["kind"] == "evolve.benchmark" and r["job"]["executor"] == "thread"
    again = client.post("/api/evolve/benchmarks", json=body).json()  # identical request while it builds (or after)
    assert again["benchmark_id"] == r["benchmark_id"]
    assert wait_job(client, r["job"]["id"]) == "succeeded"
    info = client.get(f"/api/evolve/benchmarks/{r['benchmark_id']}").json()
    assert info["state"] == "ready" and info["n_samples"] == 10 and info["n_holdout"] == 2
    assert info["width"] == 320 and info["height"] == 240 and len(info["samples"]) == 10
    assert sum(info["labels"].values()) == 10 and info["bytes"] == 10 * 320 * 240 * 3
    hit = client.post("/api/evolve/benchmarks", json=body).json()
    assert hit == {"benchmark_id": r["benchmark_id"], "cached": True, "job": None}
    other = client.post("/api/evolve/benchmarks", json={**body, "seed": 4}).json()
    assert other["benchmark_id"] != r["benchmark_id"]
    forced = client.post("/api/evolve/benchmarks", json={**body, "force": True}).json()
    assert forced["cached"] is False and forced["benchmark_id"] == r["benchmark_id"]
    wait_job(client, forced["job"]["id"])
    wait_job(client, other["job"]["id"])
    lst = client.get("/api/evolve/benchmarks").json()
    assert {b["id"] for b in lst["benchmarks"]} >= {r["benchmark_id"], other["benchmark_id"]}
    assert lst["cache_bytes"] <= lst["cache_max_bytes"] and all(b["samples"] == [] for b in lst["benchmarks"])
    assert client.delete(f"/api/evolve/benchmarks/{other['benchmark_id']}").status_code == 200
    assert client.delete(f"/api/evolve/benchmarks/{other['benchmark_id']}").status_code == 404


def test_gl_benchmark_jobs_pack3d_and_maze(client: TestClient) -> None:
    sizes = []
    for mode, extra in (("pack3d", {}), ("maze", {"maze_sim_s": 5.0})):
        r = client.post("/api/evolve/benchmarks", json={"mode": mode, "num_samples": 4, "seed": 2, **extra}).json()
        assert r["job"]["executor"] == "gl" and r["job"]["resources"] == ["scene"]
        assert wait_job(client, r["job"]["id"], 120) == "succeeded", client.get(f"/api/jobs/{r['job']['id']}").json()
        info = client.get(f"/api/evolve/benchmarks/{r['benchmark_id']}").json()
        assert info["state"] == "ready" and info["n_samples"] >= 1 and info["n_holdout"] >= 1
        assert info["width"] == 640 and info["height"] == 480
        sizes.append(info["n_samples"])
        again = client.post("/api/evolve/benchmarks", json={"mode": mode, "num_samples": 4, "seed": 2, **extra}).json()
        assert again["cached"] is True
    assert client.get("/api/jobs").json()  # the engine kept serving while the GL jobs ran


def test_gl_benchmark_cancel_is_prompt(client: TestClient) -> None:
    r = client.post("/api/evolve/benchmarks", json={"mode": "maze", "maze_sim_s": 120.0}).json()
    jid = r["job"]["id"]
    assert wait_for(lambda: job_state(client, jid) == "running", 30)
    time.sleep(0.2)
    t0 = time.time()
    client.post(f"/api/jobs/{jid}/cancel")
    assert wait_job(client, jid, 10) == "cancelled" and time.time() - t0 < 3.0
    assert client.get(f"/api/evolve/benchmarks/{r['benchmark_id']}").status_code == 404  # nothing half-built is cached


# -- evolution ---------------------------------------------------------------------------------------------------------


def test_evolution_two_generations_detail_pareto_run_and_topic(client: TestClient) -> None:
    bench = build_synth(client)
    job = start(client, bench, max_generations=2)
    info = client.get(f"/api/jobs/{job}").json()
    assert info["kind"] == "evolve" and info["executor"] == "thread" and info["run_id"]
    assert wait_job(client, job) == "succeeded"
    d = detail(client, job)
    assert d["state"] == "finished" and d["generation"] == 2 and d["evals_total"] == 12 and d["n_samples"] == 10
    assert [h["generation"] for h in d["history"]] == [1, 2]
    assert d["pareto"], "the Pareto front is part of the detail payload"
    assert d["champion"]["id"] and d["champion"]["ops"] and d["partial"] is False
    assert len(d["population"]) == 6 and d["benchmark_id"] == bench
    for c in d["pareto"]:
        assert set(c["metrics"]) >= {"fitness", "train_f1", "val_f1", "mean_iou", "avg_ms", "active_nodes"}
        assert c["quality"] == pytest.approx(0.65 * c["metrics"]["train_f1"] + 0.35 * c["metrics"]["mean_iou"], abs=1e-3)
    # the same payload is what the job topic last published
    last = client.app.state.engine.jobs.detail(job)  # type: ignore[attr-defined]
    assert last["state"] == "finished" and last["pareto"] and last["generation"] == 2
    # run: metrics per generation + artifacts + summary
    run_id = info["run_id"]
    rec = client.get(f"/api/runs/{run_id}").json()
    assert rec["kind"] == "evolve" and rec["status"] == "succeeded" and rec["summary"]["generations"] == 2
    assert rec["config"]["population_size"] == 6 and rec["inputs"]["benchmark_id"] == bench
    rows = client.get(f"/api/runs/{run_id}/metrics").json()["metrics"]
    gens = [r for r in rows if r.get("event") == "generation"]
    assert [r["generation"] for r in gens] == [1, 2] and all("best_f1" in r and "pareto_size" in r for r in gens)
    run_dir = client.app.state.runs.run_dir(run_id)  # type: ignore[attr-defined]
    for f in ("champion.json", "pareto.json", "summary.json"):
        assert (run_dir / "artifacts" / f).is_file(), f
    champ = json.loads((run_dir / "artifacts" / "champion.json").read_text())
    assert champ["graph"]["nodes"] and champ["candidate"]["id"] == d["champion"]["id"]
    assert client.get("/api/evolve").json()["sessions"][0]["job_id"] == job
    # candidate detail with graph
    full = client.get(f"/api/evolve/{job}/candidates/champion").json()
    assert full["id"] == d["champion"]["id"] and full["graph"]["nodes"]
    assert client.get(f"/api/evolve/{job}/candidates/{full['id']}").json()["graph"] == full["graph"]
    assert client.get(f"/api/evolve/{job}/candidates/99999").status_code == 404
    assert client.get(f"/api/evolve/{job}/candidates/xyz").status_code == 422
    # random baseline backend works through the same path
    job2 = start(client, bench, backend="random_baseline", max_generations=1)
    assert wait_job(client, job2) == "succeeded" and detail(client, job2)["pareto"]


def test_seed_is_deterministic_for_the_first_generation(client: TestClient) -> None:
    """Gen 0 comes straight from the seeded RNG: same seed -> identical candidate graphs. (Later generations select on
    measured latency, so they are not bit-reproducible; the seed is passed to the backend regardless.)"""
    bench = build_synth(client)

    def gen0(seed: int, backend: str) -> tuple[list[dict], dict]:
        job = start(client, bench, max_generations=1, seed=seed, backend=backend, population_size=8)
        assert wait_job(client, job) == "succeeded"
        d = detail(client, job)
        ids = sorted(c["id"] for c in d["population"])
        graphs = [client.get(f"/api/evolve/{job}/candidates/{i}").json() for i in ids]
        return [g["graph"] for g in graphs], {g["id"]: (g["metrics"]["train_f1"], g["metrics"]["mean_iou"]) for g in graphs}

    for backend in ("cgp_nsga2", "random_baseline"):
        a, ma = gen0(7, backend)
        b, mb = gen0(7, backend)
        c, _ = gen0(8, backend)
        assert a == b and ma == mb, backend
        assert a != c, backend


def test_cancel_is_prompt_and_keeps_a_partial_result(client: TestClient, slow_eval: dict) -> None:
    bench = build_synth(client)
    # one worker, 0.15 s per candidate, 20 candidates: a generation takes ~3 s. Cancel must not wait for it.
    job = start(client, bench, population_size=20, max_generations=50, workers=1, elite_count=2)
    run_id = client.get(f"/api/jobs/{job}").json()["run_id"]
    assert wait_for(lambda: detail(client, job)["gen_done"] >= 3, 30)
    assert detail(client, job)["generation"] == 0  # nothing told yet: only the partial generation can give a result
    t0 = time.time()
    assert client.post(f"/api/jobs/{job}/cancel").status_code == 200
    assert wait_job(client, job, 10) == "cancelled"
    assert time.time() - t0 < 1.0, "cancel waited for more than the in-flight candidate"
    d = detail(client, job)
    assert d["state"] == "cancelled" and d["partial"] is True
    assert d["champion"] is not None and d["pareto"], "the evaluated candidates of the interrupted generation are kept"
    assert 1 <= d["evals_total"] < 20 and d["generation"] == 0
    full = client.get(f"/api/evolve/{job}/candidates/champion").json()
    assert full["graph"]["nodes"]
    rec = client.get(f"/api/runs/{run_id}").json()
    assert rec["status"] == "cancelled" and rec["summary"]["partial"] is True and rec["summary"]["champion"]
    assert (client.app.state.runs.run_dir(run_id) / "artifacts" / "champion.json").is_file()  # type: ignore[attr-defined]
    # a partial champion can still go to the Vision section
    assert client.post(f"/api/evolve/{job}/candidates/champion/to-vision", json={}).status_code == 200


def test_cancel_after_a_generation_keeps_told_generations(client: TestClient, slow_eval: dict) -> None:
    slow_eval["delay"] = 0.02
    bench = build_synth(client)
    job = start(client, bench, population_size=6, max_generations=500, workers=2)
    assert wait_for(lambda: detail(client, job)["generation"] >= 2, 30)
    t0 = time.time()
    client.post(f"/api/jobs/{job}/cancel")
    assert wait_job(client, job, 10) == "cancelled" and time.time() - t0 < 1.0
    d = detail(client, job)
    assert d["generation"] >= 2 and len(d["history"]) == d["generation"] and d["champion"] and d["pareto"]


def test_stop_ends_succeeded_with_partial_state(client: TestClient, slow_eval: dict) -> None:
    bench = build_synth(client)
    job = start(client, bench, population_size=20, max_generations=50, workers=1)
    assert wait_for(lambda: detail(client, job)["gen_done"] >= 2, 30)
    r = client.post(f"/api/evolve/{job}/stop")
    assert r.status_code == 200 and r.json()["state"] in ("stopping", "stopped")
    assert wait_job(client, job, 10) == "succeeded"
    d = detail(client, job)
    assert d["state"] == "stopped" and d["champion"] is not None and d["partial"] is True
    assert client.post(f"/api/evolve/{job}/stop").status_code == 409  # already ended
    assert client.post(f"/api/evolve/{job}/pause").status_code == 409


def test_pause_resume_burst_and_single_run(client: TestClient, slow_eval: dict) -> None:
    bench = build_synth(client)
    job = start(client, bench, population_size=12, max_generations=50, workers=1)
    assert client.post("/api/evolve", json={"config": {}, "benchmark_id": bench}).status_code == 409  # one at a time
    assert wait_for(lambda: detail(client, job)["gen_done"] >= 2, 30)
    assert client.post(f"/api/evolve/{job}/burst", json={"multiplier": 3, "generations": 2}).status_code == 200
    assert client.post(f"/api/evolve/{job}/burst", json={"multiplier": 0.1}).status_code == 422
    assert client.post(f"/api/evolve/{job}/pause").status_code == 200
    assert wait_for(lambda: detail(client, job)["state"] == "paused", 10)
    done = detail(client, job)["gen_done"]
    time.sleep(0.6)
    assert client.app.state.engine.jobs.detail(job)["state"] == "paused"  # type: ignore[attr-defined]  # pushed to subscribers
    assert detail(client, job)["gen_done"] == done and detail(client, job)["state"] == "paused"  # nothing new started
    assert client.post(f"/api/evolve/{job}/resume").status_code == 200
    assert wait_for(lambda: detail(client, job)["state"] == "running" and detail(client, job)["gen_done"] > done, 10)
    # cancelling a paused run is just as prompt
    client.post(f"/api/evolve/{job}/pause")
    assert wait_for(lambda: detail(client, job)["state"] == "paused", 10)
    t0 = time.time()
    client.post(f"/api/jobs/{job}/cancel")
    assert wait_job(client, job, 10) == "cancelled" and time.time() - t0 < 1.0


def test_tab_lock_is_free_while_evolving_and_seed_tab_is_copied(client: TestClient, slow_eval: dict) -> None:
    tabs = client.app.state.vision  # type: ignore[attr-defined]
    tab_id = client.get("/api/vision/tabs").json()["active"]
    before = client.get(f"/api/vision/tabs/{tab_id}").json()
    bench = build_synth(client)
    r = client.post("/api/evolve", json={"config": {"population_size": 6, "max_generations": 30, "workers": 2, "elite_count": 2},
                                         "benchmark_id": bench, "seed_tab": tab_id})
    assert r.status_code == 200, r.text
    job = r.json()["id"]
    assert wait_for(lambda: detail(client, job)["gen_done"] >= 1, 30)
    for _ in range(5):  # the evolution never holds the tab lock
        assert tabs.lock.acquire(timeout=0.25)
        tabs.lock.release()
        time.sleep(0.05)
    client.post(f"/api/jobs/{job}/cancel")
    wait_job(client, job, 10)
    after = client.get(f"/api/vision/tabs/{tab_id}").json()
    assert after["graph"] == before["graph"] and after["rev"] == before["rev"]  # the seed tab was only read


# -- candidate actions ---------------------------------------------------------------------------------------------------


@pytest.fixture
def evolved(client: TestClient) -> str:
    bench = build_synth(client)
    job = start(client, bench, max_generations=2)
    assert wait_job(client, job) == "succeeded"
    return job


def tabs_of(c: TestClient) -> dict:
    return c.get("/api/vision/tabs").json()


def test_to_vision_creates_a_new_tab_by_default(client: TestClient, evolved: str) -> None:
    before = tabs_of(client)
    orig = client.get(f"/api/vision/tabs/{before['active']}").json()
    r = client.post(f"/api/evolve/{evolved}/candidates/champion/to-vision", json={})
    assert r.status_code == 200, r.text
    tab = r.json()
    after = tabs_of(client)
    assert len(after["tabs"]) == len(before["tabs"]) + 1 and tab["id"] not in [t["id"] for t in before["tabs"]]
    assert tab["name"].startswith("Evolved") and after["active"] == tab["id"]
    assert tab["source"]["kind"] == "sim.left"  # a live camera, not an often empty studio capture
    champ = client.get(f"/api/evolve/{evolved}/candidates/champion").json()
    assert len(tab["graph"]["nodes"]) == len(champ["graph"]["nodes"])
    assert {n["op"] for n in tab["graph"]["nodes"]} == {n["op"] for n in champ["graph"]["nodes"]}
    # the user's existing tab is untouched
    still = client.get(f"/api/vision/tabs/{orig['id']}").json()
    assert still["graph"] == orig["graph"] and still["rev"] == orig["rev"]
    named = client.post(f"/api/evolve/{evolved}/candidates/{champ['id']}/to-vision", json={"name": "My champ"}).json()
    assert named["name"] == "My champ"
    # new-tab mode refuses replace arguments instead of ignoring them
    assert client.post(f"/api/evolve/{evolved}/candidates/champion/to-vision",
                       json={"target_tab": orig["id"], "base_rev": orig["rev"]}).status_code == 422


def test_preview_of_an_evicted_candidate_is_not_retried(client: TestClient, evolved: str) -> None:
    from rcj_sim.server.evolve_service import _Preview

    svc = client.app.state.evolve  # type: ignore[attr-defined]
    pv = _Preview(cand=999_999, inflight=True)
    svc._render(svc.get(evolved), pv, None, 999_999, 0, (999_999, 0))
    assert pv.sent == (999_999, 0) and pv.inflight is False


def test_finished_sessions_cannot_pin_more_than_the_cache_bound() -> None:
    from types import SimpleNamespace

    from rcj_sim.server.evolve_service import EvolveService

    svc = EvolveService(SimpleNamespace(remove_stream=lambda _k: None), SimpleNamespace(finish_listeners=[]), lambda: None)  # type: ignore[arg-type]
    try:
        svc.cache.max_bytes = 3 * 2**20
        for key in ("a", "b", "c"):  # none of these packs is in the cache any more
            svc._sessions[key] = SimpleNamespace(job_id=key, bench=_entry(key, 2.0), terminal=lambda: True)  # type: ignore[assignment]
        svc._prune()
        assert list(svc._sessions) == ["c"]
    finally:
        svc.close()


def test_to_vision_replace_needs_explicit_target_and_base_rev(client: TestClient, evolved: str) -> None:
    tab = client.get(f"/api/vision/tabs/{tabs_of(client)['active']}").json()
    url = f"/api/evolve/{evolved}/candidates/champion/to-vision"

    def untouched() -> bool:
        now = client.get(f"/api/vision/tabs/{tab['id']}").json()
        return now["graph"] == tab["graph"] and now["rev"] == tab["rev"]

    assert client.post(url, json={"mode": "replace"}).status_code == 422
    assert client.post(url, json={"mode": "replace", "target_tab": tab["id"]}).status_code == 422
    assert client.post(url, json={"mode": "replace", "base_rev": tab["rev"]}).status_code == 422
    assert client.post(url, json={"mode": "replace", "target_tab": "t404", "base_rev": 1}).status_code == 404
    stale = client.post(url, json={"mode": "replace", "target_tab": tab["id"], "base_rev": tab["rev"] + 5})
    assert stale.status_code == 409 and untouched()
    ok = client.post(url, json={"mode": "replace", "target_tab": tab["id"], "base_rev": tab["rev"], "name": "Evo"})
    assert ok.status_code == 200, ok.text
    new = ok.json()
    champ = client.get(f"/api/evolve/{evolved}/candidates/champion").json()
    assert new["id"] == tab["id"] and new["rev"] > tab["rev"] and new["name"] == "Evo"
    assert {n["op"] for n in new["graph"]["nodes"]} == {n["op"] for n in champ["graph"]["nodes"]}
    assert len(tabs_of(client)["tabs"]) == 1  # replaced in place, no extra tab
    # the same stale revision again is now refused
    assert client.post(url, json={"mode": "replace", "target_tab": tab["id"], "base_rev": tab["rev"]}).status_code == 409


def test_to_vision_respects_max_tabs(client: TestClient, evolved: str) -> None:
    while len(tabs_of(client)["tabs"]) < MAX_TABS:
        assert client.post("/api/vision/tabs", json={}).status_code == 200
    r = client.post(f"/api/evolve/{evolved}/candidates/champion/to-vision", json={})
    assert r.status_code == 409 and str(MAX_TABS) in r.json()["detail"]
    assert len(tabs_of(client)["tabs"]) == MAX_TABS
    # replacing an existing tab still works at the limit
    t = tabs_of(client)["tabs"][0]
    assert client.post(f"/api/evolve/{evolved}/candidates/champion/to-vision",
                       json={"mode": "replace", "target_tab": t["id"], "base_rev": t["rev"]}).status_code == 200


def test_cpp_and_save_actions(client: TestClient, evolved: str) -> None:
    r = client.post(f"/api/evolve/{evolved}/candidates/champion/cpp")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"] and "cv::" in r.text
    url = f"/api/evolve/{evolved}/candidates/champion/save"
    s = client.post(url, json={"name": "evolved champ"})
    assert s.status_code == 200, s.text
    p = client.root / s.json()["path"]  # type: ignore[attr-defined]
    assert p.is_file() and p.parent == client.root / "assets" / "vision_pipelines" and json.loads(p.read_text())["nodes"]  # type: ignore[attr-defined]
    assert client.post(url, json={"name": "evolved champ"}).status_code == 409
    assert client.post(url, json={"name": "evolved champ", "overwrite": True}).status_code == 200
    esc = client.post(url, json={"name": "../../../escape"})
    assert esc.status_code == 200 and (client.root / esc.json()["path"]).parent == p.parent  # type: ignore[attr-defined]
    assert client.post(url, json={"name": "..."}).status_code == 422
    assert not (client.root.parent / "escape.json").exists()  # type: ignore[attr-defined]
    assert client.post(f"/api/evolve/{evolved}/candidates/99999/cpp").status_code == 404


# -- preview stream ------------------------------------------------------------------------------------------------------


def test_preview_stream_follows_selection(client: TestClient, evolved: str) -> None:
    st = client.get(f"/api/evolve/{evolved}/preview").json()
    key = st["stream"]
    assert key == f"evolve.preview:{evolved}" and st["cand"] is None and st["n_samples"] == 10
    ws = client.websocket_connect("/ws")
    p = WsProbe(ws.__enter__())
    try:
        p.send(t="stream.sub", key=key, w=640, h=480)
        fr = p.frame(15.0)
        assert fr is not None, "no preview frame"
        hdr, meta, payload = fr
        m = json.loads(meta)
        champ = client.get(f"/api/evolve/{evolved}/candidates/champion").json()
        assert m["job_id"] == evolved and m["cand"] == champ["id"] and m["sample"] == 0 and m["w"] == 320 and m["h"] == 240
        assert payload[:2] == b"\xff\xd8"
        p.send(t="stream.ack", sid=hdr.sid, seq=hdr.frame_seq)
        # select another sample and another candidate
        other = [c for c in client.get(f"/api/evolve/{evolved}").json()["population"] if c["id"] != champ["id"]][0]["id"]
        assert client.put(f"/api/evolve/{evolved}/preview", json={"cand": other, "sample": 3}).status_code == 200
        end = time.time() + 15
        got = None
        while time.time() < end:
            fr = p.frame(end - time.time())
            if fr is None:
                break
            p.send(t="stream.ack", sid=fr[0].sid, seq=fr[0].frame_seq)
            mm = json.loads(fr[1])
            if mm["sample"] == 3 and mm["cand"] == other:
                got = mm
                break
        assert got is not None and got["label"] and got["info"] and got["n_samples"] == 10
    finally:
        ws.__exit__(None, None, None)
    assert client.put(f"/api/evolve/{evolved}/preview", json={"sample": 10}).status_code == 422
    assert client.put(f"/api/evolve/{evolved}/preview", json={"cand": 99999}).status_code == 404
    assert client.put("/api/evolve/nope/preview", json={}).status_code == 404


def test_engine_stays_responsive_during_evolution(client: TestClient, engine: Engine) -> None:
    """Candidate evaluation is off the engine thread: engine commands keep a low latency while it runs."""
    bench = build_synth(client, num_samples=24)
    job = start(client, bench, population_size=16, max_generations=500, workers=2)
    assert wait_for(lambda: detail(client, job)["gen_done"] >= 2 or detail(client, job)["generation"] >= 1, 30)
    lat = []
    for _ in range(20):
        t0 = time.perf_counter()
        engine.call(lambda app: 1).result(5)
        lat.append(time.perf_counter() - t0)
        time.sleep(0.02)
    client.post(f"/api/jobs/{job}/cancel")
    wait_job(client, job, 10)
    assert float(np.percentile(lat, 95)) < 0.25, lat
