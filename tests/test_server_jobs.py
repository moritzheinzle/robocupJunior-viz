"""Job manager tests: executors, cancel, failure, resource locks, GL budget, engine ticking, /ws `jobs` topic."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.jobs import JobContext, JobManager, JobSpec
from rcj_sim.server.jobs_demo import demo_gl, demo_process, demo_thread
from rcj_sim.server.topics import TopicBus
from test_server_streams import ws_session


def wait_for(pred, timeout: float = 5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture()
def mgr():
    m = JobManager(TopicBus())
    yield m
    m.close_gl()
    m.shutdown(2.0)


def fake_app():
    return SimpleNamespace(resources=SimpleNamespace(last_sim_sig="x", last_vp_sig="y"))


def pump_gl(m: JobManager, app, budget: float, until, timeout: float = 10.0) -> None:
    end = time.time() + timeout
    while not until() and time.time() < end:
        m.gl_tick(app, budget)


# -- thread executor --------------------------------------------------------------------------


def test_thread_progress_result_and_log(mgr: JobManager) -> None:
    info = mgr.submit(JobSpec(kind="demo.thread", title="t", params={"steps": 5, "step_ms": 5}), demo_thread)
    done = mgr.wait(info.id, 5)
    assert done.state == "succeeded" and done.progress == 1.0 and done.progress_text == "step 5/5"
    assert mgr.result(info.id) == {"steps": 5}
    assert mgr.get_ctx(info.id).log_since(0)[0]["line"] == "thread step 0"


def test_thread_cancel_within_1s(mgr: JobManager) -> None:
    info = mgr.submit(JobSpec(kind="demo.thread", title="t", params={"steps": 1000, "step_ms": 20}), demo_thread)
    assert wait_for(lambda: mgr.info(info.id).progress is not None)
    t0 = time.time()
    assert mgr.cancel(info.id)
    assert mgr.wait(info.id, 1.0).state == "cancelled"
    assert time.time() - t0 < 1.0
    assert not mgr.cancel(info.id)  # already finished


def test_thread_failure_captured(mgr: JobManager) -> None:
    info = mgr.submit(JobSpec(kind="demo.thread", title="t", params={"fail": True}), demo_thread)
    done = mgr.wait(info.id, 5)
    assert done.state == "failed" and "demo failure" in (done.error or "")
    assert "Traceback" in mgr.get_ctx(info.id).log_since(0)[-1]["line"]


# -- resource locks ---------------------------------------------------------------------------


def test_scene_lock_serialises_jobs(mgr: JobManager) -> None:
    spec = JobSpec(kind="x", title="a", params={"steps": 10, "step_ms": 20}, resources={"scene"})
    a = mgr.submit(spec, demo_thread)
    b = mgr.submit(spec.model_copy(update={"title": "b"}), demo_thread)
    assert mgr.info(a.id).state == "running" and mgr.info(b.id).state == "queued"
    ia = mgr.wait(a.id, 5)
    ib = mgr.wait(b.id, 5)
    assert ia.state == ib.state == "succeeded"
    assert ib.started_at >= ia.ended_at  # b only started once a released the scene
    with pytest.raises(ValueError):
        mgr.submit(JobSpec(kind="x", title="bad", resources={"nope"}), demo_thread)


def test_cancel_queued_job(mgr: JobManager) -> None:
    spec = JobSpec(kind="x", title="a", params={"steps": 1000, "step_ms": 10}, resources={"cm5"})
    a = mgr.submit(spec, demo_thread)
    b = mgr.submit(spec, demo_thread)
    assert mgr.cancel(b.id) and mgr.info(b.id).state == "cancelled" and mgr.info(b.id).started_at is None
    mgr.cancel(a.id)
    assert mgr.wait(a.id, 2).state == "cancelled"


# -- GL slice executor ------------------------------------------------------------------------


def test_gl_progress_round_robin_and_invalidate(mgr: JobManager) -> None:
    app = fake_app()
    spec = JobSpec(kind="demo.gl", title="g", params={"steps": 6, "step_ms": 1}, executor="gl")
    a, b = mgr.submit(spec, demo_gl), mgr.submit(spec, demo_gl)
    mgr.gl_tick(app, 0.0005)  # budget below one step: still exactly one step per tick, queue started
    assert mgr.gl_pending()
    pump_gl(mgr, app, 0.030, lambda: not mgr.gl_pending())
    assert mgr.info(a.id).state == mgr.info(b.id).state == "succeeded"
    assert mgr.result(a.id) == {"steps": 6}
    assert app.resources.last_sim_sig is None and app.resources.last_vp_sig is None


def test_gl_cancel_closes_generator(mgr: JobManager) -> None:
    closed = []

    def gen(ctx: JobContext, app):
        try:
            while True:
                yield
        finally:
            closed.append(True)

    app = fake_app()
    info = mgr.submit(JobSpec(kind="g", title="g", executor="gl"), gen)
    mgr.gl_tick(app, 0.005)
    mgr.cancel(info.id)
    mgr.gl_tick(app, 0.005)
    assert mgr.info(info.id).state == "cancelled" and closed == [True]


def test_gl_failure_captured(mgr: JobManager) -> None:
    def gen(ctx, app):
        yield
        raise ValueError("kaput")

    app = fake_app()
    info = mgr.submit(JobSpec(kind="g", title="g", executor="gl"), gen)
    pump_gl(mgr, app, 0.01, lambda: not mgr.gl_pending())
    done = mgr.info(info.id)
    assert done.state == "failed" and "kaput" in done.error


def test_gl_budget_respected(mgr: JobManager) -> None:
    app = fake_app()
    step_s = 0.003
    spec = JobSpec(kind="demo.gl", title="g", params={"steps": 60, "step_ms": step_s * 1000}, executor="gl")
    mgr.submit(spec, demo_gl)
    mgr.submit(spec, demo_gl)
    for budget in (0.008, 0.030):
        mgr.gl_tick_log.clear()
        for _ in range(5):
            mgr.gl_tick(app, budget)
        assert mgr.gl_tick_log
        worst_step = max(mgr.gl_slice_s)
        for b, elapsed, steps in mgr.gl_tick_log:
            assert steps >= 1
            assert elapsed <= b + worst_step + 0.002, (b, elapsed, steps)


# -- process executor -------------------------------------------------------------------------


def test_process_progress_and_result(mgr: JobManager) -> None:
    info = mgr.submit(
        JobSpec(kind="demo.process", title="p", params={"steps": 4, "step_ms": 10}, executor="process"), demo_process
    )
    done = mgr.wait(info.id, 30)
    assert done.state == "succeeded", done.error
    assert done.progress == 1.0 and done.progress_text == "step 4/4"
    assert mgr.result(info.id) == {"steps": 4}
    assert mgr.get_ctx(info.id).log_since(0)[0]["line"] == "process step 0"
    assert mgr.get_ctx(info.id).metrics[0]["step"] == 0


def test_process_failure_captured(mgr: JobManager) -> None:
    info = mgr.submit(JobSpec(kind="p", title="p", params={"fail": True}, executor="process"), demo_process)
    done = mgr.wait(info.id, 30)
    assert done.state == "failed" and "demo failure" in done.error
    assert "Traceback" in mgr.get_ctx(info.id).log_since(0)[-1]["line"]


def test_process_cooperative_cancel(mgr: JobManager) -> None:
    info = mgr.submit(
        JobSpec(kind="p", title="p", params={"steps": 1000, "step_ms": 20}, executor="process"), demo_process
    )
    assert wait_for(lambda: mgr.info(info.id).progress is not None, 30)
    t0 = time.time()
    mgr.cancel(info.id)
    assert mgr.wait(info.id, 5).state == "cancelled"
    assert time.time() - t0 < 2.0


def test_process_terminated_after_grace(mgr: JobManager) -> None:
    mgr.process_grace_s = 0.5
    info = mgr.submit(
        JobSpec(kind="p", title="p", params={"steps": 1000, "step_ms": 20, "stubborn": True}, executor="process"),
        demo_process,
    )
    assert wait_for(lambda: mgr.info(info.id).progress is not None, 30)
    t0 = time.time()
    mgr.cancel(info.id)
    assert mgr.wait(info.id, 5).state == "cancelled"
    assert 0.4 < time.time() - t0 < 3.0


# -- engine integration + REST + WS -----------------------------------------------------------


def test_engine_ticks_while_gl_job_runs(engine: Engine) -> None:
    # Each tick runs GL slices for up to GL_BUDGET_IDLE_S, so size the job to need many budgets of work
    # (40 x 5 ms = 200 ms fit in ~4 ticks once #113 raised the budget to 60 ms).
    spec = JobSpec(kind="demo.gl", title="g", params={"steps": 100, "step_ms": 5}, executor="gl")
    ticks0 = engine.tick_count
    t0 = time.time()
    info = engine.jobs.submit(spec, demo_gl)
    done = engine.jobs.wait(info.id, 10)
    elapsed = time.time() - t0
    assert done.state == "succeeded"
    assert engine.tick_count - ticks0 >= 5  # ~0.5 s of work / 60 ms budget = ~8 ticks
    assert elapsed < 2.0  # not throttled to the 0.1 s idle wait per step


def test_engine_gl_cancel(engine: Engine) -> None:
    spec = JobSpec(kind="demo.gl", title="g", params={"steps": 100000, "step_ms": 1}, executor="gl")
    info = engine.jobs.submit(spec, demo_gl)
    assert wait_for(lambda: engine.jobs.info(info.id).state == "running")
    engine.jobs.cancel(info.id)
    assert engine.jobs.wait(info.id, 1.0).state == "cancelled"


def test_rest_endpoints(engine: Engine) -> None:
    client = TestClient(create_app(engine, dev=True))
    assert client.post("/api/dev/jobs/nope").status_code == 404
    job = client.post("/api/dev/jobs/thread", json={"steps": 3, "step_ms": 5}).json()
    assert job["kind"] == "demo.thread"
    assert wait_for(lambda: client.get(f"/api/jobs/{job['id']}").json()["state"] == "succeeded")
    assert any(j["id"] == job["id"] for j in client.get("/api/jobs").json())
    assert client.get(f"/api/jobs/{job['id']}/log").json()["lines"]
    assert client.get("/api/jobs/zzz").status_code == 404
    slow = client.post("/api/dev/jobs/thread", json={"steps": 1000, "step_ms": 20}).json()
    assert client.post(f"/api/jobs/{slow['id']}/cancel").status_code == 200
    assert wait_for(lambda: client.get(f"/api/jobs/{slow['id']}").json()["state"] == "cancelled")
    # dev endpoint absent without --dev
    assert TestClient(create_app(engine)).post("/api/dev/jobs/thread").status_code in (404, 405)


def test_jobs_topic_over_ws(engine: Engine) -> None:
    old = engine.jobs.submit(JobSpec(kind="demo.thread", title="old", params={"steps": 1}), demo_thread)
    engine.jobs.wait(old.id, 5)
    with ws_session(engine) as ws:
        ws.send(t="sub", topic="jobs")
        snap = ws.text("topic")
        assert snap["name"] == "jobs" and snap["data"]["type"] == "snapshot"
        assert any(j["id"] == old.id for j in snap["data"]["jobs"])
        job = engine.jobs.submit(
            JobSpec(kind="demo.thread", title="new", params={"steps": 20, "step_ms": 10}), demo_thread
        )
        ws.send(t="sub", topic=f"job:{job.id}")
        ws.send(t="sub", topic=f"job.log:{job.id}")
        seen: list[dict] = []
        end = time.time() + 5
        while time.time() < end:
            m = ws.next(0.5, "txt")
            if m and m.get("t") == "topic" and m["name"] == "jobs" and m["data"]["job"]["id"] == job.id:
                seen.append(m["data"]["job"])
                if m["data"]["job"]["state"] == "succeeded":
                    break
        assert seen and seen[-1]["state"] == "succeeded"
        assert any(j["progress"] for j in seen[:-1]) or len(seen) >= 2
        names = {m["name"] for m in ws.texts if m.get("t") == "topic"}
        assert f"job:{job.id}" in names or f"job.log:{job.id}" in names
