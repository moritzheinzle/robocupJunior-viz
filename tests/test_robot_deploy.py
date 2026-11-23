"""Robot deploy center (chunk G2): step order, exact remote commands, failure/cancel, 409s, traversal, lineage, log
stream, engine ticking. ssh/scp are fake transports: no test ever contacts a host."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rcj_sim.hardware.cm5_transport import TAIL_LINES, run_streaming
from rcj_sim.hardware.robot_config import remote_path, scp_dest
from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.robot_deploy import graph_hash
from rcj_sim.vision.graph import VisionGraph

HOST, USER = "robot-secret-name", "secretuser"
TARGET = f"{USER}@{HOST}"
ONNX = b"onnx-bytes-v1"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def wait_for(cond, timeout: float = 8.0, step: float = 0.02):
    end = time.time() + timeout
    while time.time() < end:
        v = cond()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("condition not met in time")


class FakeRobot:
    """Records ssh/scp calls. ``fail_on(kind, text)`` -> exit code; ``block_on(kind, text)`` -> wait for cancel/release."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, list[str]]] = []  # (kind, target, cmd|dest, local file names)
        self.fail_on = lambda kind, text: 0
        self.block_on = lambda kind, text: False
        self.release = threading.Event()
        self.entered = threading.Event()
        self.scp_dirs: list[Path] = []

    def _do(self, kind, target, text, names, on_line, cancel):
        self.calls.append((kind, target, text, names))
        if on_line is not None:
            on_line(f"remote says {kind} ok")
        if self.block_on(kind, text):
            self.entered.set()
            while not self.release.is_set():
                if cancel is not None and cancel.is_set():
                    return subprocess.CompletedProcess([], -15, "", "")
                time.sleep(0.01)
        rc = self.fail_on(kind, text)
        return subprocess.CompletedProcess([], rc, "", "boom" if rc else "")

    def ssh(self, target, cmd, *, timeout, on_line=None, cancel=None):
        return self._do("ssh", target, cmd, [], on_line, cancel)

    def scp(self, target, paths, dest, *, timeout, on_line=None, cancel=None):
        self.scp_dirs.append(Path(paths[0]).parent)
        return self._do("scp", target, dest, [Path(p).name for p in paths], on_line, cancel)

    def seq(self) -> list[tuple[str, str, list[str]]]:
        return [(k, c, n) for k, _t, c, n in self.calls]


@pytest.fixture
def robot() -> FakeRobot:
    return FakeRobot()


@pytest.fixture
def env(engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, robot: FakeRobot):
    monkeypatch.setattr(engine, "root_dir", tmp_path)
    (tmp_path / "cm5").mkdir()
    (tmp_path / "cm5" / "rcj_vision_stream.cpp").write_text("// streamer\n")
    (tmp_path / "cm5" / "build_and_run.sh").write_text("#!/bin/sh\n")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "pi_libcamera_calib.py").write_text("# calib\n")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.onnx").write_bytes(ONNX)
    (tmp_path / "models" / "m.labels.json").write_text('{"classes": ["a"]}')
    app = create_app(engine, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs", robot_ssh=robot.ssh, robot_scp=robot.scp)
    with TestClient(app) as c:
        assert robot.calls == []  # starting the server never touches the robot
        assert c.patch("/api/settings", json={"robot": {"connection": {"host": HOST, "ssh_user": USER}}}).status_code == 200
        c.root = tmp_path  # type: ignore[attr-defined]
        c.robot = robot  # type: ignore[attr-defined]
        c.runs = app.state.runs  # type: ignore[attr-defined]
        yield c


def wait_job(c: TestClient, job_id: str, timeout: float = 10.0) -> dict:
    return wait_for(
        lambda: (j := c.get(f"/api/jobs/{job_id}").json())["state"] in ("succeeded", "failed", "cancelled") and j, timeout
    )


def deploy(c: TestClient, **body):
    return c.post("/api/robot/deploy", json=body)


def run_of(c: TestClient, job: dict) -> dict:
    return c.get(f"/api/runs/{job['run_id']}").json()


def tab_id(c: TestClient) -> str:
    return c.get("/api/vision/tabs").json()["active"]


def make_train_run(c: TestClient, data: bytes = ONNX) -> str:
    runs = c.runs
    h = runs.create("train", "t")
    h.add_artifact(data, "model.onnx")
    h.add_artifact(b'{"classes": ["a"]}', "labels.json")
    h.finish("succeeded", {})
    return h.id


Q = '"$HOME"/rcj-vision'
COMPILE = (
    f"cd {Q} && chmod +x build_and_run.sh && g++ -std=c++20 -O3 -march=native -pthread rcj_vision_stream.cpp "
    "$(pkg-config --cflags --libs opencv4) -o rcj_vision_stream"
)
MODEL_SEQ = [
    ("ssh", 'mkdir -p "$HOME"/rcj-calib/models', []),
    ("scp", "rcj-calib/models/", ["m.onnx", "m.labels.json"]),
]
VISION_SEQ = [
    ("ssh", f"mkdir -p {Q}", []),
    ("scp", "rcj-vision/", ["pipeline.hpp", "rcj_vision_stream.cpp", "build_and_run.sh"]),
    ("ssh", COMPILE, []),
]
CALIB_CMD = (
    'if [ -f "$HOME"/rcj-calib/calib_server.pid ]; then kill $(cat "$HOME"/rcj-calib/calib_server.pid) 2>/dev/null || true; fi; '
    "sleep 0.2; "
    'setsid python3 "$HOME"/rcj-calib/pi_libcamera_calib.py --serve --port 8766 --camera 0 --width 640 --height 480 --fps 15 '
    "--format yuv420 --cols 9 --rows 6 --square-mm 25.0 --model fisheye --board-dir \"$HOME\"/rcj-calib/calib_boards "
    '--out "$HOME"/rcj-calib/fisheye_calib.json > "$HOME"/rcj-calib/calib_server.log 2>&1 < /dev/null & '
    'echo $! > "$HOME"/rcj-calib/calib_server.pid; '
    'sleep 1; kill -0 $(cat "$HOME"/rcj-calib/calib_server.pid) 2>/dev/null || '
    '{ tail -n 20 "$HOME"/rcj-calib/calib_server.log; exit 1; }'
)
CALIB_SEQ = [
    ("ssh", 'mkdir -p "$HOME"/rcj-calib', []),
    ("scp", "rcj-calib/pi_libcamera_calib.py", ["pi_libcamera_calib.py"]),
    ("ssh", 'chmod +x "$HOME"/rcj-calib/pi_libcamera_calib.py', []),
    ("ssh", CALIB_CMD, []),
]


def test_quoting_helpers_use_home_not_tilde() -> None:
    assert remote_path("~/rcj-vision") == '"$HOME"/rcj-vision'
    assert scp_dest("~/rcj-vision") == "rcj-vision" and scp_dest("~") == "." and scp_dest("/opt/x/") == "/opt/x"


# -- step order and exact commands --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "targets,expected,ids",
    [
        (["model"], MODEL_SEQ, ["model.stage", "model.mkdir", "model.copy"]),
        (["vision"], VISION_SEQ, ["vision.export", "vision.mkdir", "vision.copy", "vision.compile"]),
        (["calib_server"], CALIB_SEQ, ["calib.mkdir", "calib.copy", "calib.chmod", "calib.start"]),
        (
            ["calib_server", "vision", "model"],  # request order is irrelevant: model, vision, calib_server
            MODEL_SEQ + VISION_SEQ + CALIB_SEQ,
            ["model.stage", "model.mkdir", "model.copy", "vision.export", "vision.mkdir", "vision.copy", "vision.compile",
             "calib.mkdir", "calib.copy", "calib.chmod", "calib.start"],
        ),
        (["vision", "model", "vision"], MODEL_SEQ + VISION_SEQ, None),
    ],
)
def test_step_order_and_exact_commands(env: TestClient, targets, expected, ids) -> None:
    r = deploy(env, targets=targets, model="models/m.onnx", tab=tab_id(env))
    assert r.status_code == 200, r.text
    job = wait_job(env, r.json()["id"])
    assert job["state"] == "succeeded", job
    assert env.robot.seq() == expected
    assert {t for _k, t, _c, _n in env.robot.calls} == {TARGET}  # host + user only from settings
    assert not any("'~" in c or c.startswith("~") for _k, c, _n in env.robot.seq())  # the old '~/dir' quoting bug
    run = run_of(env, job)
    assert run["kind"] == "deploy" and run["status"] == "succeeded"
    steps = run["summary"]["steps"]
    if ids is not None:
        assert [s["id"] for s in steps] == ids
    assert all(s["status"] == "ok" for s in steps)


def test_graph_models_are_copied_with_parent_dirs(env: TestClient) -> None:
    tid = tab_id(env)
    g = VisionGraph.from_dict(env.get(f"/api/vision/tabs/{tid}").json()["graph"])
    g.add_node("onnx_classifier").params["onnx_path"] = "models/m.onnx"
    assert env.put(f"/api/vision/tabs/{tid}/graph", json={"graph": g.to_dict()}).status_code == 200
    job = wait_job(env, deploy(env, targets=["vision"], tab=tid).json()["id"])
    assert job["state"] == "succeeded", job
    seq = env.robot.seq()
    assert seq[2:4] == [
        ("ssh", f"mkdir -p {Q}/models", []),
        ("scp", "rcj-vision/models/m.onnx", ["m.onnx"]),
    ]
    assert ("scp", "rcj-vision/models/m.labels.json", ["m.labels.json"]) in seq
    assert seq[-1] == ("ssh", COMPILE, [])


def test_generated_files_use_temp_dir_and_are_cleaned_up(env: TestClient) -> None:
    job = wait_job(env, deploy(env, targets=["model", "vision"], model="models/m.onnx", tab=tab_id(env)).json()["id"])
    assert job["state"] == "succeeded"
    assert not (env.root / "cm5" / "pipeline.hpp").exists()
    assert sorted(p.name for p in (env.root / "cm5").iterdir()) == ["build_and_run.sh", "rcj_vision_stream.cpp"]
    assert env.robot.scp_dirs and all(not d.exists() for d in env.robot.scp_dirs)  # staged copies are gone
    assert all(d.name != "cm5" for d in env.robot.scp_dirs[:2])


# -- failure and cancel -------------------------------------------------------------------------------------------


def test_midway_failure_stops_later_steps_and_names_the_step(env: TestClient) -> None:
    env.robot.fail_on = lambda kind, text: 1 if kind == "scp" and text == "rcj-vision/" else 0
    job = wait_job(env, deploy(env, targets=["model", "vision", "calib_server"], model="models/m.onnx", tab=tab_id(env)).json()["id"])
    assert job["state"] == "failed"
    assert "vision.copy" in job["error"] and "boom" in job["error"]
    assert len(env.robot.calls) == 4  # model mkdir+copy, vision mkdir+copy(failed); compile and calib never ran
    run = run_of(env, job)
    assert run["status"] == "failed"
    st = {s["id"]: s["status"] for s in run["summary"]["steps"]}
    assert st["model.copy"] == "ok" and st["vision.copy"] == "failed"
    assert st["vision.compile"] == "skipped" and st["calib.start"] == "skipped"
    # the failure also freed the SSH lock
    assert env.post("/api/robot/streamer/refresh").status_code == 200


def test_export_failure_when_streamer_sources_missing(env: TestClient) -> None:
    (env.root / "cm5" / "rcj_vision_stream.cpp").unlink()
    job = wait_job(env, deploy(env, targets=["vision"], tab=tab_id(env)).json()["id"])
    assert job["state"] == "failed" and "vision.export" in job["error"]
    assert env.robot.calls == []


def test_cancel_during_running_step_terminates_and_marks_cancelled(env: TestClient) -> None:
    env.robot.block_on = lambda kind, text: kind == "ssh" and text == COMPILE
    job = deploy(env, targets=["vision", "calib_server"], tab=tab_id(env)).json()
    assert env.robot.entered.wait(8)
    t0 = time.time()
    assert env.post(f"/api/jobs/{job['id']}/cancel").status_code == 200
    done = wait_job(env, job["id"], 3)
    assert done["state"] == "cancelled" and time.time() - t0 < 2
    run = run_of(env, job)
    assert run["status"] == "cancelled"
    st = {s["id"]: s["status"] for s in run["summary"]["steps"]}
    assert st["vision.compile"] == "cancelled" and st["calib.mkdir"] == "skipped"
    assert env.robot.seq()[-1][1] == COMPILE  # nothing ran after the cancelled step
    # lock released: a new deploy is accepted
    env.robot.block_on = lambda kind, text: False
    assert wait_job(env, deploy(env, targets=["calib_server"]).json()["id"])["state"] == "succeeded"


# -- 409 / validation ---------------------------------------------------------------------------------------------


def test_second_deploy_and_streamer_action_are_409_while_running(env: TestClient) -> None:
    env.robot.block_on = lambda kind, text: kind == "ssh"
    job = deploy(env, targets=["calib_server"]).json()
    assert env.robot.entered.wait(8)
    assert deploy(env, targets=["calib_server"]).status_code == 409
    assert env.post("/api/robot/streamer/start").status_code == 409
    assert env.get("/api/robot/status").json()["streamer"]["busy"] is True
    env.robot.release.set()
    assert wait_job(env, job["id"])["state"] == "succeeded"
    assert env.get("/api/robot/status").json()["streamer"]["busy"] is False


def test_deploy_is_409_while_a_streamer_action_holds_the_lock(env: TestClient) -> None:
    robot_service = env.app.state.robot
    robot_service.acquire_ssh()
    try:
        assert deploy(env, targets=["calib_server"]).status_code == 409
    finally:
        robot_service.release_ssh()
    assert env.robot.calls == []
    assert wait_job(env, deploy(env, targets=["calib_server"]).json()["id"])["state"] == "succeeded"


def test_deploy_without_host_is_409(env: TestClient) -> None:
    assert env.patch("/api/settings", json={"robot": {"connection": {"host": ""}}}).status_code == 200
    assert deploy(env, targets=["calib_server"]).status_code == 409
    assert env.robot.calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"targets": []},
        {"targets": ["firmware"]},
        {"targets": ["model"]},  # needs model
        {"targets": ["vision"]},  # needs tab
        {"targets": ["model"], "model": "../../etc/passwd"},
        {"targets": ["model"], "model": "models/../secret.onnx"},
        {"targets": ["model"], "model": "/etc/hosts.onnx"},
        {"targets": ["model"], "model": "models/m.txt"},
        {"targets": ["model"], "model": "run:../../etc"},
    ],
)
def test_bad_requests_are_rejected_without_touching_the_robot(env: TestClient, body) -> None:
    (env.root / "secret.onnx").write_bytes(b"x")
    r = deploy(env, **body)
    assert r.status_code in (404, 422), r.text
    assert env.robot.calls == []
    assert env.post("/api/robot/streamer/refresh").status_code == 200  # nothing left the lock held


def test_unknown_references_are_404(env: TestClient) -> None:
    assert deploy(env, targets=["model"], model="models/none.onnx").status_code == 404
    assert deploy(env, targets=["model"], model="run:nope").status_code == 404
    assert deploy(env, targets=["vision"], tab="t999").status_code == 404


def test_body_cannot_select_host_or_paths(env: TestClient) -> None:
    r = deploy(env, targets=["calib_server"], host="evil.example", ssh_user="x", vision_dir="/etc", local_path="/etc/passwd")
    assert r.status_code == 200
    wait_job(env, r.json()["id"])
    assert {t for _k, t, _c, _n in env.robot.calls} == {TARGET}
    assert all("/etc" not in c for _k, c, _n in env.robot.seq())


def test_graph_model_outside_models_root_is_rejected(env: TestClient) -> None:
    outside = env.root / "secret.onnx"
    outside.write_bytes(b"x")
    tid = tab_id(env)
    for bad in (str(outside), "models/../secret.onnx", "/etc/passwd"):
        g = VisionGraph.from_dict(env.get(f"/api/vision/tabs/{tid}").json()["graph"])
        g.add_node("onnx_classifier").params["onnx_path"] = bad
        assert env.put(f"/api/vision/tabs/{tid}/graph", json={"graph": g.to_dict()}).status_code == 200
        assert deploy(env, targets=["vision"], tab=tid).status_code == 422
    assert env.robot.calls == []


def _set_graph_model(c: TestClient, path: str) -> str:
    tid = tab_id(c)
    g = VisionGraph.from_dict(c.get(f"/api/vision/tabs/{tid}").json()["graph"])
    g.add_node("onnx_classifier").params["onnx_path"] = path
    assert c.put(f"/api/vision/tabs/{tid}/graph", json={"graph": g.to_dict()}).status_code == 200
    return tid


@pytest.mark.parametrize("path", ["models/gone.onnx", ""])
def test_graph_model_that_cannot_load_on_the_robot_is_rejected(env: TestClient, path: str) -> None:
    r = deploy(env, targets=["vision"], tab=_set_graph_model(env, path))
    assert r.status_code == 422
    assert env.robot.calls == []
    assert env.post("/api/robot/streamer/refresh").status_code == 200  # the lock was not left held


def test_absolute_graph_model_is_exported_with_its_robot_path(env: TestClient) -> None:
    tid = _set_graph_model(env, str(env.root / "models" / "m.onnx"))
    seen: dict[str, str] = {}
    real = env.robot.scp

    def scp(target, paths, dest, *, timeout, on_line=None, cancel=None):
        for p in paths:
            if Path(p).name == "pipeline.hpp":
                seen["hpp"] = Path(p).read_text()
        return real(target, paths, dest, timeout=timeout, on_line=on_line, cancel=cancel)

    env.app.state.robot._scp = scp  # type: ignore[attr-defined]
    job = wait_job(env, deploy(env, targets=["vision"], tab=tid).json()["id"])
    assert job["state"] == "succeeded", job
    assert 'readNetFromONNX("models/m.onnx")' in seen["hpp"]
    assert str(env.root) not in seen["hpp"]
    assert ("scp", "rcj-vision/models/m.onnx", ["m.onnx"]) in env.robot.seq()


# -- run record: lineage, sha, hash, no secrets -------------------------------------------------------------------


def test_run_records_lineage_sha_and_graph_hash(env: TestClient) -> None:
    rid = make_train_run(env)
    tid = tab_id(env)
    job = wait_job(env, deploy(env, targets=["model", "vision"], model=f"run:{rid}", tab=tid).json()["id"])
    assert job["state"] == "succeeded"
    run = run_of(env, job)
    assert run["parents"] == [rid]
    assert run["inputs"]["model"]["sha256"] == sha(ONNX) == run["summary"]["model_sha256"]
    tabs = env.app.state.deploy.tabs
    expected = graph_hash(tabs.get(tid).graph.to_dict())
    assert run["inputs"]["graph_hash"] == expected == run["summary"]["graph_hash"]
    assert run["config"] == {"targets": ["model", "vision"], "model": f"run:{rid}", "tab": tid}
    # run models get a stable robot-side name, labels.json becomes <name>.labels.json
    assert env.robot.calls[1][3] == [f"{rid}.onnx", f"{rid}.labels.json"]
    # lineage is visible through the runs API
    assert env.get("/api/runs", params={"kind": "deploy"}).json()


def test_models_dir_file_matching_a_train_run_gets_the_parent(env: TestClient) -> None:
    other = make_train_run(env, b"something else")
    rid = make_train_run(env)  # same bytes as models/m.onnx
    job = wait_job(env, deploy(env, targets=["model"], model="models/m.onnx").json()["id"])
    run = run_of(env, job)
    assert run["parents"] == [rid] and other not in run["parents"]
    assert env.robot.calls[1][3] == ["m.onnx", "m.labels.json"]


def test_model_without_train_run_has_no_parents_and_changed_file_fails(env: TestClient) -> None:
    job = wait_job(env, deploy(env, targets=["model"], model="models/m.onnx").json()["id"])
    assert run_of(env, job)["parents"] == []
    # file replaced between request and staging -> the sha check fails the staging step
    env.robot.block_on = lambda kind, text: False
    orig = env.app.state.deploy._make_job

    def swap(*a, **k):
        fn = orig(*a, **k)
        (env.root / "models" / "m.onnx").write_bytes(b"swapped")
        return fn

    env.app.state.deploy._make_job = swap
    job = wait_job(env, deploy(env, targets=["model"], model="models/m.onnx").json()["id"])
    assert job["state"] == "failed" and "model.stage" in job["error"]


def test_run_and_job_never_contain_host_or_user(env: TestClient) -> None:
    job = wait_job(env, deploy(env, targets=["model", "vision", "calib_server"], model="models/m.onnx", tab=tab_id(env)).json()["id"])
    assert job["state"] == "succeeded"
    blob = ""
    for p in (env.root / "runs").rglob("*"):
        if p.is_file():
            blob += p.read_text(errors="ignore")
    blob += json.dumps(job) + json.dumps(env.get(f"/api/jobs/{job['id']}/log").json())
    assert HOST not in blob and USER not in blob


# -- log stream and engine ---------------------------------------------------------------------------------------


def test_log_streams_remote_output_to_job_and_run(env: TestClient) -> None:
    job = wait_job(env, deploy(env, targets=["model"], model="models/m.onnx").json()["id"])
    lines = [e["line"] for e in env.get(f"/api/jobs/{job['id']}/log").json()["lines"]]
    assert "== model.mkdir: Create models directory" in lines
    assert lines.count("remote says ssh ok") == 1 and lines.count("remote says scp ok") == 1
    assert any(ln.startswith("$ ssh mkdir -p") for ln in lines)
    events = (env.root / "runs" / job["run_id"] / "events.log").read_text()
    assert "remote says scp ok" in events


def test_transport_without_streaming_keywords_still_works(engine: Engine, tmp_path: Path, monkeypatch) -> None:
    """A G1-style fake ``ssh(target, cmd, *, timeout)`` returning CompletedProcess: output is logged after the call."""
    monkeypatch.setattr(engine, "root_dir", tmp_path)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "pi_libcamera_calib.py").write_text("#\n")
    calls = []

    def ssh(target, cmd, *, timeout):
        calls.append(cmd)
        return subprocess.CompletedProcess([], 0, "line one\nline two\n", "")

    def scp(target, paths, dest, *, timeout):
        calls.append(dest)
        return subprocess.CompletedProcess([], 0, "", "")

    with TestClient(create_app(engine, runs_dir=tmp_path / "runs", robot_ssh=ssh, robot_scp=scp)) as c:
        c.patch("/api/settings", json={"robot": {"connection": {"host": HOST}}})
        job = wait_job(c, deploy(c, targets=["calib_server"]).json()["id"])
        assert job["state"] == "succeeded" and len(calls) == 4
        lines = [e["line"] for e in c.get(f"/api/jobs/{job['id']}/log").json()["lines"]]
        assert "line one" in lines and "line two" in lines


def test_engine_keeps_ticking_during_a_deploy(env: TestClient, engine: Engine) -> None:
    env.robot.block_on = lambda kind, text: kind == "ssh"
    job = deploy(env, targets=["calib_server"]).json()
    assert env.robot.entered.wait(8)
    engine.input.set_key("w", True)  # make the sim animate so the tick counter moves
    try:
        t0 = engine.tick_count
        wait_for(lambda: engine.tick_count >= t0 + 10, 5)  # ticks keep coming while the deploy blocks an io thread
        for i in range(10):
            t = time.time()
            assert engine.call(lambda app, i=i: i).result(2) == i
            assert time.time() - t < 1.0
    finally:
        engine.input.release_all()
    env.robot.release.set()
    assert wait_job(env, job["id"])["state"] == "succeeded"


# -- the real streaming runner (local subprocesses only) -----------------------------------------------------------


def test_run_streaming_delivers_lines_as_they_arrive() -> None:
    code = "import sys,time\nfor i in range(3):\n print('l%d' % i, flush=True); time.sleep(0.15)\nprint('err', file=sys.stderr)"
    seen: list[tuple[str, float]] = []
    t0 = time.time()
    res = run_streaming([sys.executable, "-c", code], timeout=10, on_line=lambda ln: seen.append((ln, time.time() - t0)))
    assert res.returncode == 0
    assert [s for s, _ in seen] == ["l0", "l1", "l2", "err"]
    assert seen[0][1] < seen[2][1] - 0.15  # first line arrived long before the process ended


def test_run_streaming_memory_is_bounded() -> None:
    code = "for i in range(50000): print('x'*5000)"
    count = 0

    def on_line(ln: str) -> None:
        nonlocal count
        count += 1
        assert len(ln) <= 2000

    res = run_streaming([sys.executable, "-c", code], timeout=30, on_line=on_line)
    assert count == 50000 and len(res.stdout.splitlines()) <= TAIL_LINES


def test_run_streaming_cancel_terminates_promptly() -> None:
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    t0 = time.time()
    res = run_streaming([sys.executable, "-c", "import time; print('up', flush=True); time.sleep(60)"], timeout=60, cancel=cancel)
    assert time.time() - t0 < 3 and res.returncode != 0


def test_run_streaming_timeout() -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        run_streaming([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.4)


def test_calib_server_start_uses_robot_calib_settings(env: TestClient) -> None:
    patch = {"robot": {"calib": {"camera": 1, "resolution": "1296x972", "fps": 30, "format": "mjpeg", "model": "pinhole"}}}
    assert env.patch("/api/settings", json=patch).status_code == 200
    job = wait_job(env, deploy(env, targets=["calib_server"]).json()["id"])
    assert job["state"] == "succeeded", job
    start = env.robot.seq()[-1][1]
    assert "--camera 1 --width 1296 --height 972 --fps 30 --format mjpeg " in start
    assert "--model pinhole " in start
    # invalid values never reach the command line
    for bad in ({"resolution": "800x600"}, {"format": "raw; rm -rf /"}, {"fps": 0}, {"camera": 9}, {"model": "x"}):
        assert env.patch("/api/settings", json={"robot": {"calib": bad}}).status_code == 422


def test_robot_calib_defaults_equal_the_old_constants(env: TestClient) -> None:
    c = env.get("/api/settings").json()["robot"]["calib"]
    assert c == {"camera": 0, "resolution": "640x480", "fps": 15, "format": "yuv420", "model": "fisheye", "detect_overlay": True}
