"""Robot section (G1): status, link connect/disconnect, ``robot.telemetry`` topic, ``robot.vision``/``robot.calib``
streams and the streamer actions. HTTP goes to fake CM5s on 127.0.0.1, SSH to an injected fake: no real host."""

from __future__ import annotations

import subprocess
import threading
import time
from contextlib import contextmanager

import pytest
from fake_cm5 import FakeCM5, SilentServer, closed_port, make_board_jpeg
from fastapi.testclient import TestClient
from test_server_streams import WsProbe

from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine


class FakeSsh:
    def __init__(self, stdout: str = "777\n", returncode: int = 0) -> None:
        self.calls: list[tuple[str, str]] = []
        self.stdout, self.returncode = stdout, returncode

    def __call__(self, target: str, cmd: str, *, timeout: float = 0.0):
        self.calls.append((target, cmd))
        return subprocess.CompletedProcess([], self.returncode, self.stdout, "")


def wait_for(cond, timeout: float = 6.0, step: float = 0.03):
    end = time.time() + timeout
    while time.time() < end:
        v = cond()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("condition not met in time")


def topic(p: WsProbe, name: str, pred=lambda d: True, timeout: float = 6.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        m = p.next(end - time.time(), "txt")
        if m and m.get("t") == "topic" and m["name"] == name and pred(m["data"]):
            return m["data"]
    raise AssertionError(f"no topic {name!r} matching")


def robot_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("robot-link-") and t.is_alive()]


def configure(client: TestClient, vision: int, calib: int, host: str = "127.0.0.1") -> None:
    r = client.patch(
        "/api/settings",
        json={"robot": {"connection": {"host": host, "vision_port": vision, "calib_port": calib}}},
    )
    assert r.status_code == 200, r.text


@pytest.fixture
def ssh() -> FakeSsh:
    return FakeSsh()


@pytest.fixture
def client(engine: Engine, ssh: FakeSsh, tmp_path):
    with TestClient(create_app(engine, state_dir=tmp_path / "state", robot_ssh=ssh)) as c:
        yield c
    assert robot_threads() == []  # app shutdown stops every poller


@contextmanager
def ws(client: TestClient):
    with client.websocket_connect("/ws") as sock:
        yield WsProbe(sock)


# -- defaults: nothing connects by itself -------------------------------------------------------------------------


def test_fresh_server_is_unconfigured_and_never_connects(client: TestClient, ssh: FakeSsh) -> None:
    s = client.get("/api/robot/status").json()
    assert s["configured"] is False and s["host"] == ""
    for ep in ("vision", "calib"):
        assert s[ep]["state"] == "disconnected" and s[ep]["polling"] is False and s[ep]["telemetry"] is None
    assert client.post("/api/robot/link/connect", json={"endpoint": "vision"}).status_code == 409
    for path in ("start", "stop", "refresh"):
        assert client.post(f"/api/robot/streamer/{path}").status_code == 409
    assert ssh.calls == [] and robot_threads() == []


def test_setting_a_host_alone_does_not_connect(client: TestClient) -> None:
    with FakeCM5() as cm5:
        configure(client, cm5.port, cm5.port)
        time.sleep(0.4)
        s = client.get("/api/robot/status").json()
        assert s["configured"] and s["vision"]["state"] == "disconnected" and not s["vision"]["polling"]
        assert cm5.counts == {} and robot_threads() == []


def test_invalid_host_rejected_422(client: TestClient) -> None:
    for bad in ("-oProxyCommand=x", "a b", "x;y"):
        r = client.patch("/api/settings", json={"robot": {"connection": {"host": bad}}})
        assert r.status_code == 422
    assert client.get("/api/robot/status").json()["host"] == ""


# -- telemetry + frames over WS -----------------------------------------------------------------------------------


def test_telemetry_topic_and_vision_frames_over_ws(client: TestClient) -> None:
    with FakeCM5() as cm5:
        configure(client, cm5.port, closed_port())
        with ws(client) as p:
            p.send(t="sub", topic="robot.telemetry")
            first = topic(p, "robot.telemetry")  # provider value on subscribe: honest, disconnected
            assert first["vision"]["state"] == "disconnected"
            assert client.post("/api/robot/link/connect", json={"endpoint": "vision"}).status_code == 200
            live = topic(p, "robot.telemetry", lambda d: d["vision"]["state"] == "connected" and d["vision"]["telemetry"])
            assert live["vision"]["telemetry"]["cnn"] == "H" and live["vision"]["telemetry"]["proc_ms"] == 3.5
            assert live["vision"]["last_seen_ms"] and live["vision"]["last_error"] == ""
            assert live["calib"]["state"] == "disconnected"

            p.send(t="stream.sub", key="robot.vision", w=640, h=480)
            sid = p.text("stream.ok")["sid"]
            hdr, meta, payload = p.frame(6.0)
            assert hdr.sid == sid and hdr.codec == 1
            assert payload == cm5.jpeg  # passthrough: the robot's bytes, not re-encoded
            assert (hdr.width, hdr.height) == (160, 120)
            import json as _json

            m = _json.loads(meta)
            assert m["endpoint"] == "vision" and m["seq"] >= 1
            p.send(t="stream.ack", sid=sid, seq=hdr.frame_seq)
            assert p.frame(6.0) is not None  # keeps streaming while credits return
            assert client.get("/api/robot/status").json()["vision"]["frames"] >= 2


def test_calib_stream_has_corner_meta(client: TestClient) -> None:
    with FakeCM5(jpeg=make_board_jpeg(9, 6)) as cm5:
        configure(client, closed_port(), cm5.port)
        client.post("/api/robot/link/connect", json={"endpoint": "calib"})
        with ws(client) as p:
            p.send(t="stream.sub", key="robot.calib", w=640, h=480)
            p.text("stream.ok")
            hdr, meta, payload = p.frame(8.0)
            import json as _json

            m = _json.loads(meta)
            assert payload == cm5.jpeg and m["endpoint"] == "calib" and m["found"] is True and len(m["corners"]) == 54
        s = client.get("/api/robot/status").json()["calib"]
        assert s["state"] == "connected" and s["telemetry"]["cpu_temp_c"] == 51.5


def test_frames_are_only_fetched_while_subscribed(client: TestClient) -> None:
    with FakeCM5() as cm5:
        configure(client, cm5.port, closed_port())
        client.post("/api/robot/link/connect", json={"endpoint": "vision"})
        wait_for(lambda: client.get("/api/robot/status").json()["vision"]["state"] == "connected")
        time.sleep(0.5)
        assert cm5.count("/frame.jpg") == 0 and cm5.count("/result.json") > 0  # telemetry yes, frames no
        with ws(client) as p:
            p.send(t="stream.sub", key="robot.vision", w=320, h=240)
            sid = p.text("stream.ok")["sid"]
            assert p.frame(6.0) is not None
            p.send(t="stream.unsub", sid=sid)
        time.sleep(0.3)
        n = cm5.count("/frame.jpg")
        time.sleep(0.5)
        assert cm5.count("/frame.jpg") == n  # nobody subscribed any more


# -- unreachable / shutdown ---------------------------------------------------------------------------------------


def test_unreachable_robot_reports_disconnected_and_engine_keeps_ticking(engine: Engine, client: TestClient) -> None:
    silent = SilentServer()  # accepts and never answers: the worst case for a blocking implementation
    try:
        configure(client, closed_port(), silent.port)
        t0 = time.monotonic()
        assert client.post("/api/robot/link/connect", json={"endpoint": "vision"}).status_code == 200
        assert client.post("/api/robot/link/connect", json={"endpoint": "calib"}).status_code == 200
        assert time.monotonic() - t0 < 1.0
        before = engine.tick_count
        engine.input.set_key("w", True)  # animate so the engine loop ticks
        try:
            t1 = time.monotonic()
            for _ in range(10):
                engine.call(lambda a: a.robot.x).result(timeout=1.0)  # never blocked by the pollers
            assert time.monotonic() - t1 < 2.0
            time.sleep(0.3)
        finally:
            engine.input.set_key("w", False)
        assert engine.tick_count > before
        for ep in ("vision", "calib"):
            s = wait_for(lambda ep=ep: (d := client.get("/api/robot/status").json()[ep])["failures"] >= 1 and d)
            assert s["state"] == "disconnected" and s["polling"] and s["last_error"] and s["telemetry"] is None
    finally:
        silent.stop()


def test_disconnect_stops_pollers(client: TestClient) -> None:
    with FakeCM5() as cm5:
        configure(client, cm5.port, cm5.port)
        for ep in ("vision", "calib"):
            client.post("/api/robot/link/connect", json={"endpoint": ep})
        wait_for(lambda: all(client.get("/api/robot/status").json()[e]["state"] == "connected" for e in ("vision", "calib")))
        assert len(robot_threads()) == 2
        for ep in ("vision", "calib"):
            s = client.post("/api/robot/link/disconnect", json={"endpoint": ep}).json()
            assert s[ep]["state"] == "disconnected" and s[ep]["polling"] is False
        assert robot_threads() == []
        n = cm5.count("/result.json") + cm5.count("/status")
        time.sleep(0.4)
        assert cm5.count("/result.json") + cm5.count("/status") == n


def test_host_change_while_connected_retargets(client: TestClient) -> None:
    with FakeCM5() as a:
        configure(client, a.port, a.port)
        client.post("/api/robot/link/connect", json={"endpoint": "vision"})
        wait_for(lambda: client.get("/api/robot/status").json()["vision"]["state"] == "connected")
        dead = closed_port()
        client.patch("/api/settings", json={"robot": {"connection": {"vision_port": dead}}})
        s = wait_for(lambda: (d := client.get("/api/robot/status").json()["vision"])["port"] == dead and d["failures"] >= 1 and d)
        assert s["state"] == "disconnected" and s["telemetry"] is None and s["last_seen_ms"] is None


# -- streamer actions ---------------------------------------------------------------------------------------------


def test_streamer_actions_use_configured_host_only(client: TestClient, ssh: FakeSsh) -> None:
    configure(client, 18090, 18766, host="127.0.0.1")
    client.patch("/api/settings", json={"robot": {"connection": {"ssh_user": "pi"}, "streamer": {"mode": "image", "fps": 20}}})
    # a body naming another host must change nothing (the endpoint takes no host at all)
    r = client.post("/api/robot/streamer/start", json={"host": "evil.example.com", "ssh_host": "evil.example.com"})
    assert r.status_code == 200 and r.json()["ok"] and r.json()["running"] is True
    r = client.post("/api/robot/streamer/stop", json={"host": "evil.example.com"})
    assert r.json()["running"] is False
    r = client.post("/api/robot/streamer/refresh?host=evil.example.com")
    assert r.status_code == 200
    assert [t for t, _c in ssh.calls] == ["pi@127.0.0.1"] * 3
    start_cmd = ssh.calls[0][1]
    assert "--mode image" in start_cmd and "--port 18090" in start_cmd and "--fps 20" in start_cmd
    assert all("evil" not in c and "127.0.0.1" not in c for _t, c in ssh.calls)
    st = client.get("/api/robot/status").json()["streamer"]
    assert st["busy"] is False and st["message"]


def test_streamer_failures_are_reported(client: TestClient, ssh: FakeSsh) -> None:
    configure(client, 1, 2)
    ssh.stdout = "boom"
    r = client.post("/api/robot/streamer/start").json()
    assert r["ok"] is False and r["running"] is False and "boom" in r["message"]

    def timeout(*_a, **_k):
        raise subprocess.TimeoutExpired("ssh", 1)

    client.app.state.robot._ssh = timeout  # type: ignore[attr-defined]
    r = client.post("/api/robot/streamer/stop").json()
    assert r["ok"] is False and "timed out" in r["message"]


def test_streamer_action_busy_is_409(client: TestClient, ssh: FakeSsh) -> None:
    configure(client, 1, 2)
    gate, entered = threading.Event(), threading.Event()

    def slow(target, cmd, *, timeout=0.0):
        entered.set()
        gate.wait(5.0)
        return subprocess.CompletedProcess([], 0, "9\n", "")

    client.app.state.robot._ssh = slow  # type: ignore[attr-defined]
    out: list = []
    t = threading.Thread(target=lambda: out.append(client.post("/api/robot/streamer/start")))
    t.start()
    assert entered.wait(5.0)
    assert client.get("/api/robot/status").json()["streamer"]["busy"] is True
    assert client.post("/api/robot/streamer/refresh").status_code == 409
    gate.set()
    t.join(5.0)
    assert out[0].status_code == 200


def test_mode_saves_setting_and_pushes_when_connected(client: TestClient) -> None:
    with FakeCM5() as cm5:
        configure(client, cm5.port, closed_port())
        r = client.post("/api/robot/streamer/mode", json={"mode": "json"})  # not connected: saved only
        assert r.status_code == 200 and "applies" in r.json()["message"] and cm5.counts.get("/config") is None
        assert client.get("/api/settings").json()["robot"]["streamer"]["mode"] == "json"
        client.post("/api/robot/link/connect", json={"endpoint": "vision"})
        wait_for(lambda: client.get("/api/robot/status").json()["vision"]["state"] == "connected")
        r = client.post("/api/robot/streamer/mode", json={"mode": "image"})
        assert r.json()["ok"] and cm5.last_config == "/config?mode=image"
        assert client.post("/api/robot/streamer/mode", json={"mode": "x; rm"}).status_code == 422
