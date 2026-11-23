"""Robot power API (chunk G3): the two-step confirm-token flow. The ssh transport and the HTTP client are recording fakes,
so no test can reach a host or run a power command; the central assertions are that an invalid, reused, expired or
mismatched token NEVER reaches either transport."""

from __future__ import annotations

import logging
import subprocess
import threading
from pathlib import Path

import pytest
from fake_cm5 import FakeCM5
from fastapi.testclient import TestClient

from rcj_sim.server import robot_power
from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.robot_power import TOKEN_TTL_S, Binding, TokenGate

HOST, USER = "robot-secret-name", "secretuser"
TARGET = f"{USER}@{HOST}"


class FakeSsh:
    def __init__(self, returncode: int = 0, stderr: str = "") -> None:
        self.calls: list[tuple[str, str]] = []
        self.returncode, self.stderr = returncode, stderr

    def __call__(self, target: str, cmd: str, *, timeout: float = 0.0):
        self.calls.append((target, cmd))
        return subprocess.CompletedProcess([], self.returncode, "", self.stderr)


class FakeHttp:
    """Stands in for PersistentHttpClient: records post_json instead of sending anything."""

    def __init__(self) -> None:
        self.posts: list[tuple[str, int, str, dict]] = []
        self.fail = False

    def __call__(self) -> FakeHttp:  # the factory
        return self

    def post_json(self, host, port, path, payload, timeout=0.0):
        if self.fail:
            raise OSError("fake http down")
        self.posts.append((host, port, path, payload))
        return {"ok": True}

    def get_bytes(self, *a, **k):  # pragma: no cover - not used by power
        raise AssertionError("power never GETs")

    def close(self) -> None:
        pass


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def ssh() -> FakeSsh:
    return FakeSsh()


@pytest.fixture
def http() -> FakeHttp:
    return FakeHttp()


@pytest.fixture
def client(engine: Engine, ssh: FakeSsh, http: FakeHttp, tmp_path: Path):
    app = create_app(engine, state_dir=tmp_path / "state", robot_ssh=ssh, robot_http=http)
    with TestClient(app) as c:
        c.clock = Clock()  # type: ignore[attr-defined]
        app.state.power.gate.clock = c.clock
        c.power = app.state.power  # type: ignore[attr-defined]
        c.robot = app.state.robot  # type: ignore[attr-defined]
        yield c


def configure(c: TestClient, host: str = HOST, port: int = 8766) -> None:
    r = c.patch("/api/settings", json={"robot": {"connection": {"host": host, "ssh_user": USER, "calib_port": port}}})
    assert r.status_code == 200, r.text


def ask(c: TestClient, action: str = "reboot") -> str:
    r = c.post("/api/robot/power", json={"action": action})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "confirm_required" and body["host"] and body["via"] is None
    assert body["expires_in_s"] == TOKEN_TTL_S and len(body["token"]) >= 32
    return body["token"]


def go(c: TestClient, action: str, token: str):
    return c.post("/api/robot/power", json={"action": action, "confirm": token})


def untouched(ssh: FakeSsh, http: FakeHttp) -> None:
    assert ssh.calls == [] and http.posts == []


# -- no token, no transport ------------------------------------------------------------------------------------------


def test_without_host_nothing_is_issued_or_sent(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    assert client.post("/api/robot/power", json={"action": "reboot"}).status_code == 409
    assert go(client, "reboot", "x" * 43).status_code == 409
    untouched(ssh, http)


def test_first_call_only_issues_a_token(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    tokens = {ask(client) for _ in range(3)}
    assert len(tokens) == 3  # random per call
    untouched(ssh, http)


def test_actions_are_a_fixed_enum(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    for bad in ("poweroff", "halt", "reboot; rm -rf /", "", "REBOOT", None, 5):
        assert client.post("/api/robot/power", json={"action": bad}).status_code == 422
    assert client.post("/api/robot/power", json={"confirm": "abc"}).status_code == 422
    assert client.post("/api/robot/power", json={"action": "reboot", "confirm": "a" * 300}).status_code == 422
    untouched(ssh, http)


@pytest.mark.parametrize("bad", ["", "nope", "A" * 43, "x" * 255])
def test_invalid_token_never_reaches_transport(client: TestClient, ssh: FakeSsh, http: FakeHttp, bad: str) -> None:
    configure(client)
    real = ask(client)
    assert go(client, "reboot", bad).status_code == 403
    untouched(ssh, http)
    assert go(client, "reboot", real).status_code == 200  # the invalid attempt did not spend the real token
    assert len(ssh.calls) == 1


# -- the happy paths with the exact remote commands ------------------------------------------------------------------------


@pytest.mark.parametrize("action,cmd", [("reboot", "sudo -n reboot"), ("shutdown", "sudo -n poweroff")])
def test_second_call_executes_over_ssh_when_the_calib_link_is_down(
    client: TestClient, ssh: FakeSsh, http: FakeHttp, action: str, cmd: str
) -> None:
    configure(client)
    r = go(client, action, ask(client, action))
    assert r.status_code == 200, r.text
    assert r.json() == {
        "status": "done", "action": action, "host": HOST, "token": None, "expires_in_s": None, "via": "ssh",
        "message": f"Sent '{action}' via SSH ({cmd}).",
    }
    assert ssh.calls == [(TARGET, cmd)] and http.posts == []
    assert client.get("/api/robot/status").json()["streamer"]["busy"] is False  # the SSH lock was released


def test_executes_over_http_when_the_calib_link_is_connected(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    with FakeCM5() as cm5:
        configure(client, host="127.0.0.1", port=cm5.port)
        assert client.post("/api/robot/link/connect", json={"endpoint": "calib"}).status_code == 200
        import time

        end = time.time() + 6
        while time.time() < end and client.get("/api/robot/status").json()["calib"]["state"] != "connected":
            time.sleep(0.03)
        assert client.get("/api/robot/status").json()["calib"]["state"] == "connected"
        for action in ("restart_stream", "reboot"):
            token = client.post("/api/robot/power", json={"action": action}).json()["token"]
            r = go(client, action, token)
            assert r.status_code == 200 and r.json()["via"] == "http", r.text
        client.post("/api/robot/link/disconnect", json={"endpoint": "calib"})
        assert cm5.posts == []  # the real fake CM5 was not used for power: the injected client was
    assert http.posts == [
        ("127.0.0.1", cm5.port, "/system", {"action": "restart_stream"}),
        ("127.0.0.1", cm5.port, "/system", {"action": "reboot"}),
    ]
    assert ssh.calls == []


def test_http_failure_falls_back_to_ssh_for_reboot_but_not_restart(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    with FakeCM5() as cm5:
        configure(client, host="127.0.0.1", port=cm5.port)
        client.post("/api/robot/link/connect", json={"endpoint": "calib"})
        import time

        end = time.time() + 6
        while time.time() < end and client.get("/api/robot/status").json()["calib"]["state"] != "connected":
            time.sleep(0.03)
        http.fail = True
        r = go(client, "reboot", client.post("/api/robot/power", json={"action": "reboot"}).json()["token"])
        assert r.status_code == 200 and r.json()["via"] == "ssh"
        assert ssh.calls == [("secretuser@127.0.0.1", "sudo -n reboot")]
        r = go(client, "restart_stream", client.post("/api/robot/power", json={"action": "restart_stream"}).json()["token"])
        assert r.status_code == 502 and "calibration server" in r.json()["detail"]
        assert len(ssh.calls) == 1
        client.post("/api/robot/link/disconnect", json={"endpoint": "calib"})


def test_restart_stream_without_calib_link_is_502_and_sends_nothing(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    r = go(client, "restart_stream", ask(client, "restart_stream"))
    assert r.status_code == 502
    untouched(ssh, http)


def test_ssh_failure_is_reported_and_the_token_is_spent(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    ssh.returncode, ssh.stderr = 255, "Permission denied (publickey)."
    token = ask(client)
    r = go(client, "reboot", token)
    assert r.status_code == 502 and "exit 255" in r.json()["detail"] and "Permission denied" in r.json()["detail"]
    assert go(client, "reboot", token).status_code == 403
    assert len(ssh.calls) == 1


# -- single use, expiry, binding ---------------------------------------------------------------------------------------------


def test_token_is_single_use(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    token = ask(client)
    assert go(client, "reboot", token).status_code == 200
    n = len(ssh.calls)
    for _ in range(3):
        assert go(client, "reboot", token).status_code == 403
    assert len(ssh.calls) == n == 1


def test_token_expires_after_about_30_seconds(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    token = ask(client)
    client.clock.t += TOKEN_TTL_S + 0.5
    assert go(client, "reboot", token).status_code == 403
    untouched(ssh, http)
    assert go(client, "reboot", token).status_code == 403  # and it is gone
    assert client.power.gate.pending() == 0
    fresh = ask(client)
    client.clock.t += TOKEN_TTL_S - 1.0  # still valid just before the limit
    assert go(client, "reboot", fresh).status_code == 200


def test_token_for_another_action_is_rejected_and_burned(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    token = ask(client, "reboot")
    assert go(client, "shutdown", token).status_code == 403
    untouched(ssh, http)
    assert go(client, "reboot", token).status_code == 403  # a mismatch spends the token
    untouched(ssh, http)


def test_changed_host_user_or_port_invalidates_the_token(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    t1 = ask(client)
    configure(client, host="other-robot")
    assert client.power.gate.pending() == 0  # the settings change dropped it
    assert go(client, "reboot", t1).status_code == 403
    untouched(ssh, http)
    t2 = ask(client)
    assert client.patch("/api/settings", json={"robot": {"connection": {"calib_port": 9999}}}).status_code == 200
    assert go(client, "reboot", t2).status_code == 403
    t3 = ask(client)
    assert client.patch("/api/settings", json={"robot": {"connection": {"ssh_user": "someoneelse"}}}).status_code == 200
    assert go(client, "reboot", t3).status_code == 403
    untouched(ssh, http)


def test_binding_is_checked_even_if_the_listener_did_not_run(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    token = ask(client)
    client.power.gate.invalidate_all = lambda: None  # type: ignore[method-assign]  # simulate a missed invalidation
    configure(client, host="other-robot")
    assert go(client, "reboot", token).status_code == 403
    untouched(ssh, http)


def test_a_token_is_not_valid_unless_issued_by_this_server(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    ask(client)
    ask(client)
    assert go(client, "reboot", "A" * 43).status_code == 403
    untouched(ssh, http)


def test_busy_ssh_lock_gives_409_without_spending_the_token(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    configure(client)
    token = ask(client)
    client.robot.acquire_ssh()  # a deploy or streamer action holds the lock
    try:
        assert go(client, "reboot", token).status_code == 409
        untouched(ssh, http)
    finally:
        client.robot.release_ssh()
    assert go(client, "reboot", token).status_code == 200
    assert len(ssh.calls) == 1


def test_power_holds_the_ssh_lock_while_it_runs(client: TestClient, ssh: FakeSsh) -> None:
    configure(client)
    inside, release = threading.Event(), threading.Event()
    seen: dict[str, int] = {}

    def slow(target, cmd, *, timeout=0.0):
        inside.set()
        release.wait(5)
        return subprocess.CompletedProcess([], 0, "", "")

    client.robot._ssh = slow  # type: ignore[attr-defined]
    token = ask(client)
    t = threading.Thread(target=lambda: seen.update(code=go(client, "reboot", token).status_code))
    t.start()
    assert inside.wait(5)
    assert client.post("/api/robot/streamer/stop").status_code == 409  # cannot overlap a streamer action
    assert client.post("/api/robot/deploy", json={"targets": ["calib_server"]}).status_code == 409
    release.set()
    t.join(5)
    assert seen["code"] == 200


# -- hygiene ---------------------------------------------------------------------------------------------------------------


def test_tokens_are_compared_in_constant_time(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    configure(client)
    calls: list[tuple[bytes, bytes]] = []
    real = robot_power.hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(robot_power.hmac, "compare_digest", spy)
    first, second = ask(client), ask(client)
    go(client, "reboot", "wrong-token")
    assert len(calls) == 2 and all(b == b"wrong-token" for _a, b in calls)  # every pending token is compared, no early exit
    calls.clear()
    go(client, "reboot", first)
    assert len(calls) == 2  # also when the first one matches
    assert second  # silence unused


def test_tokens_are_never_logged(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    configure(client)
    with caplog.at_level(logging.DEBUG):
        ok_token = ask(client)
        assert go(client, "reboot", ok_token).status_code == 200
        bad = ask(client)
        assert go(client, "shutdown", bad).status_code == 403
        assert go(client, "shutdown", "attacker-guess-123").status_code == 403
    for t in (ok_token, bad, "attacker-guess-123"):
        assert t not in caplog.text
    assert any("power action reboot" in r.getMessage() for r in caplog.records)


def test_token_gate_unit_behaviour() -> None:
    clock = Clock()
    gate = TokenGate(clock, ttl_s=30.0)
    b = Binding("reboot", "h", "u", 1)
    t = gate.issue(b)
    gate.redeem(t, b)
    with pytest.raises(robot_power.PowerDenied):
        gate.redeem(t, b)
    for _ in range(40):  # a flood of unredeemed tokens stays bounded
        gate.issue(b)
    assert gate.pending() <= robot_power.MAX_PENDING
    clock.t += 31
    assert gate.pending() <= robot_power.MAX_PENDING  # pruned on the next issue/redeem
    gate.issue(b)
    assert gate.pending() == 1


def test_fresh_server_never_sends_anything(client: TestClient, ssh: FakeSsh, http: FakeHttp) -> None:
    assert client.get("/api/robot/status").status_code == 200
    untouched(ssh, http)
