"""Live Run HTTP API under the web server (``rcj-sim-web --live-api``, #79)."""

from __future__ import annotations

import base64
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rcj_sim.core.live_api import LiveRunServer
from rcj_sim.server.app import create_app
from rcj_sim.server.cli import build_parser
from rcj_sim.server.live_api_service import DEFAULT_LIVE_API_PORT, LIVE_API_HOST


def wait_for(pred, timeout: float = 5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def http(method: str, url: str, body: bytes | None = None, ctype: str | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=body, method=method)
    if ctype:
        req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def png_bytes() -> bytes:
    ok, buf = cv2.imencode(".png", np.full((60, 80, 3), 90, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def script(base: str) -> list[tuple[int, dict]]:
    """The request script replayed against the bare LiveRunServer (what legacy desktop UI uses) and the web server."""
    b64 = json.dumps({"image_b64": base64.b64encode(png_bytes()).decode()}).encode()
    js = "application/json"
    return [
        http("GET", f"{base}/api/health"),
        http("GET", f"{base}/api/nope"),
        http("POST", f"{base}/api/run/pose", json.dumps({"x": 0.3, "z": 0.4, "yaw_deg": 10}).encode(), js),
        http("POST", f"{base}/api/run/pose", b"[1]", js),
        http("POST", f"{base}/api/run/pose", b"not json", js),
        http("POST", f"{base}/api/run/tiles", json.dumps({"tiles": [{"col": 1, "row": 2}]}).encode(), js),
        http("POST", f"{base}/api/run/tiles", json.dumps({"col": 3, "row": 4}).encode(), js),
        http("POST", f"{base}/api/run/tiles", json.dumps({"tiles": 5}).encode(), js),
        http("POST", f"{base}/api/run/cam/left", png_bytes(), "image/png"),
        http("POST", f"{base}/api/run/cam/right", b64, js),
        http("POST", f"{base}/api/run/cam/left", b"garbage", "image/png"),
        http("POST", f"{base}/api/run/other", b"{}", js),
        http("GET", f"{base}/api/health"),
    ]


@pytest.fixture()
def live_client(engine, tmp_path: Path):
    app = create_app(engine, state_dir=tmp_path / "s", runs_dir=tmp_path / "r", live_api=True, live_api_port=0)
    with TestClient(app) as c:
        c.svc = app.state.live_api_service  # type: ignore[attr-defined]
        yield c


def test_off_by_default_and_localhost_only(engine, tmp_path: Path) -> None:
    args = build_parser().parse_args([])
    assert args.live_api is False and args.live_api_port == DEFAULT_LIVE_API_PORT == 8765
    assert not hasattr(args, "live_api_host") and LIVE_API_HOST == "127.0.0.1"
    app = create_app(engine, state_dir=tmp_path / "s", runs_dir=tmp_path / "r")
    with TestClient(app) as c:
        assert c.get("/api/meta").status_code == 200
        assert app.state.live_api_service is None and engine.live_state is None


def test_routes_match_bare_server(live_client: TestClient) -> None:
    svc = live_client.svc
    assert svc.running and svc.server.host == "127.0.0.1"
    got = script(f"http://127.0.0.1:{svc.port}")
    bare = LiveRunServer(port=0)
    bare.start()
    try:
        want = script(f"http://127.0.0.1:{bare.port}")
    finally:
        bare.stop()
    assert got == want
    assert [c for c, _ in got] == [200, 404, 200, 400, 400, 200, 200, 400, 200, 200, 400, 404, 200]
    assert got[-1][1] == {"ok": True, "packets": 5, "tiles": 2, "has_left": True, "has_right": True}
    assert got[8][1] == {"ok": True, "shape": [60, 80, 3]}


def test_pose_applied_on_engine_thread(engine, live_client: TestClient) -> None:
    svc = live_client.svc
    threads: list[str] = []
    orig = svc.server.state.get_pose_copy

    def spy():
        threads.append(threading.current_thread().name)
        return orig()

    svc.server.state.get_pose_copy = spy  # the engine looks the bound method up per tick
    engine.call(lambda app: setattr(app.robot, "auto_explore", False)).result(5)
    body = json.dumps({"x": 0.55, "z": 0.65, "yaw_deg": 90}).encode()
    code, _ = http("POST", f"http://127.0.0.1:{svc.port}/api/run/pose", body, "application/json")
    assert code == 200
    assert wait_for(lambda: engine.call(lambda app: abs(app.robot.x - 0.55) < 1e-6).result(5))
    assert threads and set(threads) == {"engine"}
    z, yaw = engine.call(lambda app: (app.robot.z, app.robot.yaw_rad)).result(5)
    assert (z, yaw) == pytest.approx((0.65, np.pi / 2), abs=1e-3)


def test_port_conflict_reported_and_web_server_keeps_running(engine, tmp_path: Path, caplog) -> None:
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    try:
        port = blocker.getsockname()[1]
        app = create_app(engine, state_dir=tmp_path / "s", runs_dir=tmp_path / "r", live_api=True, live_api_port=port)
        with caplog.at_level("ERROR"), TestClient(app) as c:
            assert c.get("/api/meta").status_code == 200
            svc = app.state.live_api_service
            assert not svc.running and svc.error and str(port) in svc.error
            assert engine.live_state is None
        assert "could not bind" in caplog.text
    finally:
        blocker.close()


def test_stalled_client_does_not_block_engine_and_shutdown_is_clean(engine, tmp_path: Path) -> None:
    baseline = {t.ident for t in threading.enumerate()}
    app = create_app(engine, state_dir=tmp_path / "s", runs_dir=tmp_path / "r", live_api=True, live_api_port=0)
    stalled: list[socket.socket] = []
    with TestClient(app):
        port = app.state.live_api_service.port
        for _ in range(3):  # promise a body that never arrives
            s = socket.create_connection(("127.0.0.1", port))
            s.sendall(b"POST /api/run/pose HTTP/1.1\r\nHost: x\r\nContent-Length: 1000\r\n\r\n{")
            stalled.append(s)
        stalled.append(socket.create_connection(("127.0.0.1", port)))  # never sends anything
        time.sleep(0.2)
        t0 = time.perf_counter()
        for _ in range(20):
            assert engine.call(lambda app: 1).result(2) == 1
        assert time.perf_counter() - t0 < 1.5
        ticks = engine.tick_count
        engine.call(lambda app: setattr(app.robot, "auto_explore", False)).result(2)
        code, _ = http("POST", f"http://127.0.0.1:{port}/api/run/pose", b'{"x": 0.6, "z": 0.6}', "application/json")
        assert code == 200  # other clients are served while the stalled ones hang
        assert wait_for(lambda: engine.tick_count > ticks)
        t_stop = time.perf_counter()
    assert time.perf_counter() - t_stop < 1.5  # stalled sockets are aborted, not waited out
    for s in stalled:
        s.close()
    assert app.state.live_api_service.server.running is False and engine.live_state is None
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
    assert wait_for(lambda: {t.ident for t in threading.enumerate()} <= baseline, 3), [
        t.name for t in threading.enumerate() if t.ident not in baseline
    ]
