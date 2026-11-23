"""Engine thread, InputState and /api/meta tests (own EGL/GLFW context, independent of ``gl_ctx``)."""

from __future__ import annotations

import subprocess
import sys
import time
import pytest
from fastapi.testclient import TestClient

from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine

from conftest import MAZE


def _pose(app):
    r = app.robot
    return (r.x, r.z, r.yaw_rad)


def test_call_round_trip_reads_pose(engine: Engine) -> None:
    x, z, yaw = engine.call(_pose).result(timeout=10)
    assert all(isinstance(v, float) for v in (x, z, yaw))
    assert engine.gl_info.renderer and engine.gl_info.backend in ("egl", "glfw")


def test_call_propagates_exceptions(engine: Engine) -> None:
    def boom(_app):
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        engine.call(boom).result(timeout=10)
    assert engine.call(_pose).result(timeout=10)  # engine survives


def test_input_drive_keys_move_robot(engine: Engine) -> None:
    engine.input.release_all()
    x0, z0, _ = engine.call(_pose).result(timeout=10)
    ticks0 = engine.tick_count
    engine.input.set_key("w", True)
    deadline = time.time() + 5
    while engine.tick_count < ticks0 + 10 and time.time() < deadline:
        time.sleep(0.02)
    engine.input.set_key("w", False)
    time.sleep(0.2)
    x1, z1, _ = engine.call(_pose).result(timeout=10)
    assert engine.tick_count >= ticks0 + 10
    assert (x1 - x0) ** 2 + (z1 - z0) ** 2 > 1e-6


def test_meta_endpoint(engine: Engine) -> None:
    client = TestClient(create_app(engine))
    data = client.get("/api/meta").json()
    assert data["version"]
    assert data["git_sha"]
    assert data["gl_backend"] == engine.gl_info.backend
    assert data["gl"]["renderer"] == engine.gl_info.renderer


def test_meta_reports_dev_flag(engine: Engine) -> None:
    assert TestClient(create_app(engine)).get("/api/meta").json()["dev"] is False
    assert TestClient(create_app(engine, dev=True)).get("/api/meta").json()["dev"] is True


def test_spa_fallback_serves_dist(engine: Engine, tmp_path) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html>INDEX")
    (tmp_path / "assets" / "a.js").write_text("console.log(1)")
    client = TestClient(create_app(engine, web_dist=tmp_path))
    assert "INDEX" in client.get("/arena").text
    assert "INDEX" in client.get("/").text
    assert client.get("/assets/a.js").text == "console.log(1)"
    assert client.get("/api/nope").status_code == 404
    assert client.get("/api/meta").json()["version"]
    # no dist: no fallback
    assert TestClient(create_app(engine, web_dist=tmp_path / "missing")).get("/arena").status_code == 404


def test_engine_stop_is_clean_and_rejects_calls() -> None:
    eng = Engine(MAZE, gl="auto")
    try:
        eng.start(timeout=120)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no GL backend usable: {exc}")
    eng.stop()
    assert not eng.running
    with pytest.raises(RuntimeError):
        eng.call(_pose).result(timeout=5)


def test_server_does_not_import_ui_toolkit() -> None:
    code = (
        "import sys; import rcj_sim.server, rcj_sim.server.engine, rcj_sim.server.app, rcj_sim.server.cli; "
        "assert not [m for m in sys.modules if m.split('.')[0] in ('tkinter', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'dearpygui', 'pygame')], 'server imported a UI toolkit'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
