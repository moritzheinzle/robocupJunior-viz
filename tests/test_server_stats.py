from __future__ import annotations

from fastapi.testclient import TestClient

from rcj_sim.server.app import create_app


def test_backend_stats_endpoint(engine) -> None:
    client = TestClient(create_app(engine))
    resp = client.get("/api/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert data["pid"] > 0
    assert data["threads"] >= 1
    assert data["cpu_count"] >= 1
    assert data["uptime_s"] >= 0.0
    assert data["cpu_pct"] >= 0.0
    assert data["rss_mb"] >= 0.0
    assert isinstance(data["turbojpeg"], bool)
    assert isinstance(data["async_readback"], bool)
    assert data["gl_backend"] in ("egl", "glfw")
