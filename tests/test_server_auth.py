"""Tests for ``--token`` / ``RCJ_TOKEN`` HTTP and WebSocket auth."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from rcj_sim.server.auth import SESSION_COOKIE, AuthGuard, register_auth


def _make_client(token: str | None) -> TestClient:
    app = FastAPI()
    guard = AuthGuard(token)
    register_auth(app, guard)

    @app.get("/api/protected")
    def protected() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/api/meta")
    def meta() -> dict[str, bool]:
        return {"meta": True}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        if not guard.is_ws_authorized(ws):
            await ws.close(code=4401)
            return
        await ws.accept()
        await ws.send_text("hello")
        await ws.close()

    return TestClient(app)


def test_auth_disabled_allows_all() -> None:
    client = _make_client(None)
    assert client.get("/api/auth/status").json() == {"required": False, "authenticated": True}
    assert client.get("/api/protected").status_code == 200
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_text() == "hello"


def test_auth_blocks_unauthenticated_api_and_ws() -> None:
    client = _make_client("secret-123")
    assert client.get("/api/auth/status").json() == {"required": True, "authenticated": False}
    assert client.get("/api/meta").status_code == 200
    assert client.get("/api/protected").status_code == 401

    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/ws"):
            pass
    assert exc.value.code == 4401


def test_login_cookie_unlocks_api_and_ws_and_logout_revokes() -> None:
    client = _make_client("secret-123")

    r = client.post("/api/auth/login", json={"token": "secret-123"})
    assert r.status_code == 200
    assert r.json() == {"required": True, "authenticated": True}
    assert SESSION_COOKIE in client.cookies

    assert client.get("/api/auth/status").json() == {"required": True, "authenticated": True}
    assert client.get("/api/protected").status_code == 200
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_text() == "hello"

    out = client.post("/api/auth/logout")
    assert out.status_code == 200
    assert out.json() == {"required": True, "authenticated": False}
    assert client.get("/api/protected").status_code == 401


def test_bearer_and_query_token_auth() -> None:
    client = _make_client("secret-123")
    assert client.get("/api/protected", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/protected", headers={"Authorization": "Bearer secret-123"}).status_code == 200

    with client.websocket_connect("/ws", headers={"Authorization": "Bearer secret-123"}) as ws:
        assert ws.receive_text() == "hello"
    with client.websocket_connect("/ws?token=secret-123") as ws:
        assert ws.receive_text() == "hello"


def test_login_rate_limit_after_five_failures() -> None:
    client = _make_client("secret-123")
    for _ in range(5):
        assert client.post("/api/auth/login", json={"token": "wrong"}).status_code == 401

    blocked = client.post("/api/auth/login", json={"token": "secret-123"})
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers
