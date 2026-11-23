"""The SPA fallback serves real files, answers client routes with index.html and never answers a missing asset with HTML."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rcj_sim.server.spa import register_spa


def _client(tmp_path: Path) -> TestClient:
    (tmp_path / "index.html").write_text("<html>app</html>", encoding="utf-8")
    (tmp_path / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    app = FastAPI()
    register_spa(app, tmp_path)
    return TestClient(app)


def test_existing_file_and_client_routes(tmp_path: Path) -> None:
    c = _client(tmp_path)
    assert c.get("/favicon.svg").headers["content-type"].startswith("image/svg")
    for route in ("/", "/runs", "/runs/2026-09-01T00-00-00_train_x", "/runs/model.v2"):
        r = c.get(route)
        assert r.status_code == 200 and r.text == "<html>app</html>", route


def test_missing_asset_is_404_not_html(tmp_path: Path) -> None:
    c = _client(tmp_path)
    for path in ("/favicon.ico", "/assets/missing.js", "/missing.png", "/x/y.css"):
        assert c.get(path).status_code == 404, path
    assert c.get("/api/anything").status_code == 404


def test_path_traversal_does_not_escape(tmp_path: Path) -> None:
    secret = tmp_path.parent / "secret.txt"
    secret.write_text("secret", encoding="utf-8")
    c = _client(tmp_path)
    r = c.get("/..%2fsecret.txt")
    assert "secret" not in r.text
