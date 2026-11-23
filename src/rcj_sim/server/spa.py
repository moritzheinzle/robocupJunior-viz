"""Serve the built web app (``web/dist``) with an SPA fallback to ``index.html``."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from .engine import ROOT_DIR

_PACKAGED = Path(__file__).resolve().parents[1] / "web_dist"  # force-included into the wheel
WEB_DIST = _PACKAGED if (_PACKAGED / "index.html").is_file() else ROOT_DIR / "web" / "dist"


def register_spa(app: FastAPI, dist: Path) -> None:
    """No-op when ``dist/index.html`` is missing. Registered last so API/WS routes win."""
    index = dist / "index.html"
    if not index.is_file():
        return
    root = dist.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        if path == "api" or path.startswith("api/") or path == "ws" or path.startswith("ws/"):
            raise HTTPException(404)
        target = (root / path).resolve()
        if path and target.is_file() and target.is_relative_to(root):
            return FileResponse(target)
        return FileResponse(index)
