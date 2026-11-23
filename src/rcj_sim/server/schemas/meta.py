"""``GET /api/meta``."""

from __future__ import annotations

from pydantic import BaseModel


class GlInfo(BaseModel):
    backend: str
    renderer: str
    vendor: str
    version: str


class Meta(BaseModel):
    version: str
    git_sha: str
    gl: GlInfo
    gl_backend: str
    maze: str
    dev: bool = False  # server started with --dev (demo jobs available)
