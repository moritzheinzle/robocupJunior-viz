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


class BackendStats(BaseModel):
    """``GET /api/stats`` — live backend process, engine, render/encode pipeline, and job/run telemetry."""

    uptime_s: float
    cpu_pct: float
    cpu_count: int
    rss_mb: float
    threads: int
    pid: int
    python: str
    platform: str

    sim_fps: int
    sim_speed: float
    tick_count: int
    gl_backend: str
    gl_renderer: str

    render_ms: float
    resolve_ms: float
    readback_ms: float
    encode_ms: float
    encoded_kb: float
    encodes: int
    cache_hits: int
    turbojpeg: bool
    h264_encoder: str | None = None
    async_readback: bool
    subscribers: int

    jobs_active: int
    jobs_total: int
    runs_count: int
