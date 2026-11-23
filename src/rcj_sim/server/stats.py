"""Live backend runtime & pipeline statistics sampler (cross-platform, zero GL calls)."""

from __future__ import annotations

import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .arena_streams import STREAM_MAIN
from .h264_encoder import H264_ENCODER
from .schemas.meta import BackendStats
from .streams import HAVE_TURBOJPEG


def _rss_mb() -> float:
    """Best-effort resident set size in MiB across Linux, Windows, and macOS."""
    if sys.platform.startswith("linux"):
        try:
            pages = int(Path("/proc/self/statm").read_text(encoding="utf-8").split()[1])
            return round((pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0), 1)
        except OSError:
            pass
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _MemCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _MemCounters()
            pmc.cb = ctypes.sizeof(_MemCounters)
            proc = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
            if fn(proc, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1)
        except Exception:  # noqa: BLE001
            pass
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(rss / divisor, 1)
    except Exception:  # noqa: BLE001
        return 0.0


class StatsSampler:
    """Samples process CPU% and collects engine/stream/job metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start_wall = time.monotonic()
        self._last_wall = self._start_wall
        self._last_proc = time.process_time()
        self._cpu_pct = 0.0

    def sample(self, engine: Any, runs: Any) -> BackendStats:
        now = time.monotonic()
        proc = time.process_time()
        with self._lock:
            dt = now - self._last_wall
            if dt >= 0.1:
                d_proc = max(0.0, proc - self._last_proc)
                inst = (d_proc / dt) * 100.0
                self._cpu_pct = inst if self._last_wall == self._start_wall else (self._cpu_pct * 0.5 + inst * 0.5)
                self._last_wall = now
                self._last_proc = proc
            cpu_pct = round(self._cpu_pct, 1)
            uptime_s = round(now - self._start_wall, 1)

        jobs = engine.jobs.list()
        jobs_active = sum(1 for j in jobs if j.state in ("queued", "running"))
        arena = engine.arena
        hub = engine.hub

        return BackendStats(
            uptime_s=uptime_s,
            cpu_pct=cpu_pct,
            cpu_count=os.cpu_count() or 1,
            rss_mb=_rss_mb(),
            threads=threading.active_count(),
            pid=os.getpid(),
            python=platform.python_version(),
            platform=platform.system(),
            sim_fps=int(arena.fps()),
            sim_speed=float(engine.sim_speed),
            tick_count=int(engine.tick_count),
            gl_backend=str(engine.gl_info.backend or ""),
            gl_renderer=str(engine.gl_info.renderer or ""),
            render_ms=round(float(arena.render_ms.get(STREAM_MAIN, 0.0)), 2),
            resolve_ms=round(float(arena.resolve_ms.get(STREAM_MAIN, 0.0)), 2),
            readback_ms=round(float(arena.readback_ms.get(STREAM_MAIN, 0.0)), 2),
            encode_ms=round(float(hub.encode_ms), 2),
            encoded_kb=round(float(hub.encoded_bytes) / 1024.0, 1),
            encodes=int(hub.encodes),
            cache_hits=int(hub.cache_hits),
            turbojpeg=bool(HAVE_TURBOJPEG),
            h264_encoder=H264_ENCODER,
            async_readback=bool(arena.async_readback),
            subscribers=int(hub.subscriber_count()),
            jobs_active=jobs_active,
            jobs_total=len(jobs),
            runs_count=len(runs.list()),
        )
