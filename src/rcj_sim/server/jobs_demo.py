"""Demo jobs behind ``--dev`` (one per executor); module-level so the process job can be spawned."""

from __future__ import annotations

import time
from typing import Any

from .jobs import JobContext, JobSpec


def demo_gl(ctx: JobContext, app: Any):
    """Generator job: each ``yield`` is one slice (``step_ms`` of fake GL work)."""
    steps = int(ctx.params.get("steps", 100))
    step_s = float(ctx.params.get("step_ms", 2.0)) / 1000.0
    for i in range(steps):
        time.sleep(step_s)
        ctx.progress((i + 1) / steps, f"step {i + 1}/{steps}")
        if i % 25 == 0:
            ctx.log(f"gl step {i}")
            ctx.metric(step=i, value=i * 0.5)
        ctx.detail({"step": i})
        yield
    return {"steps": steps}


def demo_thread(ctx: JobContext) -> dict[str, Any]:
    steps = int(ctx.params.get("steps", 50))
    step_s = float(ctx.params.get("step_ms", 20.0)) / 1000.0
    if ctx.params.get("fail"):
        raise RuntimeError("demo failure")
    for i in range(steps):
        if ctx.cancelled.is_set():
            return {"cancelled_at": i}
        time.sleep(step_s)
        ctx.progress((i + 1) / steps, f"step {i + 1}/{steps}")
        if i % 10 == 0:
            ctx.log(f"thread step {i}")
            ctx.metric(step=i)
        ctx.detail({"step": i})
    return {"steps": steps}


def demo_process(params: dict[str, Any], emit, cancel_evt) -> dict[str, Any]:
    """Child-process job. ``stubborn`` ignores the cancel event (exercises the terminate fallback)."""
    steps = int(params.get("steps", 50))
    step_s = float(params.get("step_ms", 50.0)) / 1000.0
    if params.get("fail"):
        raise RuntimeError("demo failure")
    for i in range(steps):
        if cancel_evt.is_set() and not params.get("stubborn"):
            return {"cancelled_at": i}
        time.sleep(step_s)
        emit("progress", {"frac": (i + 1) / steps, "text": f"step {i + 1}/{steps}"})
        if i % 10 == 0:
            emit("log", {"line": f"process step {i}"})
            emit("metric", {"step": i})
        emit("detail", {"step": i})
    return {"steps": steps}


def demo_spec(kind: str, params: dict[str, Any] | None = None) -> tuple[JobSpec, Any]:
    fns = {"gl": demo_gl, "thread": demo_thread, "process": demo_process}
    if kind not in fns:
        raise KeyError(kind)
    spec = JobSpec(kind=f"demo.{kind}", title=f"Demo {kind} job", params=params or {}, executor=kind)  # type: ignore[arg-type]
    return spec, fns[kind]
