"""Shared session-scoped headless GLFW + ModernGL context for tests."""

from __future__ import annotations
from pathlib import Path

import glfw
import moderngl
import pytest


@pytest.fixture(scope="session")
def gl_ctx() -> moderngl.Context:
    assert glfw.init()
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    win = glfw.create_window(1280, 720, "pytest_gl_session", None, None)
    assert win is not None
    glfw.make_context_current(win)
    ctx = moderngl.create_context()
    ctx._pytest_win = win  # type: ignore[attr-defined]
    yield ctx
    glfw.terminate()


MAZE = Path(__file__).resolve().parents[1] / "assets" / "sample_maze.json"


@pytest.fixture(scope="module")
def engine():
    """A running server Engine (own EGL/GLFW context, independent of ``gl_ctx``); one per test module."""
    from rcj_sim.server.engine import Engine

    eng = Engine(MAZE, gl="auto")
    try:
        eng.start(timeout=120)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no GL backend (EGL or GLFW) usable for the engine: {exc}")
    yield eng
    eng.stop()


def pytest_collection_modifyitems(config, items):  # noqa: ANN001
    """Hosted CI renders with llvmpipe on CPUs: tests asserting GPU-class timing cannot hold there."""
    import os

    if os.environ.get("RCJ_SOFTWARE_GL") != "1":
        return
    skip = pytest.mark.skip(reason="timing assertion needs a real GPU (RCJ_SOFTWARE_GL=1)")
    for item in items:
        if "gpu_timing" in item.keywords:
            item.add_marker(skip)
