"""Shared session-scoped headless GLFW + ModernGL context for tests."""

from __future__ import annotations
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
