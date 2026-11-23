"""Backward-compatible re-export shim for rcj_sim.hardware.cm5_vision_hub."""

from __future__ import annotations

from .hardware.cm5_vision_hub import (
    CM5VisionState,
    RES_LABELS,
    RES_PRESETS,
    STREAM_MODES,
    STREAM_MODE_LABELS,
    _run_bg,
    deploy_and_compile_cm5_vision,
    push_cm5_vision_mode,
    refresh_remote_cm5_status,
    resolve_ssh_host,
    start_cm5_vision_polling,
    start_remote_cm5_vision,
    stop_cm5_vision_polling,
    stop_remote_cm5_vision,
)

_DRAWS = {"draw_cm5_vision_panel"}


def __getattr__(name: str):  # ImGui draw functions moved to ui/panels/robot_imgui (lazy: keeps imgui out of imports)
    if name in _DRAWS:
        from .ui.panels import robot_imgui

        return getattr(robot_imgui, name)
    raise AttributeError(name)


__all__ = [
    "CM5VisionState",
    "RES_LABELS",
    "RES_PRESETS",
    "STREAM_MODES",
    "STREAM_MODE_LABELS",
    "_run_bg",
    "deploy_and_compile_cm5_vision",
    "draw_cm5_vision_panel",
    "push_cm5_vision_mode",
    "refresh_remote_cm5_status",
    "resolve_ssh_host",
    "start_cm5_vision_polling",
    "start_remote_cm5_vision",
    "stop_cm5_vision_polling",
    "stop_remote_cm5_vision",
]
