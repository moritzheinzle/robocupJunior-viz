"""Backward-compatible re-export shim for rcj_sim.hardware.pi_calib_hub."""

from __future__ import annotations

from .hardware.pi_calib_hub import (
    PiCalibState,
    _http_json,
    calibrate_and_apply_pi,
    capture_pi_frame,
    clear_pi_frames,
    deploy_and_start_on_pi,
    push_pi_config,
    resolve_ssh_host,
    send_cm5_system_action,
    start_pi_stream_polling,
    stop_pi_stream_polling,
)

_DRAWS = {"draw_cm5_lens_calib_controls", "draw_cm5_tab"}


def __getattr__(name: str):  # ImGui draw functions moved to ui/panels/robot_imgui (lazy: keeps imgui out of imports)
    if name in _DRAWS:
        from .ui.panels import robot_imgui

        return getattr(robot_imgui, name)
    raise AttributeError(name)


__all__ = [
    "PiCalibState",
    "_http_json",
    "calibrate_and_apply_pi",
    "capture_pi_frame",
    "clear_pi_frames",
    "deploy_and_start_on_pi",
    "draw_cm5_lens_calib_controls",
    "draw_cm5_tab",
    "push_pi_config",
    "resolve_ssh_host",
    "send_cm5_system_action",
    "start_pi_stream_polling",
    "stop_pi_stream_polling",
]
