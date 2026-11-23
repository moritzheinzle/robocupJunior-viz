"""CM5 / Raspberry Pi hardware transport, vision streamer hub, and calibration hub (no UI imports; ImGui panels live in ``ui/panels/robot_imgui.py``)."""

from __future__ import annotations

from .cm5_transport import (
    AsyncHostResolver,
    PersistentHttpClient,
    resolve_ssh_host,
    scp_files,
    ssh_run,
)
from .cm5_vision_hub import (
    CM5VisionState,
    RES_LABELS,
    RES_PRESETS,
    STREAM_MODES,
    STREAM_MODE_LABELS,
    deploy_and_compile_cm5_vision,
    push_cm5_vision_mode,
    refresh_remote_cm5_status,
    start_cm5_vision_polling,
    start_remote_cm5_vision,
    stop_cm5_vision_polling,
    stop_remote_cm5_vision,
)
from .pi_calib_hub import (
    PiCalibState,
    _http_json,
    calibrate_and_apply_pi,
    capture_pi_frame,
    clear_pi_frames,
    deploy_and_start_on_pi,
    push_pi_config,
    send_cm5_system_action,
    start_pi_stream_polling,
    stop_pi_stream_polling,
)

__all__ = [
    "AsyncHostResolver",
    "CM5VisionState",
    "PersistentHttpClient",
    "PiCalibState",
    "RES_LABELS",
    "RES_PRESETS",
    "STREAM_MODES",
    "STREAM_MODE_LABELS",
    "_http_json",
    "calibrate_and_apply_pi",
    "capture_pi_frame",
    "clear_pi_frames",
    "deploy_and_compile_cm5_vision",
    "deploy_and_start_on_pi",
    "push_cm5_vision_mode",
    "push_pi_config",
    "refresh_remote_cm5_status",
    "resolve_ssh_host",
    "scp_files",
    "send_cm5_system_action",
    "ssh_run",
    "start_cm5_vision_polling",
    "start_pi_stream_polling",
    "start_remote_cm5_vision",
    "stop_cm5_vision_polling",
    "stop_pi_stream_polling",
    "stop_remote_cm5_vision",
]
