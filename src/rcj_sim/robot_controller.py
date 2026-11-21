"""Backward-compatible re-export shim for rcj_sim.core.robot_controller."""

from .core.robot_controller import (  # noqa: F401
    FrontierBFSPolicy,
    NavigationPolicy,
    PIDSettings,
    ReplayFrame,
    RobotController,
    VictimSignalConfig,
    VictimSignalController,
    WallFollowPolicy,
    _WallSpatialGrid,
    _apply_pid_drive,
    _compute_corridor_alignment_error,
    _ray_aabb_2d,
    _step_turn_in_place,
    _wrap_angle,
)
