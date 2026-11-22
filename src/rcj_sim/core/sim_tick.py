"""Headless simulation tick: physics / replay stepping and the render-gating scene signature.

Shared by the ImGui main loop (``main.py``) and the web engine (``server/engine.py``).
No UI imports allowed here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .app_context import AppContext


def scene_signature(app: AppContext, wall_preset_idx: int, alu_preset_idx: int, floor_preset_idx: int) -> tuple:
    lighting = app.lighting
    fisheye = app.fisheye
    robot = app.robot
    lights_sig = tuple(
        (
            ol.enabled,
            round(ol.offset_x, 3),
            round(ol.offset_z, 3),
            round(ol.height, 3),
            round(ol.intensity, 2),
            round(ol.size, 3),
            round(ol.kelvin, 0),
        )
        for ol in lighting.overhead_lights
    )
    return (
        round(robot.x, 4),
        round(robot.y, 4),
        round(robot.z, 4),
        round(robot.yaw_rad, 4),
        round(robot.pitch_rad, 4),
        len(app.renderer.static_items),
        len(app.renderer.instanced_static_items),
        wall_preset_idx,
        alu_preset_idx,
        floor_preset_idx,
        round(lighting.shadow_softness, 2),
        round(lighting.led_left_brightness, 2),
        round(lighting.led_right_brightness, 2),
        round(lighting.exposure, 2),
        round(lighting.bounce_intensity, 2),
        round(lighting.surface_noise, 2),
        lighting.noise_seed,
        round(lighting.led_falloff, 2),
        round(lighting.led_cone_deg, 1),
        lights_sig,
        round(fisheye.fov_deg, 1),
        round(fisheye.k1, 4),
        round(fisheye.k2, 4),
        round(fisheye.k3, 4),
        round(fisheye.k4, 4),
        round(fisheye.cx_norm, 3),
        round(fisheye.cy_norm, 3),
        round(fisheye.aspect_ratio, 3),
        fisheye.circular_mask,
    )


@dataclass
class SimTickResult:
    """Outcome of one :func:`step_sim` call."""

    replay_playing: bool
    replay_idx: int
    robot_model: np.ndarray
    # Camera/LED poses; all None when the sim was idle (no physics step, no replay).
    l_pos: Any = None
    l_rot: Any = None
    r_pos: Any = None
    r_rot: Any = None
    led_pos: Any = None
    led_dir: Any = None


def step_sim(
    app: AppContext,
    dt: float,
    fwd_in: float,
    turn_in: float,
    *,
    need_sim: bool,
    replay_playing: bool,
    replay_idx: int,
    sim_speed: float,
    ext_pose_fn: Callable[[], dict | None] | None = None,
) -> SimTickResult:
    """Advance the replay or the physics by ``dt`` seconds (extracted from ``main.run_app``).

    ``need_sim`` is true when something consumes the live sim (3D view, auto-explore, ...);
    manual drive input always steps. ``ext_pose_fn`` returns an externally supplied pose
    (live HTTP API) that overrides x/z/yaw when the robot is not auto-exploring.
    """
    robot = app.robot
    res = app.resources
    if replay_playing and robot.replay_frames:
        robot.auto_explore = False
        res.replay_acc += dt * max(1.0, float(sim_speed))
        while res.replay_acc >= 0.15:
            res.replay_acc -= 0.15
            replay_idx += 1
            if replay_idx >= len(robot.replay_frames):
                replay_idx = len(robot.replay_frames) - 1
                replay_playing = False
                break
        robot.apply_replay_frame(replay_idx)
        cams = robot.side_cameras_and_leds()
    elif need_sim or fwd_in != 0.0 or turn_in != 0.0:
        spd_mult = max(1.0, float(sim_speed)) if robot.auto_explore else 1.0
        total_sim_dt = dt * spd_mult
        n_sub = max(1, min(25, int(math.ceil(total_sim_dt / 0.025))))
        sub_dt = total_sim_dt / n_sub
        for _ in range(n_sub):
            robot.update(sub_dt, fwd_in, turn_in)
        if ext_pose_fn is not None and not robot.auto_explore:
            ext_pose = ext_pose_fn()
            if ext_pose is not None:
                robot.x = float(ext_pose.get("x", robot.x))
                robot.z = float(ext_pose.get("z", robot.z))
                if "yaw_deg" in ext_pose:
                    robot.yaw_rad = math.radians(float(ext_pose["yaw_deg"]))
        cams = robot.side_cameras_and_leds()
    else:
        return SimTickResult(replay_playing, replay_idx, robot.model_matrix())
    l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = cams
    return SimTickResult(replay_playing, replay_idx, robot.model_matrix(), l_pos, l_rot, r_pos, r_rot, led_pos, led_dir)
