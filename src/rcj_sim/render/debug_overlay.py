"""Debug line overlay (ToF rays, heading arrow, SLAM map, victim blink) drawn into the sim FBO."""

from __future__ import annotations

import math

import moderngl
import numpy as np

from ..core.app_context import AppContext


def render_debug_overlay(
    app: AppContext,
    vp_main: np.ndarray,
    vp_w: int,
    vp_h: int,
    *,
    show_debug_rays: bool,
    show_3d_map: bool,
    fbo: moderngl.Framebuffer | None = None,
) -> None:
    if not (show_debug_rays or show_3d_map):
        return
    robot = app.robot
    (fbo if fbo is not None else app.resources.sim_fbo).use()  # type: ignore[union-attr]
    app.ctx.viewport = (0, 0, vp_w, vp_h)
    segs: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
    if show_3d_map:
        segs.extend(robot.debug_map_lines())
    if show_debug_rays:
        tof_segs, (arr_orig, arr_tip) = robot.debug_rays()
        dy = np.array([0.0, 0.015, 0.0], dtype=np.float32)
        for p0, p1, dist in tof_segs:
            col = (1.0, 0.25, 0.15) if dist < 0.16 else (0.15, 0.90, 1.0)
            segs.append((p0, p1, col))
            segs.append((p1 - dy, p1 + dy, col))

        arrow_col = (0.25, 1.0, 0.25) if robot.nav_state != "TURN" else (1.0, 0.85, 0.15)
        segs.append((arr_orig, arr_tip, arrow_col))
        d_vec = arr_tip - arr_orig
        d_len = float(np.linalg.norm(d_vec))
        if d_len > 1e-4:
            d_unit = d_vec / d_len
            side = np.array([-d_unit[2], 0.0, d_unit[0]], dtype=np.float32)
            segs.append((arr_tip, arr_tip - d_unit * 0.045 + side * 0.025, arrow_col))
            segs.append((arr_tip, arr_tip - d_unit * 0.045 - side * 0.025, arrow_col))
        if robot.victim_signal.signaling and robot.victim_signal.blink_on:
            bc = np.array([robot.x, robot.y + 0.14, robot.z], dtype=np.float32)
            b_col = (1.0, 0.85, 0.10)
            for a_i in range(12):
                th0 = a_i * (math.tau / 12.0)
                th1 = (a_i + 1) * (math.tau / 12.0)
                p_a = bc + np.array([math.cos(th0) * 0.05, 0.0, math.sin(th0) * 0.05], dtype=np.float32)
                p_b = bc + np.array([math.cos(th1) * 0.05, 0.0, math.sin(th1) * 0.05], dtype=np.float32)
                segs.append((p_a, p_b, b_col))
            v_bar = np.array([0.0, 0.03, 0.0], dtype=np.float32)
            segs.append((bc - v_bar, bc + v_bar, b_col))
    if segs:
        app.debug_lines.render(vp_main, segs)
