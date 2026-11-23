"""3D debug overlays (ToF beams, heading chevron, camera cones, SLAM map, victim blink) drawn into the sim FBO.

Everything is alpha-blended triangles (soft ribbons, discs, flat quads) built with numpy in ``overlay_geometry`` and
drawn in one call. Nothing is drawn, built or uploaded when both toggles are off. The fisheye rig renders its own
framebuffers and never calls this, so the robot cameras stay free of overlays.
"""

from __future__ import annotations

import math

import moderngl
import numpy as np

from ..core.app_context import AppContext
from . import overlay_geometry as og
from ..core.math3d import to_gl
from .shaders import load_shader

_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)

# Sensor groups: restrained hues that read on the white floor and on the black viewport background.
GROUP_COLORS = {
    "front": (0.05, 0.55, 0.95),
    "left": (0.52, 0.36, 0.92),
    "right": (0.92, 0.52, 0.10),
    "back": (0.38, 0.48, 0.58),
}
RAY_GROUPS = ("front", "front", "left", "left", "right", "right", "back")  # order of Robot.debug_rays()
WARN_COLOR = (0.93, 0.14, 0.12)
WARN_DIST_M = 0.16
TOF_MAX_M = 0.80
SLAM_COLOR = (0.0, 0.58, 0.62)
FALSE_COLOR = (0.85, 0.12, 0.45)
MISSED_COLOR = (0.40, 0.46, 0.52)
TRAIL_COLOR = (0.10, 0.42, 0.95)
VICTIM_COLOR = (0.82, 0.18, 0.72)
Y_LIFT = 0.006


def _rgba(c: tuple[float, float, float], a: float) -> tuple[float, float, float, float]:
    return (c[0], c[1], c[2], a)


class OverlayRenderer:
    """Owns the overlay program and one dynamic VBO; caches the SLAM geometry that only changes when the map does."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=load_shader("overlay.vert"), fragment_shader=load_shader("overlay.frag"))
        self.vbo = ctx.buffer(reserve=1 << 16, dynamic=True)
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 4f 2f", "in_pos", "in_color", "in_uv")])
        self._static_sig: tuple | None = None
        self._static = og.empty()

    # -- geometry builders ---------------------------------------------------------------------

    def _tof(self, robot, cam_pos: np.ndarray, vp_h: int, right: np.ndarray, up: np.ndarray) -> list[np.ndarray]:
        segs, _ = robot.debug_rays()
        p0 = np.array([s[0] for s in segs], dtype=np.float32)
        p1 = np.array([s[1] for s in segs], dtype=np.float32)
        dist = np.array([s[2] for s in segs], dtype=np.float32)
        warn = dist < WARN_DIST_M
        hit = dist < TOF_MAX_M - 0.01
        col = np.array([GROUP_COLORS[g] for g in RAY_GROUPS], dtype=np.float32)
        col[warn] = WARN_COLOR

        def rgba(a: float | np.ndarray) -> np.ndarray:
            return np.concatenate([col, np.broadcast_to(np.asarray(a, dtype=np.float32).reshape(-1, 1), (len(col), 1))], axis=1)

        k = 2.0 * math.tan(math.radians(48.0) * 0.5) / max(vp_h, 1)  # world metres per pixel per metre of distance
        w = np.maximum(0.004, np.linalg.norm(0.5 * (p0 + p1) - cam_pos, axis=1) * k * 4.0)
        d_end = np.linalg.norm(p1 - cam_pos, axis=1) * k
        r_core = d_end * np.where(hit, 1.75, 1.0)
        r_halo = d_end * np.where(hit, np.where(warn, 5.5, 4.0), 2.0)
        return [
            og.ribbons(p0, p1, w * 3.2, rgba(0.20), rgba(0.04), cam_pos),
            og.ribbons(p0, p1, w, rgba(0.95), rgba(0.35), cam_pos),
            og.discs(p1, r_halo, rgba(np.where(hit, 0.30, 0.12)), right, up),
            og.discs(p1, r_core, rgba(np.where(hit, 1.0, 0.45)), right, up),
        ]

    def _heading(self, robot, cam_pos: np.ndarray, vp_h: int) -> list[np.ndarray]:
        parts: list[np.ndarray] = []
        base = np.array([robot.x, robot.y + Y_LIFT, robot.z], dtype=np.float32)
        turning = robot.nav_state == "TURN"
        core = (0.98, 0.58, 0.0) if turning else (0.08, 0.10, 0.16)
        w = max(0.010, og.screen_width(cam_pos, base, 3.0, vp_h))
        yaw = float(robot.desired_yaw)
        fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
        for dist, alpha in ((0.145, 0.95), (0.205, 0.65), (0.265, 0.38)):
            apex = base + fwd * dist
            parts.append(og.chevron(apex, yaw, 0.048, 0.04, w * 2.6, _rgba((1.0, 1.0, 1.0), alpha * 0.55)))
            parts.append(og.chevron(apex, yaw, 0.048, 0.04, w, _rgba(core, alpha)))
        # field of view of the two side cameras, kept very subtle
        for sgn in (1.0, -1.0):
            cyaw = robot.yaw_rad + sgn * math.pi * 0.5
            origin = base + np.array([math.sin(cyaw), 0.0, math.cos(cyaw)], dtype=np.float32) * 0.06
            parts.append(og.fan(origin, cyaw, math.radians(70.0), 0.30, (0.30, 0.50, 0.95, 0.13), (0.30, 0.50, 0.95, 0.0)))
        if robot.victim_signal.signaling and robot.victim_signal.blink_on:
            c = np.array([robot.x, robot.y + 0.14, robot.z], dtype=np.float32)
            ang = np.linspace(0.0, math.tau, 25, dtype=np.float32)
            ring = c + 0.055 * np.stack([np.cos(ang), np.zeros_like(ang), np.sin(ang)], axis=1)
            col = _rgba((1.0, 0.80, 0.05), 0.95)
            parts.append(og.ribbons(ring[:-1], ring[1:], 0.012, col, col))
        return parts

    def _slam_static(self, robot) -> np.ndarray:
        maze = robot.maze
        s = maze.settings.tile_size_m
        wh = maze.settings.wall_height_m

        def y_of(col: int, row: int, elev: int) -> float:
            t = maze.tiles.get((col, row, elev))
            return (t.elevation_m if t is not None else elev * wh) + Y_LIFT

        parts: list[np.ndarray] = []
        vis = list(robot.visited_tiles)
        if vis:
            a = np.array(vis, dtype=np.float32)
            ys = np.array([y_of(*k) for k in vis], dtype=np.float32) - 0.002
            parts.append(og.floor_quads(a[:, 0] * s, a[:, 1] * s, (a[:, 0] + 1) * s, (a[:, 1] + 1) * s, ys, _rgba(SLAM_COLOR, 0.13)))

        seen = {*robot.discovered_walls, *robot.visited_tiles}
        truth = {k: dict(t.walls) for k in seen if (t := maze.tiles.get(k)) is not None}
        classes = og.classify_walls(robot.discovered_walls, truth, robot.visited_tiles)
        groups: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"mapped": [], "false": [], "missed": []}
        curtains: list[tuple[np.ndarray, np.ndarray]] = []
        for (kind, i, j, elev), cls in classes.items():
            y = y_of(i, j, elev)
            p0, p1 = og.edge_endpoints((kind, i, j), s, y)
            n = np.array([0.0, 0.0, 1.0] if kind == "h" else [1.0, 0.0, 0.0], dtype=np.float32)
            for sgn in (1.0, -1.0):
                groups[cls].append((p0 + n * 0.014 * sgn, p1 + n * 0.014 * sgn))
                if cls == "mapped":
                    curtains.append((p0 + n * 0.0095 * sgn, p1 + n * 0.0095 * sgn))
        if groups["mapped"]:
            a = np.array([g[0] for g in groups["mapped"]])
            b = np.array([g[1] for g in groups["mapped"]])
            parts.append(og.ribbons(a, b, 0.016, _rgba(SLAM_COLOR, 0.95), _rgba(SLAM_COLOR, 0.95)))
        if curtains:
            a = np.array([g[0] for g in curtains])
            b = np.array([g[1] for g in curtains])
            parts.append(og.curtains(a, b, 0.07, _rgba(SLAM_COLOR, 0.55), _rgba(SLAM_COLOR, 0.0)))
        for cls, color, on, off, width in (("false", FALSE_COLOR, 0.007, 0.012, 0.014), ("missed", MISSED_COLOR, 0.035, 0.025, 0.010)):
            if groups[cls]:
                a = np.array([g[0] for g in groups[cls]])
                b = np.array([g[1] for g in groups[cls]])
                d0, d1 = og.dashes(a, b, on, off)
                parts.append(og.ribbons(d0, d1, width, _rgba(color, 0.9), _rgba(color, 0.9)))
        return np.concatenate(parts) if parts else og.empty()

    def _victims(self, robot, cam_pos: np.ndarray, vp_h: int, right: np.ndarray, up: np.ndarray) -> list[np.ndarray]:
        maze = robot.maze
        s = maze.settings.tile_size_m
        wh = maze.settings.wall_height_m
        off_m = {"north": (0.0, -1.0), "south": (0.0, 1.0), "east": (1.0, 0.0), "west": (-1.0, 0.0)}
        tops, bases = [], []
        for mv in robot.mapped_victims:
            col, row, elev = int(mv["col"]), int(mv["row"]), int(mv.get("floor", 0))
            t = maze.tiles.get((col, row, elev))
            y = (t.elevation_m if t is not None else elev * wh) + Y_LIFT
            dx, dz = off_m.get(str(mv.get("wall_side", "north")), (0.0, -1.0))
            cx, cz = (col + 0.5) * s + dx * s * 0.38, (row + 0.5) * s + dz * s * 0.38
            bases.append((cx, y, cz))
            tops.append((cx, y + 0.20, cz))
        if not bases:
            return []
        b = np.array(bases, dtype=np.float32)
        t = np.array(tops, dtype=np.float32)
        w = max(0.005, og.screen_width(cam_pos, t[0], 2.5, vp_h))
        r = og.screen_width(cam_pos, t[0], 5.0, vp_h) * 0.5
        return [
            og.ribbons(b, t, w, _rgba(VICTIM_COLOR, 0.85), _rgba(VICTIM_COLOR, 0.85), cam_pos),
            og.discs(t, r * 2.0, _rgba(VICTIM_COLOR, 0.28), right, up),
            og.discs(t, r, _rgba(VICTIM_COLOR, 1.0), right, up),
        ]

    def _trail(self, robot) -> np.ndarray:
        trail = getattr(robot, "path_trail", None)
        if not trail or len(trail) < 2:
            return og.empty()
        pts = np.array(trail, dtype=np.float32)
        pts[:, 1] += Y_LIFT * 0.5
        # one Chaikin pass keeps the trail smooth between the 2.5 cm samples without extra state
        q = 0.75 * pts[:-1] + 0.25 * pts[1:]
        r = 0.25 * pts[:-1] + 0.75 * pts[1:]
        sm = np.empty((len(q) * 2, 3), dtype=np.float32)
        sm[0::2], sm[1::2] = q, r
        return og.polyline(sm, 0.016, _rgba(TRAIL_COLOR, 0.0), _rgba(TRAIL_COLOR, 0.85))

    # -- frame -----------------------------------------------------------------------------------

    def render(
        self,
        app: AppContext,
        vp_main: np.ndarray,
        vp_h: int,
        fbo: moderngl.Framebuffer,
        *,
        show_rays: bool,
        show_slam: bool,
    ) -> None:
        robot = app.robot
        cam_pos = np.asarray(app.orbit.position(), dtype=np.float32)
        fwd = og._norm(np.asarray(app.orbit.target, dtype=np.float32) - cam_pos)
        right = og._norm(np.cross(fwd, _UP))
        up = np.cross(right, fwd).astype(np.float32)

        parts: list[np.ndarray] = []
        if show_slam:
            sig = (
                id(robot.maze),
                len(robot.visited_tiles),
                sum(len(v) for v in robot.discovered_walls.values()),
                len(robot.discovered_walls),
            )
            if sig != self._static_sig:
                self._static_sig = sig
                self._static = self._slam_static(robot)
            parts.append(self._static)
            parts.append(self._trail(robot))
            parts.extend(self._victims(robot, cam_pos, vp_h, right, up))
        if show_rays:
            parts.extend(self._heading(robot, cam_pos, vp_h))
            parts.extend(self._tof(robot, cam_pos, vp_h, right, up))
        data = np.concatenate([p for p in parts if len(p)]) if parts else og.empty()
        if not len(data):
            return
        raw = data.tobytes()
        if len(raw) > self.vbo.size:
            self.vbo.orphan(max(len(raw), self.vbo.size * 2))
        else:
            self.vbo.orphan(self.vbo.size)
        self.vbo.write(raw)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.ctx.disable(moderngl.CULL_FACE)  # ribbons have no fixed winding
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA  # also the moderngl default
        fbo.depth_mask = False
        self.prog["u_vp"].write(to_gl(vp_main))
        try:
            self.vao.render(mode=moderngl.TRIANGLES, vertices=len(data))
        finally:
            fbo.depth_mask = True
            self.ctx.disable(moderngl.BLEND)
            self.ctx.enable(moderngl.CULL_FACE)  # the scene pass leaves it on

    def release(self) -> None:
        for obj in (self.vao, self.vbo, self.prog):
            try:
                obj.release()
            except Exception:
                pass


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
    target = fbo if fbo is not None else app.resources.sim_fbo
    target.use()
    app.ctx.viewport = (0, 0, vp_w, vp_h)
    renderer = getattr(app, "overlay_renderer", None)
    if renderer is None:
        renderer = app.overlay_renderer = OverlayRenderer(app.ctx)
    renderer.render(app, vp_main, vp_h, target, show_rays=show_debug_rays, show_slam=show_3d_map)
