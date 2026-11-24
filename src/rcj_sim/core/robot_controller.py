"""Robot kinematics, ToF raycasting, PID wall-following with 90-deg turns, and debug rays."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math
from typing import Protocol

import numpy as np

from .math3d import mat4_rotate_x, mat4_rotate_y, mat4_translate
from .maze_schema import MazeData
from ..render.mesh_builder import WallAABB


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _ray_aabb_2d(
    ox: float, oz: float, dx: float, dz: float, w: WallAABB, max_range: float
) -> float:
    """2D ray-AABB intersection distance, or max_range if no hit."""
    tmin = 0.0
    tmax = max_range

    if abs(dx) < 1e-8:
        if ox < w.min_x or ox > w.max_x:
            return max_range
    else:
        inv_d = 1.0 / dx
        t1 = (w.min_x - ox) * inv_d
        t2 = (w.max_x - ox) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > tmin:
            tmin = t1
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return max_range

    if abs(dz) < 1e-8:
        if oz < w.min_z or oz > w.max_z:
            return max_range
    else:
        inv_d = 1.0 / dz
        t1 = (w.min_z - oz) * inv_d
        t2 = (w.max_z - oz) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > tmin:
            tmin = t1
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return max_range

    return tmin


class _WallSpatialGrid:
    """Coarse 2D uniform hash grid over WallAABBs for O(1) collision & DDA raycast queries."""

    def __init__(self, wall_aabbs: list[WallAABB], cell_size: float = 0.30) -> None:
        self._cell_size = max(0.15, float(cell_size))
        self._inv_cell = 1.0 / self._cell_size
        self._walls_ref: list[WallAABB] = []
        self._walls_len: int = -1
        self._cells: dict[tuple[int, int], list[int]] = {}
        self._seen: list[int] = []
        self._stamp: int = 0
        self.rebuild(wall_aabbs)

    def ensure_synced(self, wall_aabbs: list[WallAABB]) -> None:
        if wall_aabbs is not self._walls_ref or len(wall_aabbs) != self._walls_len:
            self.rebuild(wall_aabbs)

    def rebuild(self, wall_aabbs: list[WallAABB]) -> None:
        self._walls_ref = wall_aabbs
        self._walls_len = len(wall_aabbs)
        cells: dict[tuple[int, int], list[int]] = {}
        inv = self._inv_cell
        for idx, w in enumerate(wall_aabbs):
            gx0 = math.floor(w.min_x * inv)
            gx1 = math.floor(w.max_x * inv)
            gz0 = math.floor(w.min_z * inv)
            gz1 = math.floor(w.max_z * inv)
            for gx in range(gx0, gx1 + 1):
                for gz in range(gz0, gz1 + 1):
                    bucket = cells.get((gx, gz))
                    if bucket is None:
                        cells[(gx, gz)] = [idx]
                    else:
                        bucket.append(idx)
        self._cells = cells
        self._seen = [0] * self._walls_len
        self._stamp = 0

    def query_aabb(self, min_x: float, max_x: float, min_z: float, max_z: float) -> list[WallAABB]:
        inv = self._inv_cell
        gx0 = math.floor(min_x * inv)
        gx1 = math.floor(max_x * inv)
        gz0 = math.floor(min_z * inv)
        gz1 = math.floor(max_z * inv)
        self._stamp += 1
        stamp = self._stamp
        seen = self._seen
        walls = self._walls_ref
        cells = self._cells
        out: list[WallAABB] = []
        for gx in range(gx0, gx1 + 1):
            for gz in range(gz0, gz1 + 1):
                bucket = cells.get((gx, gz))
                if not bucket:
                    continue
                for idx in bucket:
                    if seen[idx] != stamp:
                        seen[idx] = stamp
                        out.append(walls[idx])
        return out

    def cast_ray_2d(
        self,
        ox: float,
        oz: float,
        dx: float,
        dz: float,
        y_tof: float,
        wall_height: float,
        max_range: float,
    ) -> float:
        """2D DDA grid traversal returning closest wall hit distance in [0, max_range]."""
        if not self._walls_ref:
            return max_range
        cs = self._cell_size
        inv = self._inv_cell
        gx = math.floor(ox * inv)
        gz = math.floor(oz * inv)

        if dx > 1e-9:
            step_x = 1
            t_max_x = ((gx + 1) * cs - ox) / dx
            t_delta_x = cs / dx
        elif dx < -1e-9:
            step_x = -1
            t_max_x = (gx * cs - ox) / dx
            t_delta_x = -cs / dx
        else:
            step_x = 0
            t_max_x = math.inf
            t_delta_x = math.inf

        if dz > 1e-9:
            step_z = 1
            t_max_z = ((gz + 1) * cs - oz) / dz
            t_delta_z = cs / dz
        elif dz < -1e-9:
            step_z = -1
            t_max_z = (gz * cs - oz) / dz
            t_delta_z = -cs / dz
        else:
            step_z = 0
            t_max_z = math.inf
            t_delta_z = math.inf

        self._stamp += 1
        stamp = self._stamp
        seen = self._seen
        walls = self._walls_ref
        cells = self._cells
        best = max_range
        y_lo_off = y_tof + 0.01
        y_hi_off = y_tof - wall_height + 0.01

        while True:
            bucket = cells.get((gx, gz))
            if bucket:
                for idx in bucket:
                    if seen[idx] == stamp:
                        continue
                    seen[idx] = stamp
                    w = walls[idx]
                    if w.elevation_y > y_lo_off or w.elevation_y < y_hi_off:
                        continue
                    d = _ray_aabb_2d(ox, oz, dx, dz, w, best)
                    if d < best:
                        best = d

            if t_max_x < t_max_z:
                if t_max_x > best:
                    break
                gx += step_x
                t_max_x += t_delta_x
            else:
                if t_max_z > best:
                    break
                gz += step_z
                t_max_z += t_delta_z

        return best


@dataclass
class VictimSignalConfig:
    enabled: bool = True
    window_frames: int = 10
    min_same_frames: int = 6
    blink_duration_s: float = 5.0
    blink_hz: float = 3.0


class VictimSignalController:
    """RCJ rule-compliant victim signaling: stand still + blink once per tile until new field entered."""

    _VALID_LABELS = ("happy", "sad", "neutral", "cognitive")

    def __init__(self, cfg: VictimSignalConfig | None = None) -> None:
        self.cfg = cfg or VictimSignalConfig()
        self.armed: bool = True
        self.reported_tile: tuple[int, int, int] | None = None
        self.vote_history: deque[str | None] = deque()
        self.signaling: bool = False
        self.signal_timer_s: float = 0.0
        self.signal_label: str = ""
        self.signal_conf: float = 0.0
        self.total_victims_found: int = 0

    @property
    def blink_on(self) -> bool:
        if not self.signaling:
            return False
        return int(self.signal_timer_s * self.cfg.blink_hz * 2.0) % 2 == 0

    def reset(self) -> None:
        self.armed = True
        self.reported_tile = None
        self.vote_history.clear()
        self.signaling = False
        self.signal_timer_s = 0.0
        self.signal_label = ""
        self.signal_conf = 0.0
        self.total_victims_found = 0

    def trigger(self, tile: tuple[int, int, int] | None = None, label: str = "happy", conf: float = 1.0) -> bool:
        """Manually start a stand-and-blink signal (no detection needed); counts as one reported victim.
        Returns False (and does nothing) while signaling is disabled."""
        if not self.cfg.enabled:
            return False
        self.signaling = True
        self.signal_timer_s = max(0.5, float(self.cfg.blink_duration_s))
        self.signal_label = label if label in self._VALID_LABELS else "happy"
        self.signal_conf = float(conf)
        self.armed = False
        self.reported_tile = tile
        self.total_victims_found += 1
        self.vote_history.clear()
        return True

    def update(
        self,
        dt: float,
        tile: tuple[int, int, int],
        detection: tuple[str, float] | None,
        wall_ok: bool = True,
    ) -> bool:
        """Advance signal timer, re-arm on new field entry, and check N-of-M frame consensus."""
        if self.reported_tile is not None and tile != self.reported_tile:
            self.armed = True
            self.reported_tile = None
            self.vote_history.clear()

        if self.signaling:
            if not self.cfg.enabled:
                self.signaling = False
                self.signal_timer_s = 0.0
                return False
            self.signal_timer_s = max(0.0, self.signal_timer_s - dt)
            if self.signal_timer_s <= 0.0:
                self.signaling = False
            return self.signaling

        if not self.cfg.enabled or not self.armed:
            return False

        win = max(1, int(self.cfg.window_frames))
        need = max(1, min(win, int(self.cfg.min_same_frames)))
        while len(self.vote_history) >= win:
            self.vote_history.popleft()

        eff_det = detection if wall_ok else None
        lbl = eff_det[0].lower() if (eff_det is not None and eff_det[0].lower() in self._VALID_LABELS) else None
        self.vote_history.append(lbl)

        counts = Counter(v for v in self.vote_history if v is not None)
        if not counts:
            return False
        best_lbl, best_cnt = counts.most_common(1)[0]
        if best_cnt >= need:
            self.signaling = True
            self.signal_timer_s = max(0.5, float(self.cfg.blink_duration_s))
            self.signal_label = best_lbl
            self.signal_conf = float(detection[1]) if detection is not None else 1.0
            self.armed = False
            self.reported_tile = tile
            self.total_victims_found += 1
            self.vote_history.clear()
            return True
        return False


@dataclass
class ReplayFrame:
    sim_time_s: float
    x: float
    y: float
    z: float
    yaw_rad: float
    pitch_rad: float
    nav_state: str


@dataclass
class PIDSettings:
    kp: float = 4.2
    ki: float = 0.15
    kd: float = 0.65
    target_speed: float = 0.18
    manual_speed: float = 0.18
    sensor_noise_mm: float = 3.0
    steering_bias: float = 0.0
    wobble_amp: float = 0.08
    wall_offset_cm: float = 0.0


class NavigationPolicy(Protocol):
    """Composable autonomous navigation policy returning (lin_vel, ang_vel)."""

    def compute_drive(self, robot: RobotController, dt: float) -> tuple[float, float]:
        ...


def _step_turn_in_place(
    robot: RobotController,
    *,
    max_ang_vel: float,
    turn_gain: float,
    force_scan_on_complete: bool = False,
) -> tuple[float, float] | None:
    """Shared turn-in-place controller; returns (0.0, ang_vel) while turning or None if not turning."""
    if not robot._turning:
        return None
    robot._stall_timer_s = 0.0
    robot.nav_state = "TURN"
    robot.desired_yaw = robot._turn_target_yaw
    err = _wrap_angle(robot._turn_target_yaw - robot.yaw_rad)
    if abs(err) < 0.035:
        robot._turning = False
        robot._pid_integral = 0.0
        robot._pid_prev_err = 0.0
        if force_scan_on_complete:
            robot._update_map(force_scan=True)
        return 0.0, 0.0
    ang_vel = max(-max_ang_vel, min(max_ang_vel, err * turn_gain))
    return 0.0, ang_vel


def _front_turn_threshold(robot: RobotController) -> float:
    """Front-ToF distance at which the robot center aligns with the tile center."""
    s = robot.maze.settings.tile_size_m
    half_t = 0.5 * robot.maze.settings.wall_thickness_m
    front_mount = 0.072
    return max(0.02, s * 0.5 - half_t - front_mount)


def _compute_corridor_alignment_error(
    robot: RobotController,
    *,
    align_gain: float,
    average_dual_align: bool,
    both_walls_weight: float,
    open_cardinal_fallback: bool,
    wall_offset_m: float = 0.0,
) -> float:
    """Shared lateral corridor-centering and dual-side-ToF wall-angle alignment error."""
    side_mount = 0.072
    s = robot.maze.settings.tile_size_m
    half_t = 0.5 * robot.maze.settings.wall_thickness_m
    target_side = s * 0.5 - half_t - side_mount
    wall_thresh = s * 0.78 - side_mount
    d_left, d_right = robot.tof_left, robot.tof_right
    has_left = d_left < wall_thresh
    has_right = d_right < wall_thresh

    ang_align = 0.0
    has_l_pair = robot.has_left_wall()
    has_r_pair = robot.has_right_wall()
    if has_l_pair:
        ang_align += (robot.tof_left_front - robot.tof_left_rear) * align_gain
    if has_r_pair:
        ang_align += (robot.tof_right_rear - robot.tof_right_front) * align_gain
    if average_dual_align and has_l_pair and has_r_pair:
        ang_align *= 0.5

    if has_left and has_right:
        return (d_left - d_right) * both_walls_weight + ang_align + wall_offset_m
    if has_right:
        return (target_side - d_right) + ang_align + wall_offset_m
    if has_left:
        return (d_left - target_side) + ang_align + wall_offset_m
    if open_cardinal_fallback:
        base_cardinal = round(robot.yaw_rad / (math.pi * 0.5)) * (math.pi * 0.5)
        return _wrap_angle(base_cardinal - robot.yaw_rad) * 0.25 + wall_offset_m
    return 0.0


def _apply_pid_drive(
    robot: RobotController,
    error: float,
    dt: float,
    *,
    max_ang_vel: float,
    add_wobble_bias: bool,
    speed_damp: float,
) -> tuple[float, float]:
    """Shared PID angular velocity + curvature-damped linear speed computation."""
    robot.last_pid_error = error
    robot._pid_integral = max(-0.20, min(0.20, robot._pid_integral + error * dt))
    deriv = (error - robot._pid_prev_err) / max(dt, 1e-4)
    robot._pid_prev_err = error

    ang_vel = (
        robot.pid.kp * error
        + robot.pid.ki * robot._pid_integral
        + robot.pid.kd * deriv
    )
    if add_wobble_bias:
        wobble = robot.pid.wobble_amp * math.sin(robot._sim_time * 4.5)
        ang_vel += robot.pid.steering_bias + wobble
    ang_vel = max(-max_ang_vel, min(max_ang_vel, ang_vel))

    robot.desired_yaw = _wrap_angle(robot.yaw_rad + max(-0.85, min(0.85, ang_vel * 0.38)))
    lin_vel = robot.pid.target_speed * max(0.35, 1.0 - min(abs(ang_vel), 1.5) * speed_damp)
    return lin_vel, ang_vel


class WallFollowPolicy:
    """Corridor-centering + dual-side-ToF wall-angle PID with clean 90/180-deg turns."""

    def compute_drive(self, robot: RobotController, dt: float) -> tuple[float, float]:
        turn_cmd = _step_turn_in_place(robot, max_ang_vel=2.4, turn_gain=4.5, force_scan_on_complete=False)
        if turn_cmd is not None:
            return turn_cmd

        d_front = robot.tof_front
        d_left = robot.tof_left
        d_right = robot.tof_right
        side_mount = 0.072

        # Front sensors are mounted at +0.072m forward; turn once the robot center reaches the tile center.
        front_thresh = _front_turn_threshold(robot)
        if d_front < front_thresh:
            robot._turning = True
            robot.nav_state = "TURN"
            base_cardinal = round(robot.yaw_rad / (math.pi * 0.5)) * (math.pi * 0.5)
            open_thresh = robot.maze.settings.tile_size_m * 0.68 - side_mount
            left_open = d_left > open_thresh
            right_open = d_right > open_thresh
            if left_open and not right_open:
                delta = math.pi * 0.5
            elif right_open and not left_open:
                delta = -math.pi * 0.5
            elif left_open and right_open:
                delta = math.pi * 0.5 if d_left >= d_right else -math.pi * 0.5
            else:
                delta = math.pi  # Dead end: 180-degree turnaround
            robot._turn_target_yaw = _wrap_angle(base_cardinal + delta)
            robot.desired_yaw = robot._turn_target_yaw
            return 0.0, 0.0

        robot.nav_state = "FOLLOW"
        error = _compute_corridor_alignment_error(
            robot,
            align_gain=1.6,
            average_dual_align=True,
            both_walls_weight=0.5,
            open_cardinal_fallback=True,
            wall_offset_m=robot.pid.wall_offset_cm * 0.01,
        )
        return _apply_pid_drive(robot, error, dt, max_ang_vel=2.2, add_wobble_bias=True, speed_damp=0.32)


class FrontierBFSPolicy:
    """Explore all reachable tiles via ToF-frontier BFS, then return to start and stop."""

    def compute_drive(self, robot: RobotController, dt: float) -> tuple[float, float]:
        if robot.run_finished:
            robot.nav_state = "FINISHED"
            return 0.0, 0.0

        turn_cmd = _step_turn_in_place(robot, max_ang_vel=2.6, turn_gain=4.8, force_scan_on_complete=True)
        if turn_cmd is not None:
            return turn_cmd

        cur_tile = robot.current_tile()
        cx_cur, cz_cur = robot.maze.tile_center_xz(cur_tile[0], cur_tile[1])
        at_cur_center = math.hypot(robot.x - cx_cur, robot.z - cz_cur) < 0.060

        need_replan = robot._nav_target_tile is None
        stalled = False
        if math.hypot(robot.x - robot._stall_ref_x, robot.z - robot._stall_ref_z) > 0.012:
            robot._stall_ref_x, robot._stall_ref_z = robot.x, robot.z
            robot._stall_timer_s = 0.0
        else:
            robot._stall_timer_s += dt
            if robot._stall_timer_s > 1.1:
                stalled = True
                robot._stall_timer_s = 0.0

        front_thresh = _front_turn_threshold(robot)
        arrived_target = False
        if robot._nav_target_tile is not None:
            tx, tz = robot.maze.tile_center_xz(robot._nav_target_tile[0], robot._nav_target_tile[1])
            rx = tx - robot.x
            rz = tz - robot.z
            dist_to_target = math.hypot(rx, rz)
            fwd_to_target = rx * math.sin(robot.yaw_rad) + rz * math.cos(robot.yaw_rad)
            # Wait until the robot reaches the target tile's center plane so turns stay centered in the corridor.
            if dist_to_target < 0.006 or (dist_to_target < 0.060 and fwd_to_target <= 0.003):
                arrived_target = True
                need_replan = True
        if robot.tof_front < front_thresh and not robot._turning:
            card = robot._vec_to_cardinal(math.sin(robot.yaw_rad), math.cos(robot.yaw_rad))
            if card not in robot.discovered_open.get(cur_tile, set()):
                robot.discovered_walls.setdefault(cur_tile, set()).add(card)
            need_replan = True

        if stalled:
            if robot._nav_target_tile is not None and robot._nav_target_tile != cur_tile:
                card = robot._vec_to_cardinal(
                    robot._nav_target_tile[0] - cur_tile[0],
                    robot._nav_target_tile[1] - cur_tile[1],
                )
                robot.discovered_walls.setdefault(cur_tile, set()).add(card)
                robot.discovered_open.get(cur_tile, set()).discard(card)
            robot._nav_target_tile = None
            need_replan = True

        if stalled or (
            need_replan
            and (
                arrived_target
                or at_cur_center
                or robot._nav_target_tile is None
                or robot.tof_front < front_thresh
            )
        ):
            robot._update_map(force_scan=True)
            next_t = robot._plan_frontier_step(cur_tile)
            if robot.run_finished:
                robot.nav_state = "FINISHED"
                return 0.0, 0.0
            if next_t is None:
                return -robot.pid.target_speed * 0.5, 0.8
            robot._nav_target_tile = next_t
            dx_t = next_t[0] - cur_tile[0]
            dz_t = next_t[1] - cur_tile[1]
            target_yaw = math.atan2(dx_t, dz_t)
            if abs(_wrap_angle(target_yaw - robot.yaw_rad)) > 0.35:
                robot._turning = True
                robot._turn_target_yaw = target_yaw
                robot.nav_state = "TURN"
                return 0.0, 0.0

        # Drive toward _nav_target_tile using corridor PID + target-center steering
        robot.nav_state = "RETURN" if robot.returning_to_start else "EXPLORE"
        target_t = robot._nav_target_tile or cur_tile
        tx, tz = robot.maze.tile_center_xz(target_t[0], target_t[1])
        rx = tx - robot.x
        rz = tz - robot.z
        sin_y = math.sin(robot.yaw_rad)
        cos_y = math.cos(robot.yaw_rad)
        fwd_to_t = rx * sin_y + rz * cos_y
        left_to_t = rx * cos_y - rz * sin_y
        if fwd_to_t > 0.0:
            heading_err = math.atan2(left_to_t, max(fwd_to_t, 0.08))
        else:
            heading_err = _wrap_angle(math.atan2(rx, rz) - robot.yaw_rad)

        corridor_err = _compute_corridor_alignment_error(
            robot,
            align_gain=1.4,
            average_dual_align=False,
            both_walls_weight=0.45,
            open_cardinal_fallback=False,
        )
        error = heading_err * 0.55 + corridor_err * 0.65
        return _apply_pid_drive(robot, error, dt, max_ang_vel=2.4, add_wobble_bias=False, speed_damp=0.30)


@dataclass
class RobotController:
    maze: MazeData
    wall_aabbs: list[WallAABB]
    x: float = 0.15
    y: float = 0.0
    z: float = 0.15
    yaw_rad: float = 0.0
    pitch_rad: float = 0.0
    radius: float = 0.085
    auto_explore: bool = False
    pid: PIDSettings = field(default_factory=PIDSettings)
    victim_signal: VictimSignalController = field(default_factory=VictimSignalController)

    tof_front_left: float = 0.30
    tof_front_right: float = 0.30
    tof_left_front: float = 0.15
    tof_left_rear: float = 0.15
    tof_right_front: float = 0.15
    tof_right_rear: float = 0.15
    tof_back: float = 0.25
    tof_left: float = 0.15
    tof_fl: float = 0.25
    tof_front: float = 0.30
    tof_fr: float = 0.25
    tof_right: float = 0.15
    last_pid_error: float = 0.0
    nav_state: str = "MANUAL"
    desired_yaw: float = 0.0

    _pid_integral: float = field(default=0.0, init=False)
    _pid_prev_err: float = field(default=0.0, init=False)
    _sim_time: float = field(default=0.0, init=False)
    _turn_target_yaw: float = field(default=0.0, init=False)
    _turning: bool = field(default=False, init=False)
    _rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(123), init=False)

    # 2D SLAM / Occupancy & Victim Mapping
    mapping_enabled: bool = True
    explore_mode: str = "frontier"  # "frontier" (visit all + return to start) | "wall_follow"
    returning_to_start: bool = False
    run_finished: bool = False
    visited_tiles: set[tuple[int, int, int]] = field(default_factory=set, init=False)
    discovered_walls: dict[tuple[int, int, int], set[str]] = field(default_factory=dict, init=False)
    discovered_open: dict[tuple[int, int, int], set[str]] = field(default_factory=dict, init=False)
    mapped_victims: list[dict] = field(default_factory=list, init=False)
    path_trail: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=900), init=False)
    _nav_target_tile: tuple[int, int, int] | None = field(default=None, init=False)
    _nav_path: list[tuple[int, int, int]] = field(default_factory=list, init=False)
    _prev_tile: tuple[int, int, int] | None = field(default=None, init=False)
    _stall_timer_s: float = field(default=0.0, init=False)
    _stall_ref_x: float = field(default=0.0, init=False)
    _stall_ref_z: float = field(default=0.0, init=False)
    replay_frames: list[ReplayFrame] = field(default_factory=list, init=False)
    _last_replay_t: float = field(default=-1.0, init=False)
    _wall_grid: _WallSpatialGrid = field(init=False, repr=False)
    _wall_follow_policy: WallFollowPolicy = field(default_factory=WallFollowPolicy, init=False, repr=False)
    _frontier_policy: FrontierBFSPolicy = field(default_factory=FrontierBFSPolicy, init=False, repr=False)

    def __post_init__(self) -> None:
        self._wall_grid = _WallSpatialGrid(self.wall_aabbs, cell_size=self.maze.settings.tile_size_m)
        self.reset_to_spawn()

    @property
    def sim_time(self) -> float:
        return self._sim_time

    def reset_to_spawn(self) -> None:
        cx, cz = self.maze.tile_center_xz(self.maze.spawn.col, self.maze.spawn.row)
        self.x = cx
        self.z = cz
        self.y = self.maze.elevation_at(self.x, self.z)
        self.yaw_rad = math.radians(self.maze.spawn.heading_deg)
        self.desired_yaw = self.yaw_rad
        self.pitch_rad = 0.0
        self._pid_integral = 0.0
        self._pid_prev_err = 0.0
        self._turning = False
        self.nav_state = "MANUAL"
        self.victim_signal.reset()
        self.visited_tiles.clear()
        self.discovered_walls.clear()
        self.discovered_open.clear()
        self.mapped_victims.clear()
        self.path_trail.clear()
        self.returning_to_start = False
        self.run_finished = False
        self._nav_target_tile = None
        self._nav_path.clear()
        self._prev_tile = None
        self._stall_timer_s = 0.0
        self._stall_ref_x = self.x
        self._stall_ref_z = self.z
        self.replay_frames.clear()
        self._last_replay_t = -1.0
        self._sim_time = 0.0

    def _tof_world_origin(self, local_side: float, local_fwd: float) -> tuple[float, float]:
        """Transform chassis-local (left=+X, fwd=+Z) sensor mount to world (x, z)."""
        sin_y = math.sin(self.yaw_rad)
        cos_y = math.cos(self.yaw_rad)
        wx = self.x + local_side * cos_y + local_fwd * sin_y
        wz = self.z - local_side * sin_y + local_fwd * cos_y
        return wx, wz

    def _cast_tof(
        self,
        angle_offset_rad: float,
        max_range: float = 0.80,
        local_side: float = 0.0,
        local_fwd: float = 0.0,
    ) -> float:
        self._wall_grid.ensure_synced(self.wall_aabbs)
        ox, oz = self._tof_world_origin(local_side, local_fwd)
        ang = self.yaw_rad + angle_offset_rad
        dx = math.sin(ang)
        dz = math.cos(ang)
        best = self._wall_grid.cast_ray_2d(
            ox, oz, dx, dz, self.y + 0.068, self.maze.settings.wall_height_m, max_range
        )
        noise_m = float(self._rng.normal(0.0, self.pid.sensor_noise_mm * 0.001))
        return max(0.01, best + noise_m)

    def _sample_all_tofs(self) -> None:
        # 2 front, 2 left, 2 right, 1 back
        self.tof_front_left = self._cast_tof(0.0, local_side=0.040, local_fwd=0.072)
        self.tof_front_right = self._cast_tof(0.0, local_side=-0.040, local_fwd=0.072)
        self.tof_left_front = self._cast_tof(math.pi * 0.5, local_side=0.072, local_fwd=0.048)
        self.tof_left_rear = self._cast_tof(math.pi * 0.5, local_side=0.072, local_fwd=-0.048)
        self.tof_right_front = self._cast_tof(-math.pi * 0.5, local_side=-0.072, local_fwd=0.048)
        self.tof_right_rear = self._cast_tof(-math.pi * 0.5, local_side=-0.072, local_fwd=-0.048)
        self.tof_back = self._cast_tof(math.pi, local_side=0.0, local_fwd=-0.072)

        self.tof_front = min(self.tof_front_left, self.tof_front_right)
        self.tof_left = 0.5 * (self.tof_left_front + self.tof_left_rear)
        self.tof_right = 0.5 * (self.tof_right_front + self.tof_right_rear)
        self.tof_fl = self.tof_left_front
        self.tof_fr = self.tof_right_front

    def has_right_wall(self) -> bool:
        """True only when BOTH right-side ToF sensors detect a wall."""
        thresh = self.maze.settings.tile_size_m * 0.72 - 0.072
        return self.tof_right_front < thresh and self.tof_right_rear < thresh

    def has_left_wall(self) -> bool:
        """True only when BOTH left-side ToF sensors detect a wall."""
        thresh = self.maze.settings.tile_size_m * 0.72 - 0.072
        return self.tof_left_front < thresh and self.tof_left_rear < thresh

    def _compute_pid_drive(self, dt: float) -> tuple[float, float]:
        """Corridor-centering + dual-side-ToF wall-angle PID with clean 90/180-deg turns."""
        return self._wall_follow_policy.compute_drive(self, dt)

    def _compute_frontier_drive(self, dt: float) -> tuple[float, float]:
        """Explore all reachable tiles via ToF-frontier BFS, then return to start and stop."""
        return self._frontier_policy.compute_drive(self, dt)

    def update(self, dt: float, forward_in: float, turn_in: float) -> None:
        dt = min(dt, 0.05)
        self._sim_time += dt
        self._sample_all_tofs()

        if self.victim_signal.signaling:
            self.nav_state = f"VICTIM:{self.victim_signal.signal_label.upper()}"
            return

        if self.auto_explore:
            policy: NavigationPolicy = (
                self._frontier_policy if self.explore_mode == "frontier" else self._wall_follow_policy
            )
            lin_vel, ang_vel = policy.compute_drive(self, dt)
        else:
            self._turning = False
            self.nav_state = "MANUAL"
            lin_vel = forward_in * self.pid.manual_speed
            ang_vel = turn_in * 1.55
            self.desired_yaw = _wrap_angle(self.yaw_rad + turn_in * 0.5)

        self.yaw_rad = _wrap_angle(self.yaw_rad + ang_vel * dt)
        vx = math.sin(self.yaw_rad) * lin_vel
        vz = math.cos(self.yaw_rad) * lin_vel

        self.x += vx * dt
        self.z += vz * dt
        self._resolve_collisions()

        self.y = self.maze.elevation_at(self.x, self.z, ref_y=self.y)
        fwd_x = math.sin(self.yaw_rad) * 0.04
        fwd_z = math.cos(self.yaw_rad) * 0.04
        y_ahead = self.maze.elevation_at(self.x + fwd_x, self.z + fwd_z, ref_y=self.y)
        y_behind = self.maze.elevation_at(self.x - fwd_x, self.z - fwd_z, ref_y=self.y)
        self.pitch_rad = -math.atan2(y_ahead - y_behind, 0.08)
        if self.mapping_enabled:
            self._update_map()
            tr = self.path_trail
            if not tr or (self.x - tr[-1][0]) ** 2 + (self.z - tr[-1][2]) ** 2 > 0.025**2:
                tr.append((self.x, self.y, self.z))
        if self.auto_explore and (self._last_replay_t < 0.0 or self._sim_time - self._last_replay_t >= 0.15):
            if len(self.replay_frames) < 2500:
                self._last_replay_t = self._sim_time
                self.replay_frames.append(
                    ReplayFrame(
                        sim_time_s=round(self._sim_time, 2),
                        x=self.x,
                        y=self.y,
                        z=self.z,
                        yaw_rad=self.yaw_rad,
                        pitch_rad=self.pitch_rad,
                        nav_state=self.nav_state,
                    )
                )

    def apply_replay_frame(self, idx: int) -> None:
        if not self.replay_frames:
            return
        rf = self.replay_frames[max(0, min(idx, len(self.replay_frames) - 1))]
        self.x = rf.x
        self.y = rf.y
        self.z = rf.z
        self.yaw_rad = rf.yaw_rad
        self.pitch_rad = rf.pitch_rad
        self.nav_state = f"REPLAY:{rf.nav_state}"
        self._sim_time = rf.sim_time_s

    @staticmethod
    def _vec_to_cardinal(dx: float, dz: float) -> str:
        if abs(dx) >= abs(dz):
            return "east" if dx >= 0.0 else "west"
        return "south" if dz >= 0.0 else "north"

    def _canonical_tile_key(self, col: int, row: int, ref_y: float) -> tuple[int, int, int]:
        """Return the canonical (col, row, elev) key matching maze.tiles in O(1)."""
        cands = self.maze.tile_keys_at_xz(col, row)
        if not cands:
            flr = 0 if ref_y < 0.05 else (1 if ref_y < 0.35 else 2)
            return (col, row, flr)
        if len(cands) == 1:
            return cands[0]
        tiles = self.maze.tiles
        for k in cands:
            if tiles[k].floor == "ramp":
                return k
        return min(cands, key=lambda k: abs(tiles[k].elevation_m - ref_y))

    def current_tile(self) -> tuple[int, int, int]:
        s = self.maze.settings.tile_size_m
        col = max(0, min(self.maze.cols - 1, int(self.x // s)))
        row = max(0, min(self.maze.rows - 1, int(self.z // s)))
        return self._canonical_tile_key(col, row, self.y)

    _SIDE_DELTA = {
        "north": (0, -1, math.pi, "south"),
        "east": (1, 0, math.pi * 0.5, "west"),
        "south": (0, 1, 0.0, "north"),
        "west": (-1, 0, -math.pi * 0.5, "east"),
    }

    def _update_map(self, force_scan: bool = False) -> None:
        tile = self.current_tile()
        self.visited_tiles.add(tile)
        if self._prev_tile is not None and self._prev_tile != tile:
            pt = self._prev_tile
            if abs(tile[0] - pt[0]) + abs(tile[1] - pt[1]) == 1:
                side_fwd = self._vec_to_cardinal(float(tile[0] - pt[0]), float(tile[1] - pt[1]))
                opp = self._SIDE_DELTA[side_fwd][3]
                self.discovered_open.setdefault(pt, set()).add(side_fwd)
                self.discovered_open.setdefault(tile, set()).add(opp)
        self._prev_tile = tile
        s = self.maze.settings.tile_size_m
        cx, cz = self.maze.tile_center_xz(tile[0], tile[1])
        if not force_scan and math.hypot(self.x - cx, self.z - cz) > s * 0.34:
            return
        # Only infer tile walls when aligned within ~18 deg of a cardinal axis
        nearest_card = round(self.yaw_rad / (math.pi * 0.5)) * (math.pi * 0.5)
        if abs(_wrap_angle(self.yaw_rad - nearest_card)) > 0.34:
            return
        w_set = self.discovered_walls.setdefault(tile, set())
        o_set = self.discovered_open.setdefault(tile, set())
        thresh = s * 0.65 - 0.072
        for ang_off, dist in (
            (0.0, self.tof_front),
            (math.pi * 0.5, self.tof_left),
            (-math.pi * 0.5, self.tof_right),
            (math.pi, self.tof_back),
        ):
            ang = nearest_card + ang_off
            side = self._vec_to_cardinal(math.sin(ang), math.cos(ang))
            dc, dr, _, opp_side = self._SIDE_DELTA[side]
            nc, nr, ne = tile[0] + dc, tile[1] + dr, tile[2]
            in_bounds = 0 <= nc < self.maze.cols and 0 <= nr < self.maze.rows
            if dist < thresh or not in_bounds:
                w_set.add(side)
                o_set.discard(side)
                if in_bounds:
                    self.discovered_walls.setdefault((nc, nr, ne), set()).add(opp_side)
                    self.discovered_open.setdefault((nc, nr, ne), set()).discard(opp_side)
            else:
                if side not in w_set:
                    nx_c, nz_c = self.maze.tile_center_xz(nc, nr)
                    cur_t = self.maze.tiles.get(tile)
                    if cur_t is not None and cur_t.floor == "ramp" and cur_t.ramp_direction is not None:
                        ref_y = cur_t.ramp_end_elevation_m if side == cur_t.ramp_direction else cur_t.elevation_m
                    else:
                        ref_y = self.y
                    ny_e = self.maze.elevation_at(nx_c, nz_c, ref_y=ref_y)
                    nb_key = self._canonical_tile_key(nc, nr, ny_e)
                    o_set.add(side)
                    self.discovered_open.setdefault(nb_key, set()).add(opp_side)

    def _resolve_open_neighbor(self, u: tuple[int, int, int], side: str) -> tuple[int, int, int]:
        dc, dr, _, _ = self._SIDE_DELTA[side]
        nc, nr = u[0] + dc, u[1] + dr
        u_tile = self.maze.tiles.get(u)
        if u_tile is not None and u_tile.floor == "ramp" and u_tile.ramp_direction is not None:
            ref_y = u_tile.ramp_end_elevation_m if side == u_tile.ramp_direction else u_tile.elevation_m
        elif u_tile is not None:
            ref_y = u_tile.elevation_m
        else:
            ref_y = 0.0 if u[2] == 0 else self.maze.settings.ramp_elevation_m
        nx_c, nz_c = self.maze.tile_center_xz(nc, nr)
        ny_e = self.maze.elevation_at(nx_c, nz_c, ref_y=ref_y)
        return self._canonical_tile_key(nc, nr, ny_e)

    def _bfs_path(
        self,
        start: tuple[int, int, int],
        targets: set[tuple[int, int, int]],
    ) -> list[tuple[int, int, int]]:
        """Shortest path on discovered_open from start to any tile in targets."""
        if start in targets:
            return [start]
        cur_card = self._vec_to_cardinal(math.sin(self.yaw_rad), math.cos(self.yaw_rad))
        sides_order = [cur_card] + [s for s in ("north", "east", "south", "west") if s != cur_card]
        q: deque[tuple[int, int, int]] = deque([start])
        parent: dict[tuple[int, int, int], tuple[int, int, int] | None] = {start: None}
        while q:
            u = q.popleft()
            open_sides = self.discovered_open.get(u, set())
            for side in sides_order:
                if side not in open_sides:
                    continue
                v = self._resolve_open_neighbor(u, side)
                if v in parent:
                    continue
                parent[v] = u
                if v in targets:
                    path = [v]
                    p = u
                    while p is not None:
                        path.append(p)
                        p = parent[p]
                    path.reverse()
                    return path
                if v in self.visited_tiles:
                    q.append(v)
        return []

    def _plan_frontier_step(self, cur_tile: tuple[int, int, int]) -> tuple[int, int, int] | None:
        """Choose next neighbor tile toward nearest unvisited frontier, or spawn when done."""
        frontiers: set[tuple[int, int, int]] = set()
        for vt in self.visited_tiles:
            for side in self.discovered_open.get(vt, set()):
                nb = self._resolve_open_neighbor(vt, side)
                if nb not in self.visited_tiles:
                    frontiers.add(nb)

        if frontiers:
            self.returning_to_start = False
            path = self._bfs_path(cur_tile, frontiers)
            if len(path) >= 2:
                self._nav_path = path
                return path[1]

        # No reachable unvisited tiles remain -> return to spawn
        self.returning_to_start = True
        spawn_tile = (self.maze.spawn.col, self.maze.spawn.row, 0)
        if cur_tile == spawn_tile:
            self.run_finished = True
            self._nav_path = [spawn_tile]
            return None
        path = self._bfs_path(cur_tile, {spawn_tile})
        if len(path) >= 2:
            self._nav_path = path
            return path[1]
        return None

    def record_mapped_victim(
        self,
        cam: str,
        label: str,
        sub_label: str = "",
        conf: float = 1.0,
        snapshot_bgr: object = None,
        ann_bgr: object = None,
        roi_bbox: tuple[float, float, float, float] | None = None,
        frame_wh: tuple[int, int] | None = None,
        fisheye: object = None,
        cam_pose: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Map a detection. With an ROI (``roi_bbox`` in raw-frame pixels, ``frame_wh``, ``fisheye``) the victim goes on
        the wall the ROI looks at (tile, wall side, position along the wall); without one on the robot's tile and the
        camera-side wall (legacy)."""
        from .victim_mapper import ALONG_TOL_M, locate_on_wall

        hit = None
        if roi_bbox is not None and frame_wh is not None and fisheye is not None:
            hit = locate_on_wall(self, cam, roi_bbox, frame_wh, fisheye, cam_pose)  # type: ignore[arg-type]
        if hit is not None:
            col, row, floor, wall_side, along = hit
            tile = (col, row, floor)
        else:
            along = None
            tile = self.current_tile()
            nearest_card = round(self.yaw_rad / (math.pi * 0.5)) * (math.pi * 0.5)
            ang_off = math.pi * 0.5 if cam == "left" else -math.pi * 0.5
            ang = nearest_card + ang_off
            wall_side = self._vec_to_cardinal(math.sin(ang), math.cos(ang))
        # Deduplicate by (tile, wall_side, position along the wall): update if higher conf or sub_label arrives
        for rec in self.mapped_victims:
            if rec["col"] == tile[0] and rec["row"] == tile[1] and rec["wall_side"] == wall_side:
                ra = rec.get("along")
                if (ra is None) != (along is None) or (along is not None and abs(float(ra) - along) > ALONG_TOL_M):
                    continue
                if conf >= rec["conf"]:
                    rec["label"] = label
                    rec["conf"] = conf
                    rec["pose"] = (self.x, self.y, self.z, self.yaw_rad)
                    if along is not None:
                        rec["along"] = along
                    if snapshot_bgr is not None:
                        rec["snapshot_bgr"] = snapshot_bgr
                    if ann_bgr is not None:
                        rec["ann_bgr"] = ann_bgr
                if sub_label:
                    rec["sub_label"] = sub_label
                return
        self.mapped_victims.append({
            "col": tile[0],
            "row": tile[1],
            "floor": tile[2],
            "wall_side": wall_side,
            "along": along,
            "label": label,
            "sub_label": sub_label,
            "conf": round(float(conf), 3),
            "sim_time_s": round(self._sim_time, 2),
            "cam": cam,
            "pose": (self.x, self.y, self.z, self.yaw_rad),
            "snapshot_bgr": snapshot_bgr,
            "ann_bgr": ann_bgr,
        })

    def clear_map(self) -> None:
        self.visited_tiles.clear()
        self.discovered_walls.clear()
        self.discovered_open.clear()
        self.mapped_victims.clear()
        self.path_trail.clear()
        self.returning_to_start = False
        self.run_finished = False
        self._nav_target_tile = None
        self._nav_path.clear()
        self._prev_tile = None

    def debug_map_lines(self) -> list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]]:
        """Return 3D line segments visualizing visited tiles, ToF-discovered walls, and mapped victims."""
        segs: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
        s = self.maze.settings.tile_size_m
        wh = self.maze.settings.wall_height_m
        vis_col = (0.20, 0.85, 0.45)
        wall_col = (0.10, 0.90, 1.00)
        vic_col = (0.95, 0.25, 0.80)

        for col, row, elev in self.visited_tiles:
            tile = self.maze.tiles.get((col, row, elev))
            y0 = (tile.elevation_m if tile is not None else elev * wh) + 0.004
            x0, x1 = col * s + 0.02, (col + 1) * s - 0.02
            z0, z1 = row * s + 0.02, (row + 1) * s - 0.02
            p_nw = np.array([x0, y0, z0], dtype=np.float32)
            p_ne = np.array([x1, y0, z0], dtype=np.float32)
            p_se = np.array([x1, y0, z1], dtype=np.float32)
            p_sw = np.array([x0, y0, z1], dtype=np.float32)
            segs.extend([(p_nw, p_ne, vis_col), (p_ne, p_se, vis_col), (p_se, p_sw, vis_col), (p_sw, p_nw, vis_col)])

        for (col, row, elev), sides in self.discovered_walls.items():
            tile = self.maze.tiles.get((col, row, elev))
            yw = (tile.elevation_m if tile is not None else elev * wh) + 0.028
            x0, x1 = col * s + 0.015, (col + 1) * s - 0.015
            z0, z1 = row * s + 0.015, (row + 1) * s - 0.015
            if "north" in sides:
                segs.append((np.array([x0, yw, z0], dtype=np.float32), np.array([x1, yw, z0], dtype=np.float32), wall_col))
            if "south" in sides:
                segs.append((np.array([x0, yw, z1], dtype=np.float32), np.array([x1, yw, z1], dtype=np.float32), wall_col))
            if "west" in sides:
                segs.append((np.array([x0, yw, z0], dtype=np.float32), np.array([x0, yw, z1], dtype=np.float32), wall_col))
            if "east" in sides:
                segs.append((np.array([x1, yw, z0], dtype=np.float32), np.array([x1, yw, z1], dtype=np.float32), wall_col))

        for mv in self.mapped_victims:
            col, row, elev = int(mv["col"]), int(mv["row"]), int(mv.get("floor", 0))
            tile = self.maze.tiles.get((col, row, elev))
            yb = (tile.elevation_m if tile is not None else elev * wh) + 0.01
            cx = (col + 0.5) * s
            cz = (row + 0.5) * s
            side = str(mv.get("wall_side", "north"))
            off = s * 0.40
            if side == "north":
                cz -= off
            elif side == "south":
                cz += off
            elif side == "east":
                cx += off
            elif side == "west":
                cx -= off
            p_lo = np.array([cx, yb, cz], dtype=np.float32)
            p_hi = np.array([cx, yb + 0.20, cz], dtype=np.float32)
            segs.append((p_lo, p_hi, vic_col))
            segs.append((p_hi + np.array([-0.03, 0.0, 0.0], dtype=np.float32), p_hi + np.array([0.03, 0.0, 0.0], dtype=np.float32), vic_col))
            segs.append((p_hi + np.array([0.0, 0.0, -0.03], dtype=np.float32), p_hi + np.array([0.0, 0.0, 0.03], dtype=np.float32), vic_col))
        return segs

    def map_stats(self) -> dict[str, float | int]:
        total_tiles = max(1, len(self.maze.tiles))
        visited = len(self.visited_tiles)
        cov = min(100.0, 100.0 * visited / total_tiles)
        wall_checks = 0
        wall_correct = 0
        for key, disc_sides in self.discovered_walls.items():
            t = self.maze.tiles.get(key)
            if t is None:
                continue
            gt_walls = set(t.walls.keys()) if isinstance(t.walls, dict) else set()
            for side in ("north", "east", "south", "west"):
                gt_has = bool(t.walls.get(side, False)) if isinstance(t.walls, dict) else (side in gt_walls)
                disc_has = side in disc_sides
                wall_checks += 1
                if gt_has == disc_has:
                    wall_correct += 1
        wall_acc = (100.0 * wall_correct / wall_checks) if wall_checks > 0 else 0.0
        return {
            "visited_tiles": visited,
            "total_tiles": total_tiles,
            "coverage_pct": cov,
            "wall_accuracy_pct": wall_acc,
            "mapped_victims": len(self.mapped_victims),
        }

    def _resolve_collisions(self) -> None:
        self._wall_grid.ensure_synced(self.wall_aabbs)
        r = self.radius
        r2 = r * r
        wh = self.maze.settings.wall_height_m
        nearby = self._wall_grid.query_aabb(self.x - r, self.x + r, self.z - r, self.z + r)
        for w in nearby:
            if self.y + 0.04 >= w.elevation_y + wh or self.y + 0.10 <= w.elevation_y:
                continue
            closest_x = max(w.min_x, min(self.x, w.max_x))
            closest_z = max(w.min_z, min(self.z, w.max_z))
            dx = self.x - closest_x
            dz = self.z - closest_z
            dist2 = dx * dx + dz * dz
            if dist2 < r2:
                dist = math.sqrt(dist2)
                if dist > 1e-6:
                    push = r - dist
                    self.x += (dx / dist) * push
                    self.z += (dz / dist) * push
                else:
                    self.x += r * 0.5

        max_x = self.maze.cols * self.maze.settings.tile_size_m - r
        max_z = self.maze.rows * self.maze.settings.tile_size_m - r
        self.x = max(r, min(max_x, self.x))
        self.z = max(r, min(max_z, self.z))

    def debug_rays(
        self,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], tuple[np.ndarray, np.ndarray]]:
        """Return 7 ToF ray segments (2 front, 2 left, 2 right, 1 back) and desired-heading arrow."""
        y_ray = self.y + 0.068
        rays_spec = [
            (0.0, 0.040, 0.072, self.tof_front_left),
            (0.0, -0.040, 0.072, self.tof_front_right),
            (math.pi * 0.5, 0.072, 0.048, self.tof_left_front),
            (math.pi * 0.5, 0.072, -0.048, self.tof_left_rear),
            (-math.pi * 0.5, -0.072, 0.048, self.tof_right_front),
            (-math.pi * 0.5, -0.072, -0.048, self.tof_right_rear),
            (math.pi, 0.0, -0.072, self.tof_back),
        ]
        tof_segments: list[tuple[np.ndarray, np.ndarray, float]] = []
        for ang_off, l_side, l_fwd, dist in rays_spec:
            ox, oz = self._tof_world_origin(l_side, l_fwd)
            orig = np.array([ox, y_ray, oz], dtype=np.float32)
            ang = self.yaw_rad + ang_off
            end = np.array(
                [ox + math.sin(ang) * dist, y_ray, oz + math.cos(ang) * dist],
                dtype=np.float32,
            )
            tof_segments.append((orig, end, dist))

        y_arrow = self.y + 0.115
        arrow_orig = np.array([self.x, y_arrow, self.z], dtype=np.float32)
        arrow_len = 0.22
        arrow_tip = np.array(
            [
                self.x + math.sin(self.desired_yaw) * arrow_len,
                y_arrow,
                self.z + math.cos(self.desired_yaw) * arrow_len,
            ],
            dtype=np.float32,
        )
        return tof_segments, (arrow_orig, arrow_tip)

    def model_matrix(self) -> np.ndarray:
        return mat4_translate(self.x, self.y, self.z) @ mat4_rotate_y(self.yaw_rad) @ mat4_rotate_x(
            self.pitch_rad
        )

    def _basis_vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (left, up, forward) unit vectors in world space."""
        rot = mat4_rotate_y(self.yaw_rad) @ mat4_rotate_x(self.pitch_rad)
        fwd = (rot @ np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))[:3]
        up = (rot @ np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))[:3]
        left = (rot @ np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))[:3]
        return left, up, fwd

    def side_cameras_and_leds(
        self,
    ) -> tuple[
        np.ndarray, np.ndarray,
        np.ndarray, np.ndarray,
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
    ]:
        """Return (left_pos, left_rot, right_pos, right_rot, led_pos_pair, led_dir_pair)."""
        left_vec, up_vec, _ = self._basis_vectors()
        base = np.array([self.x, self.y, self.z], dtype=np.float32)

        cam_h = 0.070
        cam_off = 0.075
        left_pos = base + left_vec * cam_off + up_vec * cam_h
        right_pos = base - left_vec * cam_off + up_vec * cam_h

        def make_cam_rot(cam_fwd: np.ndarray) -> np.ndarray:
            cam_right = np.cross(cam_fwd, up_vec)
            cam_right /= max(float(np.linalg.norm(cam_right)), 1e-6)
            cam_up = np.cross(cam_right, cam_fwd)
            cam_up /= max(float(np.linalg.norm(cam_up)), 1e-6)
            return np.column_stack([cam_right, cam_up, cam_fwd]).astype(np.float32)

        left_rot = make_cam_rot(left_vec)
        right_rot = make_cam_rot(-left_vec)

        led_h = 0.052
        led_off = 0.082
        led_pos = (
            base + left_vec * led_off + up_vec * led_h,
            base - left_vec * led_off + up_vec * led_h,
        )
        led_dir = (left_vec, -left_vec)
        return left_pos, left_rot, right_pos, right_rot, led_pos, led_dir
