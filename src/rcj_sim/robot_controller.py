"""Robot kinematics, ToF raycasting, PID wall-following with 90-deg turns, and debug rays."""

from __future__ import annotations
from collections import Counter, deque
from dataclasses import dataclass, field
import math
import numpy as np
from .math3d import mat4_rotate_x, mat4_rotate_y, mat4_translate
from .maze_schema import MazeData
from .mesh_builder import WallAABB


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _ray_aabb_2d(
    ox: float, oz: float, dx: float, dz: float, w: WallAABB, max_range: float
) -> float:
    """2D ray-AABB intersection distance, or max_range if no hit."""
    tmin = 0.0
    tmax = max_range

    for o, d, bmin, bmax in (
        (ox, dx, w.min_x, w.max_x),
        (oz, dz, w.min_z, w.max_z),
    ):
        if abs(d) < 1e-8:
            if o < bmin or o > bmax:
                return max_range
        else:
            inv_d = 1.0 / d
            t1 = (bmin - o) * inv_d
            t2 = (bmax - o) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return max_range
    return tmin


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
    _nav_target_tile: tuple[int, int, int] | None = field(default=None, init=False)
    _nav_path: list[tuple[int, int, int]] = field(default_factory=list, init=False)
    _prev_tile: tuple[int, int, int] | None = field(default=None, init=False)
    _stall_timer_s: float = field(default=0.0, init=False)
    _stall_ref_x: float = field(default=0.0, init=False)
    _stall_ref_z: float = field(default=0.0, init=False)
    replay_frames: list[ReplayFrame] = field(default_factory=list, init=False)
    _last_replay_t: float = field(default=-1.0, init=False)

    def __post_init__(self) -> None:
        self.reset_to_spawn()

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
        self.returning_to_start = False
        self.run_finished = False
        self._nav_target_tile = None
        self._nav_path.clear()
        self._prev_tile = None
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
        ox, oz = self._tof_world_origin(local_side, local_fwd)
        ang = self.yaw_rad + angle_offset_rad
        dx = math.sin(ang)
        dz = math.cos(ang)
        best = max_range
        y_tof = self.y + 0.068
        wh = self.maze.settings.wall_height_m
        for w in self.wall_aabbs:
            if y_tof < w.elevation_y - 0.01 or y_tof > w.elevation_y + wh - 0.01:
                continue
            d = _ray_aabb_2d(ox, oz, dx, dz, w, best)
            if d < best:
                best = d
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
        d_front = self.tof_front
        d_left = self.tof_left
        d_right = self.tof_right
        side_mount = 0.072

        if self._turning:
            self._stall_timer_s = 0.0
            self.nav_state = "TURN"
            self.desired_yaw = self._turn_target_yaw
            err = _wrap_angle(self._turn_target_yaw - self.yaw_rad)
            if abs(err) < 0.035:
                self._turning = False
                self._pid_integral = 0.0
                self._pid_prev_err = 0.0
                return 0.0, 0.0
            ang_vel = max(-2.4, min(2.4, err * 4.5))
            return 0.0, ang_vel

        # Front sensors are mounted at +0.072m forward; turn when ~0.085m from sensor (~0.157m from center)
        if d_front < 0.085:
            self._turning = True
            self.nav_state = "TURN"
            base_cardinal = round(self.yaw_rad / (math.pi * 0.5)) * (math.pi * 0.5)
            open_thresh = self.maze.settings.tile_size_m * 0.68 - side_mount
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
            self._turn_target_yaw = _wrap_angle(base_cardinal + delta)
            self.desired_yaw = self._turn_target_yaw
            return 0.0, 0.0

        self.nav_state = "FOLLOW"
        target_side = self.maze.settings.tile_size_m * 0.5 - side_mount
        wall_thresh = self.maze.settings.tile_size_m * 0.78 - side_mount
        offset_m = self.pid.wall_offset_cm * 0.01

        has_left = d_left < wall_thresh
        has_right = d_right < wall_thresh
        ang_align = 0.0
        if self.has_left_wall():
            ang_align += (self.tof_left_front - self.tof_left_rear) * 1.6
        if self.has_right_wall():
            ang_align += (self.tof_right_rear - self.tof_right_front) * 1.6
        if self.has_left_wall() and self.has_right_wall():
            ang_align *= 0.5

        if has_left and has_right:
            error = (d_left - d_right) * 0.5 + ang_align + offset_m
        elif has_right:
            error = (target_side - d_right) + ang_align + offset_m
        elif has_left:
            error = (d_left - target_side) + ang_align + offset_m
        else:
            # Open intersection: gently hold nearest 90-degree cardinal heading
            base_cardinal = round(self.yaw_rad / (math.pi * 0.5)) * (math.pi * 0.5)
            error = _wrap_angle(base_cardinal - self.yaw_rad) * 0.25 + offset_m

        self.last_pid_error = error
        self._pid_integral = max(-0.20, min(0.20, self._pid_integral + error * dt))
        deriv = (error - self._pid_prev_err) / max(dt, 1e-4)
        self._pid_prev_err = error

        ang_vel = (
            self.pid.kp * error
            + self.pid.ki * self._pid_integral
            + self.pid.kd * deriv
        )
        wobble = self.pid.wobble_amp * math.sin(self._sim_time * 4.5)
        ang_vel += self.pid.steering_bias + wobble
        ang_vel = max(-2.2, min(2.2, ang_vel))

        self.desired_yaw = _wrap_angle(self.yaw_rad + max(-0.85, min(0.85, ang_vel * 0.38)))
        lin_vel = self.pid.target_speed * max(0.35, 1.0 - min(abs(ang_vel), 1.5) * 0.32)
        return lin_vel, ang_vel

    def update(self, dt: float, forward_in: float, turn_in: float) -> None:
        dt = min(dt, 0.05)
        self._sim_time += dt
        self._sample_all_tofs()

        if self.victim_signal.signaling:
            self.nav_state = f"VICTIM:{self.victim_signal.signal_label.upper()}"
            return

        if self.auto_explore:
            if self.explore_mode == "frontier":
                lin_vel, ang_vel = self._compute_frontier_drive(dt)
            else:
                lin_vel, ang_vel = self._compute_pid_drive(dt)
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
        """Return the canonical (col, row, elev) key matching maze.tiles without splitting ramps."""
        cands = [k for k in self.maze.tiles if k[0] == col and k[1] == row]
        for k in cands:
            if self.maze.tiles[k].floor == "ramp":
                return k
        if len(cands) == 1:
            return cands[0]
        if len(cands) > 1:
            return min(cands, key=lambda k: abs(self.maze.tiles[k].elevation_m - ref_y))
        flr = 0 if ref_y < 0.05 else (1 if ref_y < 0.35 else 2)
        return (col, row, flr)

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

    def _compute_frontier_drive(self, dt: float) -> tuple[float, float]:
        """Explore all reachable tiles via ToF-frontier BFS, then return to start and stop."""
        if self.run_finished:
            self.nav_state = "FINISHED"
            return 0.0, 0.0

        if self._turning:
            self._stall_timer_s = 0.0
            self.nav_state = "TURN"
            self.desired_yaw = self._turn_target_yaw
            err = _wrap_angle(self._turn_target_yaw - self.yaw_rad)
            if abs(err) < 0.035:
                self._turning = False
                self._pid_integral = 0.0
                self._pid_prev_err = 0.0
                self._update_map(force_scan=True)
                return 0.0, 0.0
            ang_vel = max(-2.6, min(2.6, err * 4.8))
            return 0.0, ang_vel

        cur_tile = self.current_tile()
        s = self.maze.settings.tile_size_m
        cx_cur, cz_cur = self.maze.tile_center_xz(cur_tile[0], cur_tile[1])
        at_cur_center = math.hypot(self.x - cx_cur, self.z - cz_cur) < 0.060

        need_replan = self._nav_target_tile is None
        stalled = False
        if math.hypot(self.x - self._stall_ref_x, self.z - self._stall_ref_z) > 0.012:
            self._stall_ref_x, self._stall_ref_z = self.x, self.z
            self._stall_timer_s = 0.0
        else:
            self._stall_timer_s += dt
            if self._stall_timer_s > 1.1:
                stalled = True
                self._stall_timer_s = 0.0

        if self._nav_target_tile is not None:
            tx, tz = self.maze.tile_center_xz(self._nav_target_tile[0], self._nav_target_tile[1])
            if math.hypot(self.x - tx, self.z - tz) < 0.052:
                need_replan = True
        if self.tof_front < 0.085 and not self._turning:
            # Wall ahead: record wall only if we haven't already traversed that passage
            card = self._vec_to_cardinal(math.sin(self.yaw_rad), math.cos(self.yaw_rad))
            if card not in self.discovered_open.get(cur_tile, set()):
                self.discovered_walls.setdefault(cur_tile, set()).add(card)
            need_replan = True

        if need_replan and (at_cur_center or self._nav_target_tile is None or self.tof_front < 0.085 or stalled):
            self._update_map(force_scan=True)
            next_t = self._plan_frontier_step(cur_tile)
            if self.run_finished:
                self.nav_state = "FINISHED"
                return 0.0, 0.0
            if next_t is None:
                # Re-center if temporarily boxed in
                return -self.pid.target_speed * 0.5, 0.8
            self._nav_target_tile = next_t
            dx_t = next_t[0] - cur_tile[0]
            dz_t = next_t[1] - cur_tile[1]
            target_yaw = math.atan2(dx_t, dz_t)
            if abs(_wrap_angle(target_yaw - self.yaw_rad)) > 0.35:
                self._turning = True
                self._turn_target_yaw = target_yaw
                self.nav_state = "TURN"
                return 0.0, 0.0

        # Drive toward _nav_target_tile using corridor PID + target-center steering
        self.nav_state = "RETURN" if self.returning_to_start else "EXPLORE"
        target_t = self._nav_target_tile or cur_tile
        tx, tz = self.maze.tile_center_xz(target_t[0], target_t[1])
        heading_to_t = math.atan2(tx - self.x, tz - self.z)
        heading_err = _wrap_angle(heading_to_t - self.yaw_rad)

        side_mount = 0.072
        target_side = s * 0.5 - side_mount
        wall_thresh = s * 0.78 - side_mount
        d_left, d_right = self.tof_left, self.tof_right
        has_left = d_left < wall_thresh
        has_right = d_right < wall_thresh
        ang_align = 0.0
        if self.has_left_wall():
            ang_align += (self.tof_left_front - self.tof_left_rear) * 1.4
        if self.has_right_wall():
            ang_align += (self.tof_right_rear - self.tof_right_front) * 1.4
        if has_left and has_right:
            corridor_err = (d_left - d_right) * 0.45 + ang_align
        elif has_right:
            corridor_err = (target_side - d_right) + ang_align
        elif has_left:
            corridor_err = (d_left - target_side) + ang_align
        else:
            corridor_err = 0.0

        error = heading_err * 0.55 + corridor_err * 0.65
        self.last_pid_error = error
        self._pid_integral = max(-0.20, min(0.20, self._pid_integral + error * dt))
        deriv = (error - self._pid_prev_err) / max(dt, 1e-4)
        self._pid_prev_err = error
        ang_vel = max(-2.4, min(2.4, self.pid.kp * error + self.pid.ki * self._pid_integral + self.pid.kd * deriv))
        self.desired_yaw = _wrap_angle(self.yaw_rad + max(-0.85, min(0.85, ang_vel * 0.38)))
        lin_vel = self.pid.target_speed * max(0.35, 1.0 - min(abs(ang_vel), 1.5) * 0.30)
        return lin_vel, ang_vel

    def record_mapped_victim(
        self,
        cam: str,
        label: str,
        sub_label: str = "",
        conf: float = 1.0,
        snapshot_bgr: object = None,
        ann_bgr: object = None,
    ) -> None:
        tile = self.current_tile()
        nearest_card = round(self.yaw_rad / (math.pi * 0.5)) * (math.pi * 0.5)
        ang_off = math.pi * 0.5 if cam == "left" else -math.pi * 0.5
        ang = nearest_card + ang_off
        wall_side = self._vec_to_cardinal(math.sin(ang), math.cos(ang))
        # Deduplicate by (tile, wall_side): update if higher conf or sub_label arrives
        for rec in self.mapped_victims:
            if rec["col"] == tile[0] and rec["row"] == tile[1] and rec["wall_side"] == wall_side:
                if conf >= rec["conf"]:
                    rec["label"] = label
                    rec["conf"] = conf
                    rec["pose"] = (self.x, self.y, self.z, self.yaw_rad)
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
        self.returning_to_start = False
        self.run_finished = False
        self._nav_target_tile = None
        self._nav_path.clear()
        self._prev_tile = None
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
        r = self.radius
        wh = self.maze.settings.wall_height_m
        for w in self.wall_aabbs:
            if self.y + 0.04 >= w.elevation_y + wh or self.y + 0.10 <= w.elevation_y:
                continue
            closest_x = max(w.min_x, min(self.x, w.max_x))
            closest_z = max(w.min_z, min(self.z, w.max_z))
            dx = self.x - closest_x
            dz = self.z - closest_z
            dist2 = dx * dx + dz * dz
            if dist2 < r * r:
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
