"""QOpenGLWidget hosting ModernGL AppContext + Floating Glass Drive/Playback Pill."""

from __future__ import annotations

import math
from pathlib import Path
import time

import moderngl
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QWidget

from ..core.app_context import AppContext
from ..core.math3d import mat4_look_at, mat4_perspective
from ..core.maze_schema import MazeData, load_maze
from ..vision.gl_interop import read_gl_texture_bgr


class Viewport3DWidget(QOpenGLWidget):
    """Real-time 3D ModernGL viewport with Orbit camera, Dual Fisheye rig, and Floating Drive Pill."""

    engine_ready = Signal(object)  # emits AppContext
    telemetry_updated = Signal(float, object)  # emits (fps, robot)
    fisheye_updated = Signal(object, object)  # emits (left_bgr, right_bgr)

    def __init__(
        self,
        root_dir: Path,
        maze_path: Path,
        calib_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.root_dir = root_dir
        self.maze_path = maze_path
        self.calib_path = calib_path

        self.ctx: moderngl.Context | None = None
        self.app: AppContext | None = None
        self._up_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        self.follow_robot = False
        self.show_debug_rays = True
        self.show_3d_map = False
        self.sim_speed = 1.0
        self.wall_preset_idx = 0
        self.alu_preset_idx = 0
        self.floor_preset_idx = 0

        self._dragging_btn: Qt.MouseButton | None = None
        self._last_pos = (0.0, 0.0)
        self._pressed_keys: set[int] = set()
        self._prev_time = time.perf_counter()
        self._fps_smooth = 60.0
        self._last_fisheye_emit = 0.0
        self._scene_dirty = True

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)

        # Floating translucent glass Drive/Playback Pill overlaid at bottom-center
        self._pill = QFrame(self)
        self._pill.setObjectName("FloatingPill")
        pill_lay = QHBoxLayout(self._pill)
        pill_lay.setContentsMargins(12, 6, 12, 6)
        pill_lay.setSpacing(8)

        self.btn_auto = QPushButton("▶ Auto")
        self.btn_auto.setObjectName("PillBtn")
        self.btn_auto.setCheckable(True)
        self.btn_auto.clicked.connect(self._on_toggle_auto)
        pill_lay.addWidget(self.btn_auto)

        self.btn_reset = QPushButton("↺ Reset")
        self.btn_reset.setObjectName("PillBtn")
        self.btn_reset.clicked.connect(self.reset_robot)
        pill_lay.addWidget(self.btn_reset)

        self.btn_blink = QPushButton("⚡ Blink")
        self.btn_blink.setObjectName("PillBtn")
        self.btn_blink.setCheckable(True)
        self.btn_blink.setChecked(True)
        self.btn_blink.clicked.connect(self._on_toggle_blink)
        pill_lay.addWidget(self.btn_blink)

        self.btn_follow = QPushButton("◎ Follow")
        self.btn_follow.setObjectName("PillBtn")
        self.btn_follow.setCheckable(True)
        self.btn_follow.clicked.connect(self._on_toggle_follow)
        pill_lay.addWidget(self.btn_follow)

        self.btn_center = QPushButton("⊡ Center")
        self.btn_center.setObjectName("PillBtn")
        self.btn_center.clicked.connect(self.center_camera)
        pill_lay.addWidget(self.btn_center)

        self._lbl_spd = QLabel("1x")
        self._lbl_spd.setObjectName("MonoLabel")
        self._lbl_spd.setFixedWidth(26)
        pill_lay.addWidget(self._lbl_spd)

        self.sld_speed = QSlider(Qt.Orientation.Horizontal)
        self.sld_speed.setRange(1, 20)
        self.sld_speed.setValue(1)
        self.sld_speed.setFixedWidth(84)
        self.sld_speed.valueChanged.connect(self._on_speed_changed)
        pill_lay.addWidget(self.sld_speed)

        self._pill.adjustSize()

        # Frame timer (60 Hz when active, skips heavy passes when static)
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    def mark_dirty(self) -> None:
        self._scene_dirty = True
        self.update()

    def _reposition_pill(self) -> None:
        self._pill.adjustSize()
        pw = min(self._pill.sizeHint().width(), max(280, self.width() - 24))
        ph = self._pill.sizeHint().height()
        self._pill.setGeometry(
            (self.width() - pw) // 2,
            max(10, self.height() - ph - 16),
            pw,
            ph,
        )

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._reposition_pill()

    def initializeGL(self) -> None:
        self.ctx = moderngl.create_context()
        maze = load_maze(self.maze_path)
        self.app = AppContext(self.ctx, self.root_dir, maze, calib_path=self.calib_path)
        self.app.rebuild_scene(
            maze,
            floor_preset_idx=self.floor_preset_idx,
            wall_preset_idx=self.wall_preset_idx,
            alu_preset_idx=self.alu_preset_idx,
            reset_robot=True,
        )
        self._scene_dirty = True
        self.engine_ready.emit(self.app)

    def rebuild_from_current_maze(self, reset_robot: bool = False) -> None:
        if self.app is None:
            return
        self.makeCurrent()
        try:
            self.app.rebuild_scene(
                self.app.maze,
                floor_preset_idx=self.floor_preset_idx,
                wall_preset_idx=self.wall_preset_idx,
                alu_preset_idx=self.alu_preset_idx,
                reset_robot=reset_robot,
            )
            self._scene_dirty = True
        finally:
            self.doneCurrent()
        self.update()

    def load_maze_path(self, path: Path) -> str:
        if self.app is None:
            return ""
        self.makeCurrent()
        try:
            status = self.app.load_maze_file(
                path,
                floor_preset_idx=self.floor_preset_idx,
                wall_preset_idx=self.wall_preset_idx,
                alu_preset_idx=self.alu_preset_idx,
            )
            self._scene_dirty = True
        finally:
            self.doneCurrent()
        self.update()
        return status

    def apply_material_presets(self, wall_idx: int, alu_idx: int, floor_idx: int) -> None:
        self.wall_preset_idx = wall_idx
        self.alu_preset_idx = alu_idx
        self.floor_preset_idx = floor_idx
        if self.app is None:
            return
        self.makeCurrent()
        try:
            if self.app.wall_item is not None:
                self.app.wall_item.material = self.app.get_wall_mat(wall_idx)
            if self.app.posts_item is not None:
                self.app.posts_item.material = self.app.get_alu_mat(alu_idx)
            if self.app.white_floor_item is not None:
                self.app.white_floor_item.material = self.app.get_floor_mat(floor_idx)
            self._scene_dirty = True
        finally:
            self.doneCurrent()
        self.update()

    def _on_toggle_auto(self, checked: bool) -> None:
        if self.app is not None:
            self.app.robot.auto_explore = checked
            self.btn_auto.setText("⏸ Driving" if checked else "▶ Auto")
            self._scene_dirty = True

    def _on_toggle_blink(self, checked: bool) -> None:
        if self.app is not None:
            self.app.robot.victim_signal.cfg.enabled = checked
            if not checked:
                self.app.robot.victim_signal.signaling = False
                self.app.robot.victim_signal.signal_timer_s = 0.0

    def _on_toggle_follow(self, checked: bool) -> None:
        self.follow_robot = checked
        self._scene_dirty = True

    def _on_speed_changed(self, val: int) -> None:
        self.sim_speed = float(val)
        self._lbl_spd.setText(f"{val}x")

    def reset_robot(self) -> None:
        if self.app is not None:
            self.app.robot.reset_to_spawn()
            self._scene_dirty = True
            self.update()

    def center_camera(self) -> None:
        self.follow_robot = False
        self.btn_follow.setChecked(False)
        if self.app is not None:
            self.app.orbit.center_on_maze(self.app.maze, reset_distance=True)
            self._scene_dirty = True
            self.update()

    def _on_tick(self) -> None:
        if self.app is None:
            return
        now = time.perf_counter()
        dt = max(1e-4, min(0.08, now - self._prev_time))
        self._prev_time = now
        self._fps_smooth = self._fps_smooth * 0.9 + (1.0 / dt) * 0.1

        fwd_in = 0.0
        turn_in = 0.0
        if Qt.Key.Key_W in self._pressed_keys or Qt.Key.Key_Up in self._pressed_keys:
            fwd_in += 1.0
        if Qt.Key.Key_S in self._pressed_keys or Qt.Key.Key_Down in self._pressed_keys:
            fwd_in -= 1.0
        if Qt.Key.Key_A in self._pressed_keys or Qt.Key.Key_Left in self._pressed_keys:
            turn_in += 1.0
        if Qt.Key.Key_D in self._pressed_keys or Qt.Key.Key_Right in self._pressed_keys:
            turn_in -= 1.0

        robot = self.app.robot
        moving = robot.auto_explore or fwd_in != 0.0 or turn_in != 0.0 or robot.victim_signal.signaling
        if moving:
            spd_mult = max(1.0, self.sim_speed) if robot.auto_explore else 1.0
            total_sim_dt = dt * spd_mult
            n_sub = max(1, min(25, int(math.ceil(total_sim_dt / 0.025))))
            sub_dt = total_sim_dt / n_sub
            for _ in range(n_sub):
                robot.update(sub_dt, fwd_in, turn_in)
            self._scene_dirty = True

        if self._scene_dirty:
            self.update()

        self.telemetry_updated.emit(self._fps_smooth, robot)

    def paintGL(self) -> None:
        if self.app is None or self.ctx is None:
            return
        dpr = self.devicePixelRatioF()
        pw = max(64, int(round(self.width() * dpr)))
        ph = max(64, int(round(self.height() * dpr)))

        robot = self.app.robot
        robot_model = robot.model_matrix()
        l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = robot.side_cameras_and_leds()

        if self._scene_dirty:
            self.app.renderer.begin_frame(self.app.lighting, led_pos=led_pos, led_dir=led_dir)
            self.app.renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=self.app.lighting)
            self.app.rig.render(
                renderer=self.app.renderer,
                left_pos=l_pos,
                left_rot=l_rot,
                right_pos=r_pos,
                right_rot=r_rot,
                robot_model=robot_model,
                led_pos=led_pos,
                led_dir=led_dir,
                lighting=self.app.lighting,
                params=self.app.fisheye,
            )
            now = time.perf_counter()
            if now - self._last_fisheye_emit >= 0.055:
                self._last_fisheye_emit = now
                lb, lok = self.app.rig.read_bgr_async("left")
                rb, rok = self.app.rig.read_bgr_async("right")
                if not lok or lb is None:
                    lb = read_gl_texture_bgr(self.app.rig.left.out_tex)
                if not rok or rb is None:
                    rb = read_gl_texture_bgr(self.app.rig.right.out_tex)
                self.fisheye_updated.emit(lb, rb)
            self._scene_dirty = False

        if self.follow_robot:
            self.app.orbit.target = np.array([robot.x, robot.y + 0.05, robot.z], dtype=np.float32)

        qt_fbo = self.ctx.detect_framebuffer()
        aspect = pw / max(ph, 1)
        cam_pos = self.app.orbit.position()
        view = mat4_look_at(cam_pos, self.app.orbit.target, self._up_vec)
        proj = mat4_perspective(48.0, aspect, 0.03, 25.0)
        vp_main = proj @ view
        self.app.renderer.render_scene(
            fbo=qt_fbo,
            viewport=(0, 0, pw, ph),
            vp_matrix=vp_main,
            cam_pos=cam_pos,
            robot_model=robot_model,
            led_pos=led_pos,
            led_dir=led_dir,
            lighting=self.app.lighting,
            include_robot=True,
        )

        if self.show_debug_rays or self.show_3d_map:
            qt_fbo.use()
            self.ctx.viewport = (0, 0, pw, ph)
            segs: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]] = []
            if self.show_3d_map:
                segs.extend(robot.debug_map_lines())
            if self.show_debug_rays:
                tof_segs, (arr_orig, arr_tip) = robot.debug_rays()
                for p0, p1, dist in tof_segs:
                    col = (1.0, 0.25, 0.15) if dist < 0.16 else (0.15, 0.90, 1.0)
                    segs.append((p0, p1, col))
                segs.append((arr_orig, arr_tip, (0.25, 1.0, 0.25)))
            if segs:
                self.app.debug_lines.render(vp_main, segs)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self._dragging_btn = event.button()
            p = event.position()
            self._last_pos = (p.x(), p.y())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging_btn is None or self.app is None:
            return
        p = event.position()
        dx = p.x() - self._last_pos[0]
        dy = p.y() - self._last_pos[1]
        self._last_pos = (p.x(), p.y())
        orbit = self.app.orbit
        if self._dragging_btn == Qt.MouseButton.LeftButton:
            orbit.yaw -= dx * 0.006
            orbit.pitch = max(0.15, min(1.48, orbit.pitch + dy * 0.006))
        elif self._dragging_btn == Qt.MouseButton.RightButton:
            pan_scale = orbit.distance * 0.0014
            rx, rz = math.cos(orbit.yaw), -math.sin(orbit.yaw)
            fx, fz = -math.sin(orbit.yaw), -math.cos(orbit.yaw)
            orbit.target[0] -= (dx * rx - dy * fx) * pan_scale
            orbit.target[2] -= (dx * rz - dy * fz) * pan_scale
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging_btn = None

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.app is not None:
            delta = event.angleDelta().y() / 120.0
            self.app.orbit.zoom(delta)
            self.update()

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.btn_auto.setChecked(not self.btn_auto.isChecked())
            self._on_toggle_auto(self.btn_auto.isChecked())
            return
        self._pressed_keys.add(event.key())
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # type: ignore[override]
        self._pressed_keys.discard(event.key())
        super().keyReleaseEvent(event)

    def cleanup_gl(self) -> None:
        self._timer.stop()
        if self.app is not None:
            self.makeCurrent()
            try:
                self.app.release()
            finally:
                self.doneCurrent()
            self.app = None
