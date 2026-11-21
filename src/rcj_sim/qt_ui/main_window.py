"""Qt6 (PySide6) 3-Studio MainWindow: DaVinci Resolve bottom switcher, ARENA, PERCEPTION, HARDWARE."""

from __future__ import annotations

import math
from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut, QSurfaceFormat
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.app_context import AppContext
from ..core.live_api import LiveRunServer
from ..core.maze_evaluator import default_eval_combos, run_single_combo_eval
from ..ui.state import ALU_PRESETS, FLOOR_PRESETS, WALL_PRESETS
from .command_palette import CommandPaletteDialog, PaletteCommand
from .maze_2d_widget import Maze2DWidget
from .perception_studio import PerceptionStudioWidget, bgr_to_qpixmap
from .theme import get_qss
from .viewport_3d import Viewport3DWidget


class RCJQtMainWindow(QMainWindow):
    """3-Studio DaVinci Resolve style Qt6 Simulator Window."""

    def __init__(self, root_dir: Path, maze_path: Path, calib_path: Path | None = None) -> None:
        super().__init__()
        self.root_dir = root_dir
        self.maze_path = maze_path
        self.calib_path = calib_path
        self._dark = True
        self._app_ctx: AppContext | None = None
        self._live_server = LiveRunServer()

        self.setWindowTitle("RCJ Rescue Maze 2027 — Qt6 Studio Prototype")
        self.resize(1480, 920)

        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # === 1. Slim Top Bar ===
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(44)
        tlay = QHBoxLayout(top_bar)
        tlay.setContentsMargins(14, 6, 14, 6)
        tlay.setSpacing(10)

        lbl_brand = QLabel("RCJ 2027 STUDIO")
        lbl_brand.setObjectName("SectionTitle")
        tlay.addWidget(lbl_brand)

        self._lbl_maze_badge = QLabel("Loading...")
        self._lbl_maze_badge.setObjectName("BadgePill")
        tlay.addWidget(self._lbl_maze_badge)

        tlay.addStretch(1)

        self._cmb_mazes = QComboBox()
        self._cmb_mazes.setMinimumWidth(220)
        self._cmb_mazes.activated.connect(self._on_maze_selected)
        tlay.addWidget(self._cmb_mazes)

        btn_cmd = QPushButton("⌘ Commands (Ctrl+K)")
        btn_cmd.clicked.connect(self.open_command_palette)
        tlay.addWidget(btn_cmd)

        self._btn_theme = QPushButton("☀ Light")
        self._btn_theme.clicked.connect(self.toggle_theme)
        tlay.addWidget(self._btn_theme)

        main_lay.addWidget(top_bar)

        # === 2. 3-Studio Central Stack ===
        self._studio_stack = QStackedWidget()
        main_lay.addWidget(self._studio_stack, 1)

        self._build_arena_studio()
        self._perception = PerceptionStudioWidget(root_dir)
        self._perception.status_message.connect(self._set_status)
        self._studio_stack.addWidget(self._perception)
        self._build_hardware_studio()

        # Wire live fisheye frames to both Arena monitors and Perception studio
        self._vp3d.fisheye_updated.connect(self._on_fisheye_frames)
        self._vp3d.fisheye_updated.connect(self._perception.on_fisheye_frames)

        # === 3. DaVinci Resolve Bottom Bar (Telemetry + Centered Studio Switcher + FPS) ===
        bottom_bar = QFrame()
        bottom_bar.setObjectName("BottomDockBar")
        bottom_bar.setFixedHeight(44)
        blay = QHBoxLayout(bottom_bar)
        blay.setContentsMargins(14, 5, 14, 5)

        self._lbl_tele_bar = QLabel("NAV: IDLE  •  0% Coverage  •  0 Victims")
        self._lbl_tele_bar.setObjectName("MonoLabel")
        blay.addWidget(self._lbl_tele_bar, 1)

        pill_wrap = QFrame()
        pill_wrap.setObjectName("StudioPillContainer")
        pw_lay = QHBoxLayout(pill_wrap)
        pw_lay.setContentsMargins(4, 3, 4, 3)
        pw_lay.setSpacing(4)
        self._studio_btns: list[QPushButton] = []
        for idx, name in enumerate(("ARENA", "PERCEPTION", "HARDWARE")):
            sb = QPushButton(name)
            sb.setObjectName("StudioBtn")
            sb.setCheckable(True)
            sb.setChecked(idx == 0)
            sb.clicked.connect(lambda _c, i=idx: self.switch_studio(i))
            pw_lay.addWidget(sb)
            self._studio_btns.append(sb)
        blay.addWidget(pill_wrap, 0, Qt.AlignmentFlag.AlignCenter)

        right_box = QHBoxLayout()
        right_box.addStretch(1)
        self._lbl_status = QLabel("Ready")
        self._lbl_status.setObjectName("MutedLabel")
        right_box.addWidget(self._lbl_status)
        right_box.addSpacing(12)
        self._lbl_fps = QLabel("60 FPS")
        self._lbl_fps.setObjectName("MonoLabel")
        right_box.addWidget(self._lbl_fps)
        right_wrap = QWidget()
        right_wrap.setLayout(right_box)
        blay.addWidget(right_wrap, 1)

        main_lay.addWidget(bottom_bar)

        # Global Ctrl+K shortcut
        QShortcut(QKeySequence("Ctrl+K"), self, activated=self.open_command_palette)

    def _build_arena_studio(self) -> None:
        arena = QWidget()
        alay = QVBoxLayout(arena)
        alay.setContentsMargins(8, 8, 8, 8)
        alay.setSpacing(8)

        # Arena contextual toolbar: Viewport Mode (3D / 2D / Split) + 2D Tool + Toggles
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self._vp_mode_btns: list[QPushButton] = []
        for idx, lbl in enumerate(("3D View", "2D Map", "Split 3D + 2D")):
            b = QPushButton(lbl)
            b.setObjectName("SegBtn")
            b.setCheckable(True)
            b.setChecked(idx == 0)
            b.clicked.connect(lambda _c, i=idx: self.set_arena_view_mode(i))
            bar.addWidget(b)
            self._vp_mode_btns.append(b)

        bar.addSpacing(12)
        self._cmb_2d_tool = QComboBox()
        self._cmb_2d_tool.addItems(["2D Tool: Toggle Wall", "2D Tool: Paint White", "2D Tool: Paint Silver", "2D Tool: Paint Blue", "2D Tool: Paint Black", "2D Tool: Set Start"])
        self._cmb_2d_tool.currentIndexChanged.connect(self._on_2d_tool_changed)
        bar.addWidget(self._cmb_2d_tool)

        bar.addStretch(1)
        self._btn_fisheye = QPushButton("Dual Fisheye")
        self._btn_fisheye.setObjectName("SegBtn")
        self._btn_fisheye.setCheckable(True)
        self._btn_fisheye.setChecked(True)
        self._btn_fisheye.clicked.connect(lambda c: self._fisheye_panel.setVisible(c))
        bar.addWidget(self._btn_fisheye)

        self._btn_eval_drawer = QPushButton("Benchmark Drawer")
        self._btn_eval_drawer.setObjectName("SegBtn")
        self._btn_eval_drawer.setCheckable(True)
        self._btn_eval_drawer.setChecked(False)
        self._btn_eval_drawer.clicked.connect(lambda c: self._eval_drawer.setVisible(c))
        bar.addWidget(self._btn_eval_drawer)
        alay.addLayout(bar)

        # Vertical splitter: Top (Viewports + Fisheye + Inspector) | Bottom (Collapsible Eval Drawer)
        vsplit = QSplitter(Qt.Orientation.Vertical)
        alay.addWidget(vsplit, 1)

        hsplit = QSplitter(Qt.Orientation.Horizontal)
        vsplit.addWidget(hsplit)

        # Viewport splitter (3D + 2D side-by-side in Split mode)
        self._vp_split = QSplitter(Qt.Orientation.Horizontal)
        self._vp3d = Viewport3DWidget(self.root_dir, self.maze_path, self.calib_path)
        self._vp3d.engine_ready.connect(self._on_engine_ready)
        self._vp3d.telemetry_updated.connect(self._on_telemetry)
        self._vp_split.addWidget(self._vp3d)

        self._maze2d = Maze2DWidget()
        self._maze2d.setVisible(False)
        self._maze2d.maze_edited.connect(self._on_2d_maze_edited)
        self._vp_split.addWidget(self._maze2d)
        hsplit.addWidget(self._vp_split)

        # Dual Fisheye live strip
        self._fisheye_panel = QFrame()
        self._fisheye_panel.setObjectName("Card")
        self._fisheye_panel.setMinimumWidth(240)
        self._fisheye_panel.setMaximumWidth(320)
        flay = QVBoxLayout(self._fisheye_panel)
        flay.setContentsMargins(8, 8, 8, 8)
        flay.setSpacing(6)
        lbl_fl = QLabel("Left Fisheye (160°)")
        lbl_fl.setObjectName("MutedLabel")
        flay.addWidget(lbl_fl)
        self._lbl_cam_l = QLabel("Waiting...")
        self._lbl_cam_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_cam_l.setMinimumHeight(150)
        self._lbl_cam_l.setStyleSheet("background:#0D1016; border-radius:6px;")
        flay.addWidget(self._lbl_cam_l, 1)

        lbl_fr = QLabel("Right Fisheye (160°)")
        lbl_fr.setObjectName("MutedLabel")
        flay.addWidget(lbl_fr)
        self._lbl_cam_r = QLabel("Waiting...")
        self._lbl_cam_r.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_cam_r.setMinimumHeight(150)
        self._lbl_cam_r.setStyleSheet("background:#0D1016; border-radius:6px;")
        flay.addWidget(self._lbl_cam_r, 1)
        hsplit.addWidget(self._fisheye_panel)

        # Contextual Right Inspector
        insp_tabs = QTabWidget()
        insp_tabs.setMinimumWidth(260)
        insp_tabs.setMaximumWidth(330)
        insp_tabs.addTab(self._build_drive_inspector(), "Drive")
        insp_tabs.addTab(self._build_scene_inspector(), "Scene")
        insp_tabs.addTab(self._build_optics_inspector(), "Optics")
        hsplit.addWidget(insp_tabs)
        hsplit.setSizes([820, 260, 290])

        # Collapsible Bottom Benchmark / Eval Drawer
        self._eval_drawer = QFrame()
        self._eval_drawer.setObjectName("Card")
        self._eval_drawer.setVisible(False)
        elay = QVBoxLayout(self._eval_drawer)
        elay.setContentsMargins(10, 8, 10, 8)
        ehdr = QHBoxLayout()
        et = QLabel("Maze Benchmark & Replay")
        et.setObjectName("SectionTitle")
        ehdr.addWidget(et)
        ehdr.addStretch(1)
        btn_run_ev = QPushButton("▶ Run Quick Benchmark (15s)")
        btn_run_ev.setObjectName("PrimaryBtn")
        btn_run_ev.clicked.connect(self._on_quick_eval)
        ehdr.addWidget(btn_run_ev)
        elay.addLayout(ehdr)

        self._eval_table = QTableWidget(0, 5)
        self._eval_table.setHorizontalHeaderLabels(["Pipeline", "F1", "TP / FP / FN", "Coverage %", "Avg Vis ms"])
        self._eval_table.horizontalHeader().setStretchLastSection(True)
        self._eval_table.setMaximumHeight(160)
        elay.addWidget(self._eval_table)
        vsplit.addWidget(self._eval_drawer)
        vsplit.setSizes([720, 210])

        self._studio_stack.addWidget(arena)

    def _build_drive_inspector(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        # KPI Row
        kpi_row = QHBoxLayout()
        self._kpi_state = self._make_kpi("STATE", "IDLE")
        self._kpi_cov = self._make_kpi("COVERAGE", "0%")
        self._kpi_vic = self._make_kpi("VICTIMS", "0")
        for tile in (self._kpi_state[0], self._kpi_cov[0], self._kpi_vic[0]):
            kpi_row.addWidget(tile)
        lay.addLayout(kpi_row)

        # Telemetry Card
        card = QFrame()
        card.setObjectName("Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 10, 10, 10)
        t = QLabel("Telemetry & Overlays")
        t.setObjectName("SectionTitle")
        cl.addWidget(t)
        self._lbl_pos = QLabel("Pos: (0.00, 0.00, 0.00)")
        self._lbl_pos.setObjectName("MonoLabel")
        cl.addWidget(self._lbl_pos)
        self._lbl_tof = QLabel("ToF: —")
        self._lbl_tof.setObjectName("MonoLabel")
        self._lbl_tof.setWordWrap(True)
        cl.addWidget(self._lbl_tof)

        cb_rays = QCheckBox("Show ToF & Navigation Rays")
        cb_rays.setChecked(True)
        cb_rays.toggled.connect(lambda c: (setattr(self._vp3d, "show_debug_rays", c), self._vp3d.update()))
        cl.addWidget(cb_rays)

        cb_slam = QCheckBox("Show 3D SLAM Map")
        cb_slam.toggled.connect(lambda c: (setattr(self._vp3d, "show_3d_map", c), self._vp3d.update()))
        cl.addWidget(cb_slam)
        lay.addWidget(card)
        lay.addStretch(1)
        scroll.setWidget(w)
        return scroll

    def _build_scene_inspector(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(10)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(10, 10, 10, 10)

        self._cmb_wall = QComboBox()
        self._cmb_wall.addItems(WALL_PRESETS)
        self._cmb_wall.currentIndexChanged.connect(self._on_materials_changed)
        form.addRow("Wall Finish", self._cmb_wall)

        self._cmb_alu = QComboBox()
        self._cmb_alu.addItems(ALU_PRESETS)
        self._cmb_alu.currentIndexChanged.connect(self._on_materials_changed)
        form.addRow("2020 Alu", self._cmb_alu)

        self._cmb_floor = QComboBox()
        self._cmb_floor.addItems(FLOOR_PRESETS)
        self._cmb_floor.currentIndexChanged.connect(self._on_materials_changed)
        form.addRow("Floor Tiles", self._cmb_floor)

        lay.addWidget(card)
        lay.addStretch(1)
        return w

    def _build_optics_inspector(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(10, 10, 10, 10)

        self._spn_exp = QDoubleSpinBox()
        self._spn_exp.setRange(0.4, 2.5)
        self._spn_exp.setSingleStep(0.05)
        self._spn_exp.setValue(1.35)
        self._spn_exp.valueChanged.connect(self._on_optics_changed)
        form.addRow("Exposure", self._spn_exp)

        self._spn_led = QDoubleSpinBox()
        self._spn_led.setRange(0.0, 4.0)
        self._spn_led.setSingleStep(0.1)
        self._spn_led.setValue(2.0)
        self._spn_led.valueChanged.connect(self._on_optics_changed)
        form.addRow("Side LEDs", self._spn_led)

        self._spn_fov = QDoubleSpinBox()
        self._spn_fov.setRange(100.0, 190.0)
        self._spn_fov.setSingleStep(2.0)
        self._spn_fov.setValue(160.0)
        self._spn_fov.valueChanged.connect(self._on_optics_changed)
        form.addRow("Fisheye FOV (°)", self._spn_fov)

        self._cb_mask = QCheckBox("Circular Barrel Mask")
        self._cb_mask.toggled.connect(self._on_optics_changed)
        form.addRow("", self._cb_mask)

        lay.addWidget(card)
        lay.addStretch(1)
        return w

    def _build_hardware_studio(self) -> None:
        hw = QWidget()
        lay = QVBoxLayout(hw)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(12)

        card = QFrame()
        card.setObjectName("Card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 16, 16, 16)
        cl.setSpacing(10)

        t = QLabel("Live Robot HTTP API & CM5 Hardware Hub")
        t.setObjectName("SectionTitle")
        cl.addWidget(t)

        self._btn_api = QPushButton("▶ Start Live API Server (Port 8765)")
        self._btn_api.setObjectName("PrimaryBtn")
        self._btn_api.setCheckable(True)
        self._btn_api.clicked.connect(self._on_toggle_api)
        cl.addWidget(self._btn_api)

        self._lbl_api_info = QLabel("Server offline  •  POST /api/run/pose, /api/run/tiles, /api/run/cam/{left|right}")
        self._lbl_api_info.setObjectName("MonoLabel")
        cl.addWidget(self._lbl_api_info)

        lay.addWidget(card)
        lay.addStretch(1)
        self._studio_stack.addWidget(hw)

    def _make_kpi(self, title: str, val: str) -> tuple[QFrame, QLabel]:
        f = QFrame()
        f.setObjectName("KpiTile")
        l = QVBoxLayout(f)
        l.setContentsMargins(8, 6, 8, 6)
        l.setSpacing(2)
        lt = QLabel(title)
        lt.setObjectName("MutedLabel")
        lv = QLabel(val)
        lv.setObjectName("KpiValue")
        l.addWidget(lt)
        l.addWidget(lv)
        return f, lv

    def _on_engine_ready(self, app_ctx: AppContext) -> None:
        self._app_ctx = app_ctx
        self._maze2d.bind(app_ctx.maze, app_ctx.robot)
        self._lbl_maze_badge.setText(f"{app_ctx.maze.name} ({app_ctx.maze.cols}x{app_ctx.maze.rows})")
        mazes = app_ctx.list_available_mazes()
        self._cmb_mazes.blockSignals(True)
        self._cmb_mazes.clear()
        self._cmb_mazes.addItems(mazes)
        self._cmb_mazes.blockSignals(False)
        self._spn_exp.setValue(app_ctx.lighting.exposure)
        self._spn_led.setValue(app_ctx.lighting.led_left_brightness)
        self._spn_fov.setValue(app_ctx.fisheye.fov_deg)

    def _on_maze_selected(self, idx: int) -> None:
        rel = self._cmb_mazes.itemText(idx)
        if not rel:
            return
        status = self._vp3d.load_maze_path(self.root_dir / rel)
        if self._app_ctx is not None:
            self._maze2d.bind(self._app_ctx.maze, self._app_ctx.robot)
            self._lbl_maze_badge.setText(f"{self._app_ctx.maze.name} ({self._app_ctx.maze.cols}x{self._app_ctx.maze.rows})")
        self._set_status(status)

    def _on_2d_tool_changed(self, idx: int) -> None:
        if idx == 0:
            self._maze2d.tool = "toggle_wall"
        elif idx == 5:
            self._maze2d.tool = "start"
        else:
            self._maze2d.tool = "paint_tile"
            self._maze2d.paint_surface = ("white", "silver", "blue", "black")[idx - 1]
        self._maze2d.update()

    def _on_2d_maze_edited(self) -> None:
        # Live 2D -> 3D instant sync!
        self._vp3d.rebuild_from_current_maze(reset_robot=False)
        self._set_status("2D edit synced to 3D Arena")

    def _on_materials_changed(self) -> None:
        self._vp3d.apply_material_presets(
            self._cmb_wall.currentIndex(),
            self._cmb_alu.currentIndex(),
            self._cmb_floor.currentIndex(),
        )

    def _on_optics_changed(self) -> None:
        if self._app_ctx is None:
            return
        self._app_ctx.lighting.exposure = float(self._spn_exp.value())
        self._app_ctx.lighting.led_left_brightness = float(self._spn_led.value())
        self._app_ctx.lighting.led_right_brightness = float(self._spn_led.value())
        self._app_ctx.fisheye.fov_deg = float(self._spn_fov.value())
        self._app_ctx.fisheye.circular_mask = bool(self._cb_mask.isChecked())
        self._vp3d.mark_dirty()

    def _on_fisheye_frames(self, left_bgr, right_bgr) -> None:
        if self._fisheye_panel.isVisible():
            self._lbl_cam_l.setPixmap(bgr_to_qpixmap(left_bgr, 280, 210))
            self._lbl_cam_r.setPixmap(bgr_to_qpixmap(right_bgr, 280, 210))

    def _on_telemetry(self, fps: float, robot) -> None:
        mstats = robot.map_stats()
        self._lbl_fps.setText(f"{fps:4.0f} FPS")
        self._lbl_tele_bar.setText(
            f"NAV: {robot.nav_state}  •  {mstats['visited_tiles']}/{mstats['total_tiles']} "
            f"({mstats['coverage_pct']:.0f}%)  •  {mstats['mapped_victims']} Victims"
        )
        self._kpi_state[1].setText(robot.nav_state[:8])
        self._kpi_cov[1].setText(f"{mstats['coverage_pct']:.0f}%")
        self._kpi_vic[1].setText(str(mstats["mapped_victims"]))
        self._lbl_pos.setText(f"Pos ({robot.x:.2f}, {robot.y:.2f}, {robot.z:.2f})  Yaw {math.degrees(robot.yaw_rad):.0f}°")
        self._lbl_tof.setText(
            f"ToF  F:{robot.tof_front_left*100:.0f}/{robot.tof_front_right*100:.0f}  "
            f"L:{robot.tof_left_front*100:.0f}/{robot.tof_left_rear*100:.0f}  "
            f"R:{robot.tof_right_front*100:.0f}/{robot.tof_right_rear*100:.0f} cm"
        )
        if self._maze2d.isVisible():
            self._maze2d.update()

    def _on_toggle_api(self, checked: bool) -> None:
        if checked:
            self._live_server.start()
            self._btn_api.setText("⏹ Stop Live API Server")
            self._lbl_api_info.setText(f"Listening on http://{self._live_server.host}:{self._live_server.port}")
        else:
            self._live_server.stop()
            self._btn_api.setText("▶ Start Live API Server (Port 8765)")
            self._lbl_api_info.setText("Server offline")

    def _on_quick_eval(self) -> None:
        if self._app_ctx is None:
            return
        combos = default_eval_combos()[:1]
        if not combos:
            return
        self._set_status("Running 15s quick benchmark...")
        QApplication.processEvents()
        self._vp3d.makeCurrent()
        try:
            res = run_single_combo_eval(
                maze=self._app_ctx.maze,
                combo=combos[0],
                renderer=self._app_ctx.renderer,
                rig=self._app_ctx.rig,
                wall_aabbs=self._app_ctx.robot.wall_aabbs,
                lighting=self._app_ctx.lighting,
                fisheye=self._app_ctx.fisheye,
                max_sim_s=15.0,
                cam_hz=6.0,
            )
        finally:
            self._vp3d.doneCurrent()
        row = self._eval_table.rowCount()
        self._eval_table.insertRow(row)
        self._eval_table.setItem(row, 0, QTableWidgetItem(res.combo_name))
        self._eval_table.setItem(row, 1, QTableWidgetItem(f"{res.f1:.2f}"))
        self._eval_table.setItem(row, 2, QTableWidgetItem(f"{res.tp}/{res.fp}/{res.fn}"))
        self._eval_table.setItem(row, 3, QTableWidgetItem(f"{res.map_coverage_pct:.0f}%"))
        self._eval_table.setItem(row, 4, QTableWidgetItem(f"{res.avg_vision_ms:.1f} ms"))
        self._set_status(f"Benchmark done: F1={res.f1:.2f}, Coverage={res.map_coverage_pct:.0f}%")

    def switch_studio(self, idx: int) -> None:
        for i, b in enumerate(self._studio_btns):
            b.setChecked(i == idx)
        self._studio_stack.setCurrentIndex(idx)

    def set_arena_view_mode(self, mode: int) -> None:
        for i, b in enumerate(self._vp_mode_btns):
            b.setChecked(i == mode)
        self._vp3d.setVisible(mode in (0, 2))
        self._maze2d.setVisible(mode in (1, 2))
        if mode == 2:
            self._vp_split.setSizes([520, 380])

    def toggle_theme(self) -> None:
        self._dark = not self._dark
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(get_qss(self._dark))  # type: ignore[union-attr]
        self._btn_theme.setText("☀ Light" if self._dark else "☾ Dark")

    def open_command_palette(self) -> None:
        cmds: list[PaletteCommand] = [
            PaletteCommand("Switch to ARENA Studio", "Studio", "1", lambda: self.switch_studio(0)),
            PaletteCommand("Switch to PERCEPTION Studio", "Studio", "2", lambda: self.switch_studio(1)),
            PaletteCommand("Switch to HARDWARE Studio", "Studio", "3", lambda: self.switch_studio(2)),
            PaletteCommand("Arena: 3D View", "View", "", lambda: (self.switch_studio(0), self.set_arena_view_mode(0))),
            PaletteCommand("Arena: 2D Maze Editor", "View", "", lambda: (self.switch_studio(0), self.set_arena_view_mode(1))),
            PaletteCommand("Arena: Split 3D + 2D Live Sync", "View", "", lambda: (self.switch_studio(0), self.set_arena_view_mode(2))),
            PaletteCommand("Toggle Auto-Explore", "Robot", "Space", lambda: self._vp3d.btn_auto.click()),
            PaletteCommand("Reset Robot to Spawn", "Robot", "", self._vp3d.reset_robot),
            PaletteCommand("Center 3D Camera", "Camera", "", self._vp3d.center_camera),
            PaletteCommand("Toggle Benchmark Drawer", "Eval", "", lambda: (self.switch_studio(0), self._btn_eval_drawer.click())),
            PaletteCommand("Toggle Dark / Light Theme", "Theme", "", self.toggle_theme),
        ]
        if self._app_ctx is not None:
            for idx, mpath in enumerate(self._app_ctx.list_available_mazes()):
                cmds.append(PaletteCommand(f"Load {mpath}", "Maze", "", lambda i=idx: self._on_maze_selected(i)))
        dlg = CommandPaletteDialog(cmds, self)
        dlg.move(self.geometry().center() - dlg.rect().center())
        dlg.exec()

    def _set_status(self, msg: str) -> None:
        self._lbl_status.setText(msg)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._live_server.stop()
        self._vp3d.cleanup_gl()
        super().closeEvent(event)


def run_qt_app(maze_path: Path, calib_path: Path | None = None) -> None:
    """Launch the Qt6 (PySide6) 3-Studio comparison frontend."""
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(get_qss(dark=True))  # type: ignore[union-attr]
    root_dir = Path(__file__).resolve().parents[3]
    win = RCJQtMainWindow(root_dir=root_dir, maze_path=maze_path, calib_path=calib_path)
    win.show()
    app.exec()
