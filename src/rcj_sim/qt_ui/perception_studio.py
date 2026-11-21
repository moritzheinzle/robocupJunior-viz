"""PERCEPTION Studio (Qt6): 3-stage flow, Persistent Live Preview Strip, and QGraphicsView Node Graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsTextItem,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..dataset.cnn_trainer import MODEL_REGISTRY
from ..vision.cpp_export import export_graph_to_cpp
from ..vision.graph import VisionGraph
from ..vision.presets import VISION_PRESETS, build_preset_graph
from ..vision.registry import NODE_REGISTRY


def bgr_to_qpixmap(bgr: np.ndarray, max_w: int = 320, max_h: int = 240) -> QPixmap:
    if bgr is None or bgr.size == 0:
        return QPixmap()
    if bgr.ndim == 2:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


_CAT_COLORS = {
    "IO": "#3B82F6",
    "Color": "#14B8A6",
    "Preprocess": "#6366F1",
    "Threshold": "#F59E0B",
    "Morphology": "#EC4899",
    "Contours": "#22C55E",
    "ROI": "#0EA5E9",
    "Classify": "#A855F7",
    "Geometry": "#EAB308",
}


class _NodeCardItem(QGraphicsRectItem):
    """Clickable rounded node card in the Qt6 QGraphicsView Vision Graph."""

    def __init__(self, node_id: int, title: str, op: str, category: str, x: float, y: float, on_select) -> None:
        super().__init__(0.0, 0.0, 176.0, 68.0)
        self.node_id = node_id
        self._on_select = on_select
        self.setPos(x, y)
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
        )
        self._hdr_col = QColor(_CAT_COLORS.get(category, "#3B82F6"))

        t_item = QGraphicsTextItem(title, self)
        t_item.setDefaultTextColor(QColor("#F8FAFC"))
        f = QFont("Inter", 9)
        f.setBold(True)
        t_item.setFont(f)
        t_item.setPos(8, 4)

        sub = QGraphicsTextItem(op, self)
        sub.setDefaultTextColor(QColor("#94A3B8"))
        sub.setFont(QFont("JetBrains Mono", 8))
        sub.setPos(8, 34)

    def paint(self, painter: QPainter, option, widget=None) -> None:  # type: ignore[override]
        r = self.rect()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        body_col = QColor("#1D222D")
        border_col = QColor("#38BDF8") if self.isSelected() else QColor("#334155")
        painter.setBrush(QBrush(body_col))
        painter.setPen(QPen(border_col, 2.0 if self.isSelected() else 1.2))
        painter.drawRoundedRect(r, 9.0, 9.0)

        # Header strip
        hdr = QRectF(r.left() + 1, r.top() + 1, r.width() - 2, 26.0)
        path = QPainterPath()
        path.addRoundedRect(hdr, 8.0, 8.0)
        painter.fillPath(path, QBrush(self._hdr_col))

        # Input/output pin dots
        painter.setBrush(QBrush(QColor("#38BDF8")))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(0.0, 44.0), 4.5, 4.5)
        painter.drawEllipse(QPointF(r.width(), 44.0), 4.5, 4.5)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        super().mousePressEvent(event)
        self._on_select(self.node_id)


class PerceptionStudioWidget(QWidget):
    """Unified PERCEPTION Studio: Persistent Live Preview Strip + 3-Stage Flow."""

    status_message = Signal(str)

    def __init__(self, root_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.root_dir = root_dir
        self.graph: VisionGraph = build_preset_graph(0)
        self._last_left_bgr: np.ndarray | None = None
        self._last_right_bgr: np.ndarray | None = None
        self._source_side = 0  # 0=Left, 1=Right
        self._selected_node_id: int | None = None

        root_lay = QVBoxLayout(self)
        root_lay.setContentsMargins(10, 8, 10, 8)
        root_lay.setSpacing(8)

        # Top 3-Stage Horizontal Flow Bar
        stage_bar = QHBoxLayout()
        stage_bar.setSpacing(6)
        self._stage_btns: list[QPushButton] = []
        for idx, lbl in enumerate(("1. Vision Node Graph", "2. Dataset & Victim Studio", "3. Train & Test CNN")):
            b = QPushButton(lbl)
            b.setObjectName("SegBtn")
            b.setCheckable(True)
            b.setChecked(idx == 0)
            b.clicked.connect(lambda _c, i=idx: self._set_stage(i))
            stage_bar.addWidget(b)
            self._stage_btns.append(b)
        stage_bar.addStretch(1)

        btn_export_cpp = QPushButton("Export Reentrant C++ (CM5)")
        btn_export_cpp.setObjectName("PrimaryBtn")
        btn_export_cpp.clicked.connect(self._on_export_cpp)
        stage_bar.addWidget(btn_export_cpp)
        root_lay.addLayout(stage_bar)

        # Main Horizontal Splitter: Persistent Live Preview Strip (Left) + Stage Stack (Right)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_lay.addWidget(splitter, 1)

        # --- Left Persistent Live Preview Strip ---
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_card.setMinimumWidth(300)
        left_card.setMaximumWidth(380)
        llay = QVBoxLayout(left_card)
        llay.setContentsMargins(10, 10, 10, 10)
        llay.setSpacing(8)

        hdr = QLabel("Live Perception Monitor")
        hdr.setObjectName("SectionTitle")
        llay.addWidget(hdr)

        row_src = QHBoxLayout()
        self._cmb_src = QComboBox()
        self._cmb_src.addItems(["Live Left Fisheye", "Live Right Fisheye"])
        self._cmb_src.currentIndexChanged.connect(self._on_src_changed)
        row_src.addWidget(self._cmb_src, 1)

        self._cmb_preset = QComboBox()
        self._cmb_preset.addItems(list(VISION_PRESETS))
        self._cmb_preset.currentIndexChanged.connect(self._on_preset_changed)
        row_src.addWidget(self._cmb_preset, 1)
        llay.addLayout(row_src)

        lbl_raw_t = QLabel("Raw Input")
        lbl_raw_t.setObjectName("MutedLabel")
        llay.addWidget(lbl_raw_t)
        self._lbl_raw = QLabel("Waiting for camera frame...")
        self._lbl_raw.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_raw.setMinimumHeight(165)
        self._lbl_raw.setStyleSheet("background:#0D1016; border:1px solid #262C38; border-radius:6px;")
        llay.addWidget(self._lbl_raw)

        lbl_out_t = QLabel("Pipeline Output")
        lbl_out_t.setObjectName("MutedLabel")
        llay.addWidget(lbl_out_t)
        self._lbl_out = QLabel("Waiting for pipeline...")
        self._lbl_out.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_out.setMinimumHeight(165)
        self._lbl_out.setStyleSheet("background:#0D1016; border:1px solid #262C38; border-radius:6px;")
        llay.addWidget(self._lbl_out)

        self._lbl_det = QLabel("Detection: —")
        self._lbl_det.setObjectName("MonoLabel")
        llay.addWidget(self._lbl_det)
        llay.addStretch(1)
        splitter.addWidget(left_card)

        # --- Right 3-Stage Stack ---
        self._stack = QStackedWidget()
        splitter.addWidget(self._stack)
        splitter.setSizes([330, 900])

        # Stage 0: Interactive QGraphicsView Vision Node Graph + Parameter Inspector
        stage0 = QSplitter(Qt.Orientation.Horizontal)
        self._scene = QGraphicsScene()
        self._scene.setBackgroundBrush(QBrush(QColor("#0F1218")))
        self._view = QGraphicsView(self._scene)
        self._view.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        stage0.addWidget(self._view)

        param_card = QFrame()
        param_card.setObjectName("Card")
        param_card.setMinimumWidth(250)
        param_card.setMaximumWidth(320)
        play = QVBoxLayout(param_card)
        play.setContentsMargins(10, 10, 10, 10)
        self._lbl_node_title = QLabel("Node Inspector")
        self._lbl_node_title.setObjectName("SectionTitle")
        play.addWidget(self._lbl_node_title)
        self._param_scroll = QScrollArea()
        self._param_scroll.setWidgetResizable(True)
        self._param_container = QWidget()
        self._param_form = QFormLayout(self._param_container)
        self._param_scroll.setWidget(self._param_container)
        play.addWidget(self._param_scroll, 1)
        stage0.addWidget(param_card)
        stage0.setSizes([660, 270])
        self._stack.addWidget(stage0)

        # Stage 1: Dataset & Victim Studio placeholder wired to live root paths
        stage1 = QFrame()
        stage1.setObjectName("Card")
        s1_lay = QVBoxLayout(stage1)
        s1_lay.setContentsMargins(18, 18, 18, 18)
        s1_lay.setSpacing(10)
        s1_t = QLabel("Dataset & Victim Synthesizer Studio")
        s1_t.setObjectName("SectionTitle")
        s1_lay.addWidget(s1_t)
        s1_desc = QLabel(
            "Unified Victim Pose/Lighting Synthesizer + 3D/Fast-2D Dataset Generator + Virtualized Gallery.\n"
            "All dataset exporters and curricula from `rcj_sim.dataset` are ready to plug into this stage."
        )
        s1_desc.setObjectName("MutedLabel")
        s1_desc.setWordWrap(True)
        s1_lay.addWidget(s1_desc)
        s1_lay.addStretch(1)
        self._stack.addWidget(stage1)

        # Stage 2: Train & Test CNN Studio
        stage2 = QFrame()
        stage2.setObjectName("Card")
        s2_lay = QVBoxLayout(stage2)
        s2_lay.setContentsMargins(18, 18, 18, 18)
        s2_lay.setSpacing(10)
        s2_t = QLabel("CNN Trainer & ONNX Tester")
        s2_t.setObjectName("SectionTitle")
        s2_lay.addWidget(s2_t)
        reg_names = ", ".join(getattr(spec, "label", getattr(spec, "key", str(spec))) for spec in MODEL_REGISTRY)
        s2_desc = QLabel(
            f"Registered architectures: {reg_names}\n"
            "PyTorch stays lazy-imported until training begins; ONNX benchmarking runs batched."
        )
        s2_desc.setObjectName("MutedLabel")
        s2_desc.setWordWrap(True)
        s2_lay.addWidget(s2_desc)
        s2_lay.addStretch(1)
        self._stack.addWidget(stage2)

        self._rebuild_graph_scene()

    def _set_stage(self, idx: int) -> None:
        for i, b in enumerate(self._stage_btns):
            b.setChecked(i == idx)
        self._stack.setCurrentIndex(idx)

    def _on_src_changed(self, idx: int) -> None:
        self._source_side = idx
        self._recompute_preview()

    def _on_preset_changed(self, idx: int) -> None:
        self.graph = build_preset_graph(idx)
        self._selected_node_id = None
        self._rebuild_graph_scene()
        self._recompute_preview()

    def _on_export_cpp(self) -> None:
        cpp = export_graph_to_cpp(self.graph)
        out_p = self.root_dir / "assets" / "vision_pipelines" / "qt_exported_pipeline.cpp"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(cpp, encoding="utf-8")
        self.status_message.emit(f"Exported reentrant C++ VisionPipeline -> {out_p.name} ({len(cpp)} bytes)")

    def _rebuild_graph_scene(self) -> None:
        self._scene.clear()
        card_map: dict[int, _NodeCardItem] = {}
        for nid, node in self.graph.nodes.items():
            px, py = float(node.pos[0]), float(node.pos[1])
            spec = NODE_REGISTRY.get(node.op)
            cat = spec.category if spec is not None else "IO"
            item = _NodeCardItem(nid, node.title, node.op, cat, px, py, self._on_node_selected)
            self._scene.addItem(item)
            card_map[nid] = item

        pin_to_node: dict[int, int] = {}
        for nid, node in self.graph.nodes.items():
            for p in node.inputs:
                pin_to_node[p.id] = nid
            for p in node.outputs:
                pin_to_node[p.id] = nid

        wire_pen = QPen(QColor("#38BDF8"), 2.0)
        for link in self.graph.links.values():
            s_nid = pin_to_node.get(link.src_pin)
            e_nid = pin_to_node.get(link.dst_pin)
            if s_nid is None or e_nid is None:
                continue
            sc = card_map.get(s_nid)
            ec = card_map.get(e_nid)
            if sc is None or ec is None:
                continue
            p0 = sc.pos() + QPointF(176.0, 44.0)
            p1 = ec.pos() + QPointF(0.0, 44.0)
            dx = max(40.0, abs(p1.x() - p0.x()) * 0.45)
            path = QPainterPath(p0)
            path.cubicTo(p0 + QPointF(dx, 0.0), p1 - QPointF(dx, 0.0), p1)
            wire = QGraphicsPathItem(path)
            wire.setPen(wire_pen)
            wire.setZValue(-1.0)
            self._scene.addItem(wire)

        self._view.fitInView(self._scene.itemsBoundingRect().adjusted(-40, -40, 40, 40), Qt.AspectRatioMode.KeepAspectRatio)

    def _on_node_selected(self, node_id: int) -> None:
        self._selected_node_id = node_id
        node = self.graph.nodes.get(node_id)
        if node is None:
            return
        self._lbl_node_title.setText(f"{node.title} ({node.op})")
        while self._param_form.count():
            item = self._param_form.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        for k, v in node.params.items():
            if isinstance(v, bool):
                cb = QCheckBox()
                cb.setChecked(v)
                cb.toggled.connect(lambda val, key=k, nd=node: self._update_param(nd, key, bool(val)))
                self._param_form.addRow(k, cb)
            elif isinstance(v, int):
                sb = QSpinBox()
                sb.setRange(-10000, 10000)
                sb.setValue(v)
                sb.valueChanged.connect(lambda val, key=k, nd=node: self._update_param(nd, key, int(val)))
                self._param_form.addRow(k, sb)
            elif isinstance(v, float):
                dsb = QDoubleSpinBox()
                dsb.setRange(-1000.0, 1000.0)
                dsb.setDecimals(3)
                dsb.setSingleStep(0.05)
                dsb.setValue(v)
                dsb.valueChanged.connect(lambda val, key=k, nd=node: self._update_param(nd, key, float(val)))
                self._param_form.addRow(k, dsb)
            else:
                lbl = QLabel(str(v))
                lbl.setObjectName("MonoLabel")
                self._param_form.addRow(k, lbl)

    def _update_param(self, node: Any, key: str, value: Any) -> None:
        node.params[key] = value
        self.graph.graph_version += 1
        self._recompute_preview()

    def on_fisheye_frames(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> None:
        self._last_left_bgr = left_bgr
        self._last_right_bgr = right_bgr
        if self.isVisible():
            self._recompute_preview()

    def _recompute_preview(self) -> None:
        src = self._last_left_bgr if self._source_side == 0 else self._last_right_bgr
        if src is None:
            return
        self._lbl_raw.setPixmap(bgr_to_qpixmap(src, 310, 185))
        out = self.graph.evaluate(src, collect_previews=False, collect_roi_crops=False)
        self._lbl_out.setPixmap(bgr_to_qpixmap(out, 310, 185))
        if self.graph.last_detection is not None:
            lbl, conf = self.graph.last_detection
            self._lbl_det.setText(f"Detection: {lbl} ({conf * 100:.1f}%)")
        else:
            self._lbl_det.setText("Detection: none")
