"""Modern Dark-First & Light QSS stylesheets for the Qt6 (PySide6) RCJ Simulator."""

from __future__ import annotations

DARK_QSS = """
QMainWindow, QDialog {
    background-color: #111318;
    color: #ECF0F6;
    font-family: "Inter", "Roboto", "Segoe UI", "Noto Sans", sans-serif;
    font-size: 13px;
}

QWidget {
    color: #ECF0F6;
    selection-background-color: #3B82F6;
    selection-color: #FFFFFF;
}

QFrame#TopBar {
    background-color: #14171F;
    border-bottom: 1px solid #262C38;
}

QFrame#BottomDockBar {
    background-color: #14171F;
    border-top: 1px solid #262C38;
}

QFrame#Card {
    background-color: #1A1E27;
    border: 1px solid #282E3B;
    border-radius: 10px;
}

QFrame#KpiTile {
    background-color: #212632;
    border: 1px solid #2D3443;
    border-radius: 8px;
}

QFrame#FloatingPill {
    background-color: rgba(20, 24, 32, 228);
    border: 1px solid rgba(72, 84, 108, 175);
    border-radius: 18px;
}

QFrame#StudioPillContainer {
    background-color: #1C202A;
    border: 1px solid #2C3342;
    border-radius: 16px;
}

QLabel#SectionTitle {
    font-size: 13px;
    font-weight: 600;
    color: #F1F5F9;
}

QLabel#MutedLabel {
    color: #8F9BB0;
    font-size: 12px;
}

QLabel#MonoLabel {
    font-family: "JetBrains Mono", "Inconsolata", "Fira Code", monospace;
    font-size: 12px;
    color: #CBD5E1;
}

QLabel#KpiValue {
    font-family: "JetBrains Mono", "Inconsolata", monospace;
    font-size: 16px;
    font-weight: 700;
    color: #38BDF8;
}

QLabel#BadgePill {
    background-color: rgba(59, 130, 246, 45);
    border: 1px solid rgba(59, 130, 246, 110);
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
    color: #93C5FD;
}

QPushButton {
    background-color: #232834;
    border: 1px solid #303746;
    border-radius: 7px;
    padding: 5px 12px;
    color: #ECF0F6;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2C3342;
    border-color: #414B60;
}
QPushButton:pressed {
    background-color: #1C212B;
}
QPushButton:checked {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
}

QPushButton#PrimaryBtn {
    background-color: #2563EB;
    border: 1px solid #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
    padding: 7px 14px;
}
QPushButton#PrimaryBtn:hover {
    background-color: #3B82F6;
}

QPushButton#StudioBtn {
    background-color: transparent;
    border: none;
    border-radius: 13px;
    padding: 5px 18px;
    color: #94A3B8;
    font-weight: 600;
    font-size: 12px;
    letter-spacing: 0.6px;
}
QPushButton#StudioBtn:hover {
    color: #F1F5F9;
    background-color: rgba(255, 255, 255, 14);
}
QPushButton#StudioBtn:checked {
    background-color: #2563EB;
    color: #FFFFFF;
}

QPushButton#PillBtn {
    background-color: rgba(42, 48, 62, 200);
    border: 1px solid rgba(72, 82, 104, 150);
    border-radius: 13px;
    padding: 4px 12px;
    color: #ECF0F6;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#PillBtn:hover {
    background-color: rgba(58, 66, 86, 230);
}
QPushButton#PillBtn:checked {
    background-color: #16A34A;
    border-color: #22C55E;
    color: #FFFFFF;
}

QPushButton#SegBtn {
    background-color: #1B1F29;
    border: 1px solid #2A3140;
    border-radius: 6px;
    padding: 4px 11px;
    color: #94A3B8;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#SegBtn:checked {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
}

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #222733;
    border: 1px solid #32394A;
    border-radius: 6px;
    padding: 4px 8px;
    color: #ECF0F6;
}
QComboBox:focus, QLineEdit:focus {
    border-color: #3B82F6;
}
QComboBox QAbstractItemView {
    background-color: #1A1E27;
    border: 1px solid #32394A;
    selection-background-color: #2563EB;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #282F3D;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #ECF0F6;
    border: 2px solid #3B82F6;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}

QTabWidget::pane {
    border: 1px solid #262C38;
    border-radius: 8px;
    background-color: #151821;
}
QTabBar::tab {
    background-color: #181C25;
    color: #94A3B8;
    padding: 6px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: #232836;
    color: #FFFFFF;
    border-bottom: 2px solid #3B82F6;
}

QSplitter::handle {
    background-color: #1F2430;
}
QSplitter::handle:hover {
    background-color: #3B82F6;
}

QScrollArea {
    border: none;
    background: transparent;
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #30384A;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #4B5563;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QTableWidget {
    background-color: #161922;
    alternate-background-color: #1B1F2A;
    gridline-color: #262C38;
    border: 1px solid #262C38;
    border-radius: 6px;
}
QHeaderView::section {
    background-color: #1D222D;
    color: #94A3B8;
    padding: 5px 8px;
    border: none;
    border-bottom: 1px solid #2A3140;
    font-weight: 600;
    font-size: 12px;
}

QListWidget {
    background-color: #161922;
    border: 1px solid #2A3140;
    border-radius: 8px;
    outline: none;
}
QListWidget::item {
    padding: 8px 12px;
    border-radius: 6px;
}
QListWidget::item:selected {
    background-color: #2563EB;
    color: #FFFFFF;
}
"""

LIGHT_QSS = """
QMainWindow, QDialog {
    background-color: #F2F4F8;
    color: #18202E;
    font-family: "Inter", "Roboto", "Segoe UI", "Noto Sans", sans-serif;
    font-size: 13px;
}

QWidget {
    color: #18202E;
    selection-background-color: #2563EB;
    selection-color: #FFFFFF;
}

QFrame#TopBar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #DCE2EC;
}

QFrame#BottomDockBar {
    background-color: #FFFFFF;
    border-top: 1px solid #DCE2EC;
}

QFrame#Card {
    background-color: #FFFFFF;
    border: 1px solid #DCE2EC;
    border-radius: 10px;
}

QFrame#KpiTile {
    background-color: #F6F8FB;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}

QFrame#FloatingPill {
    background-color: rgba(255, 255, 255, 238);
    border: 1px solid rgba(180, 192, 212, 210);
    border-radius: 18px;
}

QFrame#StudioPillContainer {
    background-color: #EEF2F7;
    border: 1px solid #D5DDE9;
    border-radius: 16px;
}

QLabel#SectionTitle {
    font-size: 13px;
    font-weight: 600;
    color: #0F172A;
}

QLabel#MutedLabel {
    color: #64748B;
    font-size: 12px;
}

QLabel#MonoLabel {
    font-family: "JetBrains Mono", "Inconsolata", monospace;
    font-size: 12px;
    color: #334155;
}

QLabel#KpiValue {
    font-family: "JetBrains Mono", "Inconsolata", monospace;
    font-size: 16px;
    font-weight: 700;
    color: #2563EB;
}

QLabel#BadgePill {
    background-color: rgba(37, 99, 235, 28);
    border: 1px solid rgba(37, 99, 235, 90);
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
    color: #1D4ED8;
}

QPushButton {
    background-color: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 7px;
    padding: 5px 12px;
    color: #1E293B;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #E2E8F0;
}
QPushButton:checked {
    background-color: #2563EB;
    border-color: #2563EB;
    color: #FFFFFF;
}

QPushButton#PrimaryBtn {
    background-color: #2563EB;
    border: 1px solid #2563EB;
    color: #FFFFFF;
    font-weight: 600;
    padding: 7px 14px;
}

QPushButton#StudioBtn {
    background-color: transparent;
    border: none;
    border-radius: 13px;
    padding: 5px 18px;
    color: #64748B;
    font-weight: 600;
    font-size: 12px;
}
QPushButton#StudioBtn:checked {
    background-color: #2563EB;
    color: #FFFFFF;
}

QPushButton#PillBtn {
    background-color: #EDF2F7;
    border: 1px solid #CBD5E1;
    border-radius: 13px;
    padding: 4px 12px;
    color: #1E293B;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#PillBtn:checked {
    background-color: #16A34A;
    border-color: #16A34A;
    color: #FFFFFF;
}

QPushButton#SegBtn {
    background-color: #EEF2F7;
    border: 1px solid #D5DDE9;
    border-radius: 6px;
    padding: 4px 11px;
    color: #475569;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#SegBtn:checked {
    background-color: #2563EB;
    border-color: #2563EB;
    color: #FFFFFF;
}

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 4px 8px;
    color: #1E293B;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #CBD5E1;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #2563EB;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #FFFFFF;
    border: 2px solid #2563EB;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 7px;
}

QSplitter::handle {
    background-color: #DCE2EC;
}
QSplitter::handle:hover {
    background-color: #2563EB;
}
"""


def get_qss(dark: bool = True) -> str:
    return DARK_QSS if dark else LIGHT_QSS
