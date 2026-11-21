"""Global Ctrl+K fuzzy Command Palette for instant navigation and actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)


@dataclass
class PaletteCommand:
    title: str
    category: str
    shortcut: str
    callback: Callable[[], None]


class CommandPaletteDialog(QDialog):
    """Spotlight / VS Code style fuzzy Command Palette (Ctrl+K)."""

    def __init__(self, commands: list[PaletteCommand], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Command Palette")
        self.setWindowFlags(Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setFixedWidth(520)
        self.setMaximumHeight(420)
        self._commands = commands
        self._filtered: list[PaletteCommand] = list(commands)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        self._input = QLineEdit()
        self._input.setPlaceholderText("Type a command, studio, maze, or action... (Esc to close)")
        self._input.setMinimumHeight(34)
        self._input.textChanged.connect(self._on_filter)
        self._input.returnPressed.connect(self._run_selected)
        lay.addWidget(self._input)

        self._list = QListWidget()
        self._list.setMinimumHeight(260)
        self._list.itemActivated.connect(lambda _item: self._run_selected())
        lay.addWidget(self._list)

        hint = QLabel("Enter to run  •  Up/Down to navigate  •  Esc to dismiss")
        hint.setObjectName("MutedLabel")
        lay.addWidget(hint)

        self._populate("")
        self._input.setFocus()

    def _populate(self, query: str) -> None:
        q = query.strip().lower()
        self._list.clear()
        self._filtered = []
        for cmd in self._commands:
            hay = f"{cmd.category} {cmd.title} {cmd.shortcut}".lower()
            if not q or all(tok in hay for tok in q.split()):
                self._filtered.append(cmd)
                sc = f"   [{cmd.shortcut}]" if cmd.shortcut else ""
                item = QListWidgetItem(f"{cmd.category}  ›  {cmd.title}{sc}")
                self._list.addItem(item)
        if self._list.count() > 0:
            self._list.setCurrentRow(0)

    def _on_filter(self, text: str) -> None:
        self._populate(text)

    def _run_selected(self) -> None:
        row = self._list.currentRow()
        if 0 <= row < len(self._filtered):
            cmd = self._filtered[row]
            self.accept()
            cmd.callback()

    def keyPressEvent(self, event) -> None:  # type: ignore[override]
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.reject()
            return
        if key == Qt.Key.Key_Down and self._list.count() > 0:
            self._list.setCurrentRow(min(self._list.count() - 1, self._list.currentRow() + 1))
            return
        if key == Qt.Key.Key_Up and self._list.count() > 0:
            self._list.setCurrentRow(max(0, self._list.currentRow() - 1))
            return
        super().keyPressEvent(event)
