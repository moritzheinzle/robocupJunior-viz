"""Backward-compatible re-export shim for `rcj_sim.ui.panels.file_browser`."""

from __future__ import annotations

from .ui.panels.file_browser import (
    FileBrowserState,
    FileEntry,
    _fmt_size,
    draw_file_browser_modal,
    open_file_browser,
    refresh_file_browser,
)

__all__ = [
    "FileBrowserState",
    "FileEntry",
    "_fmt_size",
    "draw_file_browser_modal",
    "open_file_browser",
    "refresh_file_browser",
]
