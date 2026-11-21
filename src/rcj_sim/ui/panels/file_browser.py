"""Reusable ImGui File / Dataset Browser modal with Load, Duplicate, Rename, and Delete actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import shutil
from typing import Callable

from imgui_bundle import imgui

from ..tasks import BackgroundTaskManager


@dataclass
class FileEntry:
    name: str
    rel_path: str
    abs_path: Path
    is_dir: bool
    size_str: str
    mtime_str: str


@dataclass
class FileBrowserState:
    is_open: bool = False
    should_open_popup: bool = False
    title: str = "Browse Files"
    base_dir: Path = Path(".")
    root_dir: Path = Path(".")
    extensions: tuple[str, ...] = (".json",)
    pick_dirs: bool = False
    search_text: str = ""
    rename_target: str | None = None
    rename_buf: str = ""
    status_msg: str = ""
    entries: list[FileEntry] = field(default_factory=list)
    on_select: Callable[[str], None] | None = None
    _confirm_del: str | None = None
    _tasks: BackgroundTaskManager = field(default_factory=BackgroundTaskManager, repr=False)


def _fmt_size(n_bytes: int) -> str:
    if n_bytes < 1024:
        return f"{n_bytes} B"
    if n_bytes < 1024 * 1024:
        return f"{n_bytes / 1024.0:.1f} KB"
    return f"{n_bytes / (1024.0 * 1024.0):.2f} MB"


def refresh_file_browser(state: FileBrowserState) -> None:
    state.entries.clear()
    bdir = state.base_dir
    if not bdir.exists():
        state.status_msg = f"Directory does not exist: {bdir}"
        return

    items = sorted(bdir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    for p in items:
        if state.pick_dirs:
            if not p.is_dir():
                continue
            n_items = sum(1 for _ in p.glob("*/*.png")) if (p / "metadata.jsonl").exists() else len(list(p.iterdir()))
            size_str = f"{n_items} items"
        else:
            if not p.is_file():
                continue
            if state.extensions and not any(p.name.lower().endswith(ext) for ext in state.extensions):
                continue
            size_str = _fmt_size(p.stat().st_size)

        try:
            rel = str(p.relative_to(state.root_dir))
        except ValueError:
            rel = str(p)
        mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        state.entries.append(
            FileEntry(
                name=p.name,
                rel_path=rel,
                abs_path=p,
                is_dir=p.is_dir(),
                size_str=size_str,
                mtime_str=mtime,
            )
        )
    state.status_msg = f"{len(state.entries)} item(s) in {bdir.name}/"


def open_file_browser(
    state: FileBrowserState,
    *,
    title: str,
    base_dir: Path,
    root_dir: Path,
    extensions: tuple[str, ...] = (".json",),
    pick_dirs: bool = False,
    on_select: Callable[[str], None] | None = None,
) -> None:
    state.title = title
    state.base_dir = base_dir
    state.root_dir = root_dir
    state.extensions = extensions
    state.pick_dirs = pick_dirs
    state.on_select = on_select
    state.search_text = ""
    state.rename_target = None
    state._confirm_del = None
    state.is_open = True
    state.should_open_popup = True
    refresh_file_browser(state)


def draw_file_browser_modal(state: FileBrowserState) -> None:
    state._tasks.poll_completed()

    if state.should_open_popup:
        imgui.open_popup(state.title)
        state.should_open_popup = False

    imgui.set_next_window_size((680.0, 420.0), imgui.Cond_.first_use_ever)
    opened, visible = imgui.begin_popup_modal(state.title, state.is_open)
    if not opened:
        return
    if not visible:
        state.is_open = False
        imgui.end_popup()
        return

    imgui.push_item_width(240.0)
    _, state.search_text = imgui.input_text("Search##fb", state.search_text)
    imgui.pop_item_width()
    imgui.same_line()
    if imgui.button("Refresh##fb"):
        refresh_file_browser(state)
    imgui.same_line()
    busy_suffix = " (working...)" if state._tasks.has_running() else ""
    imgui.text_disabled(f"{state.status_msg}{busy_suffix}")
    imgui.separator()

    q = state.search_text.strip().lower()
    vis_entries = [e for e in state.entries if not q or q in e.name.lower()]

    need_refresh = False
    if imgui.begin_child("##FbTableArea", (0.0, -36.0), imgui.ChildFlags_.borders):
        flags = imgui.TableFlags_.borders | imgui.TableFlags_.row_bg | imgui.TableFlags_.scroll_y
        if imgui.begin_table("##FbTable", 4, flags):
            imgui.table_setup_column("Name", imgui.TableColumnFlags_.width_stretch)
            imgui.table_setup_column("Size", imgui.TableColumnFlags_.width_fixed, 90.0)
            imgui.table_setup_column("Modified", imgui.TableColumnFlags_.width_fixed, 130.0)
            imgui.table_setup_column("Actions", imgui.TableColumnFlags_.width_fixed, 210.0)
            imgui.table_headers_row()

            for e in vis_entries:
                imgui.table_next_row()
                imgui.table_set_column_index(0)
                if state.rename_target == e.rel_path:
                    imgui.push_item_width(-1)
                    _, state.rename_buf = imgui.input_text(f"##fb_ren_{e.name}", state.rename_buf)
                    imgui.pop_item_width()
                else:
                    if imgui.selectable(f"{e.name}##fb_sel", False, imgui.SelectableFlags_.allow_double_click)[0]:
                        if imgui.is_mouse_double_clicked(0):
                            if state.on_select is not None:
                                state.on_select(e.rel_path)
                            state.is_open = False
                            imgui.close_current_popup()

                imgui.table_set_column_index(1)
                imgui.text_disabled(e.size_str)

                imgui.table_set_column_index(2)
                imgui.text_disabled(e.mtime_str)

                imgui.table_set_column_index(3)
                if state.rename_target == e.rel_path:
                    if imgui.small_button(f"OK##fb_ok_{e.name}"):
                        new_name = state.rename_buf.strip()
                        if new_name and new_name != e.name:
                            dst = e.abs_path.with_name(new_name)
                            if not dst.exists():
                                e.abs_path.rename(dst)
                                if not e.is_dir and e.abs_path.with_suffix(".labels.json").exists():
                                    e.abs_path.with_suffix(".labels.json").rename(dst.with_suffix(".labels.json"))
                                need_refresh = True
                        state.rename_target = None
                    imgui.same_line()
                    if imgui.small_button(f"Cancel##fb_ca_{e.name}"):
                        state.rename_target = None
                else:
                    if imgui.small_button(f"Load##fb_ld_{e.name}"):
                        if state.on_select is not None:
                            state.on_select(e.rel_path)
                        state.is_open = False
                        imgui.close_current_popup()
                    imgui.same_line()
                    if imgui.small_button(f"Ren##fb_rn_{e.name}"):
                        state.rename_target = e.rel_path
                        state.rename_buf = e.name
                    imgui.same_line()
                    if imgui.small_button(f"Dup##fb_dp_{e.name}"):
                        src_p = e.abs_path
                        is_dir = e.is_dir
                        dst = src_p.with_name(f"{src_p.stem}_copy{src_p.suffix}")
                        if not dst.exists():
                            state.status_msg = f"Duplicating {e.name}..."

                            def _do_dup(s: Path = src_p, d: Path = dst, d_flag: bool = is_dir) -> str:
                                if d_flag:
                                    shutil.copytree(s, d)
                                else:
                                    shutil.copy2(s, d)
                                    lbl_src = s.with_suffix(".labels.json")
                                    if lbl_src.exists():
                                        shutil.copy2(lbl_src, d.with_suffix(".labels.json"))
                                return d.name

                            def _on_dup_done(new_n: str) -> None:
                                refresh_file_browser(state)
                                state.status_msg = f"Duplicated -> {new_n}"

                            def _on_dup_err(exc: Exception) -> None:
                                state.status_msg = f"Duplicate err: {exc}"

                            state._tasks.submit(f"dup:{e.rel_path}", _do_dup, on_done=_on_dup_done, on_error=_on_dup_err)
                    imgui.same_line()
                    if state._confirm_del == e.rel_path:
                        imgui.push_style_color(imgui.Col_.button, (0.85, 0.15, 0.15, 1.0))
                        imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
                        if imgui.small_button(f"Confirm?##fb_dl_{e.name}"):
                            src_p = e.abs_path
                            is_dir = e.is_dir
                            del_name = e.name
                            state.status_msg = f"Deleting {del_name}..."

                            def _do_del(s: Path = src_p, d_flag: bool = is_dir) -> str:
                                if d_flag:
                                    shutil.rmtree(s, ignore_errors=True)
                                else:
                                    s.unlink(missing_ok=True)
                                    s.with_suffix(".labels.json").unlink(missing_ok=True)
                                return del_name

                            def _on_del_done(removed: str) -> None:
                                refresh_file_browser(state)
                                state.status_msg = f"Deleted {removed}"

                            def _on_del_err(exc: Exception) -> None:
                                state.status_msg = f"Delete err: {exc}"

                            state._tasks.submit(f"del:{e.rel_path}", _do_del, on_done=_on_del_done, on_error=_on_del_err)
                            state._confirm_del = None
                        imgui.pop_style_color(2)
                    else:
                        imgui.push_style_color(imgui.Col_.button, (0.72, 0.20, 0.20, 0.85))
                        imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
                        if imgui.small_button(f"Del##fb_dl_{e.name}"):
                            state._confirm_del = e.rel_path
                        imgui.pop_style_color(2)

            imgui.end_table()
    imgui.end_child()

    if need_refresh:
        refresh_file_browser(state)

    if imgui.button("Close##fb", (100.0, 0.0)):
        state.is_open = False
        imgui.close_current_popup()
    imgui.end_popup()
