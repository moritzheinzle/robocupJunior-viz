"""Reusable ImGui design-system components (cards, 2-col property grids, pills, KPI tiles)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from imgui_bundle import imgui

from .theme import get_fonts, get_palette


@contextmanager
def bold_font() -> Iterator[None]:
    f = get_fonts().bold
    if f is not None:
        imgui.push_font(f, 0.0)
    try:
        yield
    finally:
        if f is not None:
            imgui.pop_font()


@contextmanager
def mono_font() -> Iterator[None]:
    f = get_fonts().mono
    if f is not None:
        imgui.push_font(f, 0.0)
    try:
        yield
    finally:
        if f is not None:
            imgui.pop_font()


def tone_color(tone: str) -> tuple[float, float, float, float]:
    pal = get_palette()
    return {
        "accent": pal.accent,
        "teal": pal.teal,
        "ok": pal.ok,
        "warn": pal.warn,
        "err": pal.err,
        "info": pal.info,
        "neutral": pal.text_muted,
    }.get(tone, pal.text_muted)


def badge(text: str, tone: str = "neutral", icon: str = "") -> None:
    """Draw a compact rounded semantic status pill inline."""
    pal = get_palette()
    col = tone_color(tone)
    label = f"{icon} {text}" if icon else text
    txt_sz = imgui.calc_text_size(label)
    pad_x, pad_y = 8.0, 3.0
    w = txt_sz.x + pad_x * 2.0
    h = txt_sz.y + pad_y * 2.0
    p0 = imgui.get_cursor_screen_pos()
    p1 = (p0.x + w, p0.y + h)
    dl = imgui.get_window_draw_list()
    bg_alpha = 0.20 if pal.dark else 0.14
    bd_alpha = 0.45 if pal.dark else 0.35
    dl.add_rect_filled(p0, p1, imgui.get_color_u32((col[0], col[1], col[2], bg_alpha)), h * 0.5)
    dl.add_rect(p0, p1, imgui.get_color_u32((col[0], col[1], col[2], bd_alpha)), rounding=h * 0.5, thickness=1.0)
    fg = col if pal.dark else (col[0] * 0.78, col[1] * 0.78, col[2] * 0.78, 1.0)
    dl.add_text((p0.x + pad_x, p0.y + pad_y), imgui.get_color_u32(fg), label)
    imgui.dummy((w, h))


def primary_button(
    label: str,
    icon: str = "",
    *,
    width: float = -1.0,
    height: float = 30.0,
    tone: str = "accent",
) -> bool:
    """Accented primary CTA button."""
    col = tone_color(tone)
    hov = (min(1.0, col[0] * 1.12), min(1.0, col[1] * 1.12), min(1.0, col[2] * 1.12), 1.0)
    act = (col[0] * 0.88, col[1] * 0.88, col[2] * 0.88, 1.0)
    imgui.push_style_color(imgui.Col_.button, col)
    imgui.push_style_color(imgui.Col_.button_hovered, hov)
    imgui.push_style_color(imgui.Col_.button_active, act)
    imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
    txt = f"{icon}  {label}" if icon else label
    clicked = imgui.button(txt, (width, height))
    imgui.pop_style_color(4)
    return clicked


def toggle_pill(
    label: str,
    active: bool,
    *,
    icon: str = "",
    tone: str = "accent",
    height: float = 28.0,
    tooltip: str = "",
) -> bool:
    """Rounded pill toggle button for toolbars and floating viewport HUD."""
    pal = get_palette()
    col = tone_color(tone)
    imgui.push_style_var(imgui.StyleVar_.frame_rounding, height * 0.5)
    imgui.push_style_var(imgui.StyleVar_.frame_padding, (11.0, 5.0))
    if active:
        hov = (min(1.0, col[0] * 1.12), min(1.0, col[1] * 1.12), min(1.0, col[2] * 1.12), 1.0)
        imgui.push_style_color(imgui.Col_.button, col)
        imgui.push_style_color(imgui.Col_.button_hovered, hov)
        imgui.push_style_color(imgui.Col_.button_active, col)
        imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
    else:
        bg = pal.input_bg
        hov = (bg[0] + 0.05, bg[1] + 0.05, bg[2] + 0.05, 1.0) if pal.dark else (bg[0] - 0.05, bg[1] - 0.05, bg[2] - 0.05, 1.0)
        imgui.push_style_color(imgui.Col_.button, bg)
        imgui.push_style_color(imgui.Col_.button_hovered, hov)
        imgui.push_style_color(imgui.Col_.button_active, hov)
        imgui.push_style_color(imgui.Col_.text, pal.text)
    txt = f"{icon} {label}" if (icon and label) else (icon or label)
    clicked = imgui.button(txt, (0.0, height))
    imgui.pop_style_color(4)
    imgui.pop_style_var(2)
    if tooltip and imgui.is_item_hovered():
        imgui.set_tooltip(tooltip)
    return clicked


@contextmanager
def section_card(
    title: str,
    icon: str = "",
    *,
    id_suffix: str = "",
    collapsible: bool = False,
    default_open: bool = True,
) -> Iterator[bool]:
    """Elevated rounded card container with bold icon+title header."""
    pal = get_palette()
    child_flags = imgui.ChildFlags_.borders | imgui.ChildFlags_.auto_resize_y
    imgui.push_style_color(imgui.Col_.child_bg, pal.card_bg)
    imgui.push_style_color(imgui.Col_.border, pal.border_subtle)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (11.0, 9.0))
    imgui.push_style_var(imgui.StyleVar_.child_rounding, 8.0)

    cid = f"##card_{title}_{id_suffix}"
    opened = True
    if imgui.begin_child(cid, (0.0, 0.0), child_flags):
        hdr = f"{icon}  {title}" if icon else title
        if collapsible:
            flags = imgui.TreeNodeFlags_.default_open if default_open else 0
            imgui.push_style_color(imgui.Col_.header, (0.0, 0.0, 0.0, 0.0))
            imgui.push_style_color(imgui.Col_.header_hovered, (pal.accent[0], pal.accent[1], pal.accent[2], 0.10))
            imgui.push_style_color(imgui.Col_.header_active, (pal.accent[0], pal.accent[1], pal.accent[2], 0.16))
            with bold_font():
                opened = imgui.collapsing_header(f"{hdr}##{id_suffix}", flags)
            imgui.pop_style_color(3)
            if opened:
                imgui.spacing()
        else:
            with bold_font():
                imgui.text_colored(pal.text, hdr)
            imgui.separator()
            imgui.spacing()
        yield opened
    else:
        yield False
    imgui.end_child()
    imgui.pop_style_var(2)
    imgui.pop_style_color(2)
    imgui.spacing()


@contextmanager
def prop_grid(grid_id: str, label_ratio: float = 0.43) -> Iterator[bool]:
    """Two-column Blender/Unreal style property grid (label left, full-width control right)."""
    tflags = imgui.TableFlags_.sizing_stretch_prop | imgui.TableFlags_.no_pad_outer_x
    if imgui.begin_table(f"##pg_{grid_id}", 2, tflags):
        imgui.table_setup_column("Label", imgui.TableColumnFlags_.width_stretch, label_ratio)
        imgui.table_setup_column("Control", imgui.TableColumnFlags_.width_stretch, 1.0 - label_ratio)
        yield True
        imgui.end_table()
    else:
        yield False


def prop_row(label: str, tooltip: str = "") -> None:
    """Advance to next two-column property row, drawing the muted label and setting control width."""
    pal = get_palette()
    imgui.table_next_row()
    imgui.table_set_column_index(0)
    imgui.align_text_to_frame_padding()
    imgui.text_colored(pal.text_muted, label)
    if tooltip and imgui.is_item_hovered():
        imgui.set_tooltip(tooltip)
    imgui.table_set_column_index(1)
    imgui.set_next_item_width(-1.0)


def stat_row(items: list[tuple[str, str, str]]) -> None:
    """Render a row of compact KPI stat tiles: ``[(label, value, tone), ...]``."""
    if not items:
        return
    pal = get_palette()
    tflags = imgui.TableFlags_.sizing_stretch_same
    if imgui.begin_table("##kpi_row", len(items), tflags):
        for idx, (label, value, tone) in enumerate(items):
            imgui.table_next_column()
            imgui.push_style_color(imgui.Col_.child_bg, pal.input_bg)
            imgui.push_style_color(imgui.Col_.border, pal.border_subtle)
            imgui.push_style_var(imgui.StyleVar_.window_padding, (8.0, 6.0))
            imgui.push_style_var(imgui.StyleVar_.child_rounding, 6.0)
            if imgui.begin_child(f"##kpi_{idx}_{label}", (0.0, 48.0), imgui.ChildFlags_.borders):
                imgui.text_colored(pal.text_muted, label)
                col = pal.text if tone == "neutral" else tone_color(tone)
                with mono_font():
                    imgui.text_colored(col, value)
            imgui.end_child()
            imgui.pop_style_var(2)
            imgui.pop_style_color(2)
        imgui.end_table()
    imgui.spacing()


def _op_pill_tone(op_name: str) -> str:
    """Map an OpenCV / pipeline op name to a harmonious semantic palette tone."""
    low = op_name.lower()
    if any(k in low for k in ("contour", "roi", "detect", "circle", "blob", "crop", "bbox", "victim", "match")):
        return "ok"
    if any(k in low for k in ("thresh", "otsu", "canny", "sobel", "laplac", "edge", "adaptive", "mask")):
        return "warn"
    if any(k in low for k in ("morph", "erode", "dilate", "open", "close", "kernel")):
        return "teal"
    if any(k in low for k in ("gray", "hsv", "lab", "rgb", "bgr", "blur", "gauss", "median", "bilateral", "clahe", "norm")):
        return "info"
    if any(k in low for k in ("warp", "undistort", "fisheye", "resize", "flip", "rot", "input", "source")):
        return "accent"
    tones = ("accent", "teal", "info", "warn", "ok")
    return tones[sum(ord(ch) for ch in low) % len(tones)]


def _draw_chain_arrow(height: float) -> None:
    """Draw a crisp vector right-arrow inline between node pills."""
    pal = get_palette()
    arrow_w = 12.0
    p0 = imgui.get_cursor_screen_pos()
    cy = p0.y + height * 0.5
    col = imgui.get_color_u32(pal.text_muted)
    dl = imgui.get_window_draw_list()
    dl.add_line((p0.x + 1.0, cy), (p0.x + arrow_w - 3.5, cy), col, 1.4)
    dl.add_triangle_filled(
        (p0.x + arrow_w - 1.0, cy),
        (p0.x + arrow_w - 5.5, cy - 3.2),
        (p0.x + arrow_w - 5.5, cy + 3.2),
        col,
    )
    imgui.dummy((arrow_w, height))


def node_chain_pills(ops: list[str]) -> None:
    """Render a horizontal wrapping flow of colored rounded op pills separated by arrows."""
    pal = get_palette()
    if not ops:
        imgui.text_colored(pal.text_muted, "No pipeline ops")
        return

    avail_w = max(80.0, imgui.get_content_region_avail().x)
    pad_x, pad_y = 8.0, 3.0
    arrow_w = 12.0
    gap = 4.0
    cur_x = 0.0
    dl = imgui.get_window_draw_list()
    bg_alpha = 0.20 if pal.dark else 0.13
    bd_alpha = 0.48 if pal.dark else 0.38

    for idx, raw_op in enumerate(ops):
        label = str(raw_op).strip() or "Op"
        txt_sz = imgui.calc_text_size(label)
        pill_w = txt_sz.x + pad_x * 2.0
        pill_h = txt_sz.y + pad_y * 2.0

        if idx > 0:
            needed = gap + arrow_w + gap + pill_w
            if cur_x > 0.0 and (cur_x + needed) > avail_w:
                cur_x = 0.0
            else:
                imgui.same_line(spacing=gap)
                _draw_chain_arrow(pill_h)
                imgui.same_line(spacing=gap)
                cur_x += gap + arrow_w + gap

        col = tone_color(_op_pill_tone(label))
        p0 = imgui.get_cursor_screen_pos()
        p1 = (p0.x + pill_w, p0.y + pill_h)
        dl.add_rect_filled(p0, p1, imgui.get_color_u32((col[0], col[1], col[2], bg_alpha)), pill_h * 0.5)
        dl.add_rect(p0, p1, imgui.get_color_u32((col[0], col[1], col[2], bd_alpha)), rounding=pill_h * 0.5, thickness=1.0)
        fg = col if pal.dark else (col[0] * 0.76, col[1] * 0.76, col[2] * 0.76, 1.0)
        dl.add_text((p0.x + pad_x, p0.y + pad_y), imgui.get_color_u32(fg), label)
        imgui.dummy((pill_w, pill_h))
        cur_x += pill_w
