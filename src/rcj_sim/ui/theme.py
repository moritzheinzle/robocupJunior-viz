"""Modern Dark-First & Light theme palette, typography, and FontAwesome 6 loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imgui_bundle
from imgui_bundle import icons_fontawesome_6 as fa6
from imgui_bundle import imgui


@dataclass
class ThemeFonts:
    regular: Any = None
    bold: Any = None
    mono: Any = None
    icon_lg: Any = None
    loaded: bool = False


@dataclass(frozen=True)
class ThemePalette:
    dark: bool
    canvas_bg: tuple[float, float, float, float]
    panel_bg: tuple[float, float, float, float]
    card_bg: tuple[float, float, float, float]
    input_bg: tuple[float, float, float, float]
    rail_bg: tuple[float, float, float, float]
    pill_bg: tuple[float, float, float, float]
    border: tuple[float, float, float, float]
    border_subtle: tuple[float, float, float, float]
    text: tuple[float, float, float, float]
    text_muted: tuple[float, float, float, float]
    accent: tuple[float, float, float, float]
    accent_hover: tuple[float, float, float, float]
    teal: tuple[float, float, float, float]
    ok: tuple[float, float, float, float]
    warn: tuple[float, float, float, float]
    err: tuple[float, float, float, float]
    info: tuple[float, float, float, float]


RADIUS = 6.0
RADIUS_MODAL = 8.0

DARK_PALETTE = ThemePalette(
    dark=True,
    canvas_bg=(0.055, 0.059, 0.067, 1.0),     # #0E0F11 neutral graphite
    panel_bg=(0.078, 0.082, 0.094, 1.0),      # #141518
    card_bg=(0.106, 0.114, 0.129, 1.0),       # #1B1D21
    input_bg=(0.137, 0.149, 0.169, 1.0),      # #23262B
    rail_bg=(0.043, 0.047, 0.055, 1.0),       # #0B0C0E
    pill_bg=(0.078, 0.082, 0.094, 0.94),      # clean dark glass
    border=(0.188, 0.196, 0.220, 1.0),        # #303238 neutral zinc
    border_subtle=(0.145, 0.153, 0.173, 0.90),  # #25272C
    text=(0.945, 0.949, 0.957, 1.0),          # #F1F2F4
    text_muted=(0.569, 0.584, 0.620, 1.0),    # #91959E
    accent=(0.063, 0.725, 0.506, 1.0),        # #10B981 crisp emerald
    accent_hover=(0.204, 0.827, 0.600, 1.0),  # #34D399
    teal=(0.078, 0.722, 0.651, 1.0),          # #14B8A6
    ok=(0.133, 0.773, 0.369, 1.0),            # #22C55E
    warn=(0.961, 0.620, 0.043, 1.0),          # #F59E0B
    err=(0.937, 0.267, 0.267, 1.0),           # #EF4444
    info=(0.745, 0.761, 0.796, 1.0),          # #BEC2CB clean neutral silver
)

LIGHT_PALETTE = ThemePalette(
    dark=False,
    canvas_bg=(0.933, 0.937, 0.945, 1.0),     # #EEEFF1 neutral
    panel_bg=(0.961, 0.965, 0.969, 1.0),      # #F5F6F7
    card_bg=(1.000, 1.000, 1.000, 1.0),       # #FFFFFF
    input_bg=(0.918, 0.922, 0.933, 1.0),      # #EAEBEE
    rail_bg=(0.945, 0.949, 0.957, 1.0),       # #F1F2F4
    pill_bg=(0.988, 0.988, 0.992, 0.95),
    border=(0.820, 0.827, 0.847, 1.0),        # #D1D3D8
    border_subtle=(0.882, 0.886, 0.902, 0.95),  # #E1E2E6
    text=(0.094, 0.098, 0.110, 1.0),          # #18191C
    text_muted=(0.420, 0.435, 0.471, 1.0),    # #6B6F78
    accent=(0.020, 0.588, 0.412, 1.0),        # #059669 refined emerald
    accent_hover=(0.063, 0.725, 0.506, 1.0),
    teal=(0.051, 0.580, 0.533, 1.0),          # #0D9488
    ok=(0.086, 0.639, 0.290, 1.0),            # #16A34A
    warn=(0.851, 0.467, 0.024, 1.0),          # #D97706
    err=(0.863, 0.149, 0.149, 1.0),           # #DC2626
    info=(0.322, 0.337, 0.373, 1.0),          # #52565F neutral slate
)

_FONTS = ThemeFonts()
_CURRENT_PALETTE: ThemePalette = DARK_PALETTE


def get_palette(dark: bool | None = None) -> ThemePalette:
    if dark is None:
        return _CURRENT_PALETTE
    return DARK_PALETTE if dark else LIGHT_PALETTE


def get_fonts() -> ThemeFonts:
    return _FONTS


def _imgui_assets_fonts_dir() -> Path:
    return Path(imgui_bundle.__file__).resolve().parent / "assets" / "fonts"


def init_ui_fonts(base_px: float = 15.5) -> ThemeFonts:
    """Load bundled Roboto Regular/Bold + Inconsolata Mono merged with FontAwesome 6 icons.

    Must be called after ``imgui.create_context()`` and before ``GlfwRenderer(window)``
    so the font atlas is built and uploaded cleanly.
    """
    global _FONTS
    io = imgui.get_io()
    fonts_dir = _imgui_assets_fonts_dir()
    roboto_reg = fonts_dir / "Roboto" / "Roboto-Regular.ttf"
    roboto_bold = fonts_dir / "Roboto" / "Roboto-Bold.ttf"
    mono_ttf = fonts_dir / "Inconsolata-Medium.ttf"
    fa6_otf = fonts_dir / "Font_Awesome_6_Free-Solid-900.otf"

    if not roboto_reg.is_file():
        _FONTS = ThemeFonts(loaded=False)
        return _FONTS

    io.fonts.clear()

    def _merge_fa(size_px: float) -> None:
        if not fa6_otf.is_file():
            return
        cfg = imgui.ImFontConfig()
        cfg.merge_mode = True
        cfg.pixel_snap_h = True
        cfg.glyph_min_advance_x = size_px * 1.05
        io.fonts.add_font_from_file_ttf(str(fa6_otf), size_px * 0.92, cfg)

    reg_cfg = imgui.ImFontConfig()
    reg_cfg.oversample_h = 2
    reg_cfg.oversample_v = 2
    f_reg = io.fonts.add_font_from_file_ttf(str(roboto_reg), base_px, reg_cfg)
    _merge_fa(base_px)

    bold_cfg = imgui.ImFontConfig()
    bold_cfg.oversample_h = 2
    bold_cfg.oversample_v = 2
    bold_path = roboto_bold if roboto_bold.is_file() else roboto_reg
    f_bold = io.fonts.add_font_from_file_ttf(str(bold_path), base_px + 0.5, bold_cfg)
    _merge_fa(base_px + 0.5)

    mono_cfg = imgui.ImFontConfig()
    mono_cfg.oversample_h = 2
    mono_cfg.oversample_v = 2
    mono_path = mono_ttf if mono_ttf.is_file() else roboto_reg
    f_mono = io.fonts.add_font_from_file_ttf(str(mono_path), base_px - 0.5, mono_cfg)
    _merge_fa(base_px - 0.5)

    # Dedicated larger icon font for the left navigation rail
    f_icon_lg = None
    if fa6_otf.is_file():
        ic_cfg = imgui.ImFontConfig()
        ic_cfg.pixel_snap_h = True
        f_icon_lg = io.fonts.add_font_from_file_ttf(str(fa6_otf), 18.0, ic_cfg)

    io.font_default = f_reg
    _FONTS = ThemeFonts(
        regular=f_reg,
        bold=f_bold,
        mono=f_mono,
        icon_lg=f_icon_lg,
        loaded=True,
    )
    return _FONTS


def apply_ui_theme(dark: bool = True) -> bool:
    """Apply the Modern Dark-First (Rerun.io / Linear) or refined Light theme."""
    global _CURRENT_PALETTE
    pal = DARK_PALETTE if dark else LIGHT_PALETTE
    _CURRENT_PALETTE = pal

    style = imgui.get_style()
    style.window_rounding = RADIUS
    style.child_rounding = RADIUS
    style.frame_rounding = RADIUS
    style.popup_rounding = RADIUS
    style.scrollbar_rounding = RADIUS
    style.grab_rounding = RADIUS
    style.tab_rounding = RADIUS

    style.window_padding = (12.0, 10.0)
    style.frame_padding = (10.0, 5.0)
    style.item_spacing = (8.0, 7.0)
    style.item_inner_spacing = (6.0, 4.0)
    style.indent_spacing = 14.0
    style.scrollbar_size = 10.0
    style.grab_min_size = 10.0

    style.window_border_size = 1.0
    style.child_border_size = 1.0
    style.frame_border_size = 0.0 if dark else 1.0
    style.popup_border_size = 1.0
    style.tab_bar_border_size = 1.0
    style.tab_bar_overline_size = 2.0
    style.window_title_align = (0.0, 0.5)
    style.window_menu_button_position = imgui.Dir.none

    bg_hover = (0.180, 0.192, 0.216, 1.0) if dark else (0.875, 0.882, 0.898, 1.0)
    bg_active = (0.224, 0.239, 0.267, 1.0) if dark else (0.820, 0.827, 0.847, 1.0)
    title_bg = (0.055, 0.059, 0.067, 1.0) if dark else (0.933, 0.937, 0.945, 1.0)
    title_act = (0.086, 0.090, 0.102, 1.0) if dark else (0.961, 0.965, 0.969, 1.0)
    tab_dim = (0.059, 0.063, 0.071, 1.0) if dark else (0.937, 0.941, 0.949, 1.0)
    tab_dim_sel = (0.094, 0.098, 0.110, 1.0) if dark else (0.973, 0.976, 0.980, 1.0)

    style.set_color_(imgui.Col_.text, pal.text)
    style.set_color_(imgui.Col_.text_disabled, pal.text_muted)
    style.set_color_(imgui.Col_.window_bg, pal.panel_bg)
    style.set_color_(imgui.Col_.child_bg, pal.card_bg)
    style.set_color_(imgui.Col_.popup_bg, pal.card_bg)
    style.set_color_(imgui.Col_.border, pal.border)
    style.set_color_(imgui.Col_.border_shadow, (0.0, 0.0, 0.0, 0.0))
    style.set_color_(imgui.Col_.docking_empty_bg, pal.canvas_bg)

    style.set_color_(imgui.Col_.frame_bg, pal.input_bg)
    style.set_color_(imgui.Col_.frame_bg_hovered, bg_hover)
    style.set_color_(imgui.Col_.frame_bg_active, bg_active)

    style.set_color_(imgui.Col_.title_bg, title_bg)
    style.set_color_(imgui.Col_.title_bg_active, title_act)
    style.set_color_(imgui.Col_.title_bg_collapsed, title_bg)
    style.set_color_(imgui.Col_.menu_bar_bg, pal.rail_bg)

    style.set_color_(imgui.Col_.scrollbar_bg, (0.0, 0.0, 0.0, 0.0))
    style.set_color_(imgui.Col_.scrollbar_grab, pal.border)
    style.set_color_(imgui.Col_.scrollbar_grab_hovered, pal.text_muted)
    style.set_color_(imgui.Col_.scrollbar_grab_active, pal.accent)

    style.set_color_(imgui.Col_.check_mark, pal.accent)
    style.set_color_(imgui.Col_.slider_grab, pal.accent)
    style.set_color_(imgui.Col_.slider_grab_active, pal.accent_hover)

    style.set_color_(imgui.Col_.button, pal.input_bg)
    style.set_color_(imgui.Col_.button_hovered, bg_hover)
    style.set_color_(imgui.Col_.button_active, bg_active)

    style.set_color_(imgui.Col_.header, pal.input_bg)
    style.set_color_(imgui.Col_.header_hovered, bg_hover)
    style.set_color_(imgui.Col_.header_active, bg_active)

    style.set_color_(imgui.Col_.separator, pal.border_subtle)
    style.set_color_(imgui.Col_.separator_hovered, pal.accent)
    style.set_color_(imgui.Col_.separator_active, pal.accent_hover)

    style.set_color_(imgui.Col_.tab, title_bg)
    style.set_color_(imgui.Col_.tab_hovered, bg_hover)
    style.set_color_(imgui.Col_.tab_selected, pal.card_bg)
    style.set_color_(imgui.Col_.tab_selected_overline, pal.accent)
    style.set_color_(imgui.Col_.tab_dimmed, tab_dim)
    style.set_color_(imgui.Col_.tab_dimmed_selected, tab_dim_sel)
    style.set_color_(
        imgui.Col_.tab_dimmed_selected_overline,
        (pal.accent[0], pal.accent[1], pal.accent[2], 0.35),
    )

    style.set_color_(imgui.Col_.plot_histogram, pal.teal)
    style.set_color_(imgui.Col_.plot_histogram_hovered, pal.accent)
    style.set_color_(imgui.Col_.table_header_bg, pal.input_bg)
    style.set_color_(imgui.Col_.table_border_strong, pal.border)
    style.set_color_(imgui.Col_.table_border_light, pal.border_subtle)
    style.set_color_(
        imgui.Col_.table_row_bg_alt,
        (1.0, 1.0, 1.0, 0.022) if dark else (0.0, 0.0, 0.0, 0.020),
    )
    style.set_color_(imgui.Col_.docking_preview, (pal.accent[0], pal.accent[1], pal.accent[2], 0.35))
    return dark


__all__ = [
    "DARK_PALETTE",
    "LIGHT_PALETTE",
    "ThemeFonts",
    "ThemePalette",
    "apply_ui_theme",
    "fa6",
    "get_fonts",
    "get_palette",
    "init_ui_fonts",
]
