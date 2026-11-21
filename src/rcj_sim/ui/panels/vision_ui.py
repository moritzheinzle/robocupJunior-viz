"""ImGui Dockable Node-Graph & Dual-Display UI for the Vision tab."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any

from imgui_bundle import imgui, imgui_node_editor as ed

from ...vision_cpp_export import deploy_vision_cpp_to_cm5, export_graph_to_cpp
from ...vision_pipeline import (
    NODE_CATALOG,
    NODE_CATALOG_MAP,
    VISION_PRESETS,
    VisionGraph,
    VisionNode,
    build_default_smiley_graph,
    build_preset_graph,
    load_vision_graph,
    save_vision_graph,
)
from ..components import badge, bold_font, mono_font, primary_button, toggle_pill
from ..theme import fa6, get_palette
from .file_browser import FileBrowserState, draw_file_browser_modal, open_file_browser

SOURCE_MODES = [
    "Victim View (3D Capture)",
    "Live Dual Cams (Left & Right)",
    "Live Left Cam",
    "Live Right Cam",
    "CM5 Cam Left",
    "External Live Right Cam (API)",
    "External Dual Cams (API)",
]

CAT_COLORS: dict[str, tuple[float, float, float, float]] = {
    "I/O": (0.12, 0.52, 0.85, 1.0),
    "Color": (0.62, 0.36, 0.82, 1.0),
    "Preprocess": (0.14, 0.62, 0.68, 1.0),
    "Threshold": (0.85, 0.52, 0.14, 1.0),
    "Morphology": (0.72, 0.36, 0.52, 1.0),
    "Edges": (0.36, 0.54, 0.86, 1.0),
    "Combine": (0.45, 0.55, 0.65, 1.0),
    "Logic": (0.82, 0.42, 0.22, 1.0),
    "Enhance": (0.14, 0.62, 0.68, 1.0),
    "ROI / Smiley": (0.16, 0.68, 0.42, 1.0),
}


@dataclass
class VisionTab:
    name: str = "Proto 1"
    graph: VisionGraph = field(default_factory=build_default_smiley_graph)
    source_mode: int = 0
    preset_idx: int = 0
    selected_node_id: int | None = None
    editor_ctx: Any = None
    pending_fit: bool = True


@dataclass
class VisionState:
    tabs: list[VisionTab] = field(default_factory=lambda: [VisionTab(name="Proto 1")])
    active_tab_idx: int = 0
    dual_show_raw: bool = False
    inspect_selected_node: bool = True
    preset_name: str = "smiley_default.json"
    status_msg: str = ""
    left_tex_glo: int = 0
    right_tex_glo: int = 0
    roi_crop_glos: list[int] = field(default_factory=list)
    left_label: str = "Raw Source"
    right_label: str = "Pipeline Output"
    right_aspect: float = 4.0 / 3.0
    context_spawn_pos: tuple[float, float] = (280.0, 180.0)
    context_link_id: int = 0
    _tab_seq: int = 1
    file_browser: FileBrowserState = field(default_factory=FileBrowserState)

    @property
    def active_tab(self) -> VisionTab:
        if not self.tabs:
            self.tabs.append(VisionTab(name="Proto 1"))
        self.active_tab_idx = max(0, min(self.active_tab_idx, len(self.tabs) - 1))
        return self.tabs[self.active_tab_idx]

    @property
    def graph(self) -> VisionGraph:
        return self.active_tab.graph

    @graph.setter
    def graph(self, g: VisionGraph) -> None:
        self.active_tab.graph = g

    @property
    def source_mode(self) -> int:
        return self.active_tab.source_mode

    @source_mode.setter
    def source_mode(self, val: int) -> None:
        self.active_tab.source_mode = int(val)

    @property
    def preset_idx(self) -> int:
        return self.active_tab.preset_idx

    @preset_idx.setter
    def preset_idx(self, val: int) -> None:
        self.active_tab.preset_idx = int(val)

    @property
    def selected_node_id(self) -> int | None:
        return self.active_tab.selected_node_id

    @selected_node_id.setter
    def selected_node_id(self, val: int | None) -> None:
        self.active_tab.selected_node_id = val

    @property
    def editor_ctx(self) -> Any:
        return self.active_tab.editor_ctx

    @editor_ctx.setter
    def editor_ctx(self, ctx: Any) -> None:
        self.active_tab.editor_ctx = ctx

    @property
    def pending_fit(self) -> bool:
        return self.active_tab.pending_fit

    @pending_fit.setter
    def pending_fit(self, val: bool) -> None:
        self.active_tab.pending_fit = bool(val)

    def add_tab(self, clone_current: bool = False) -> VisionTab:
        self._tab_seq += 1
        cur = self.active_tab
        g = VisionGraph.from_dict(cur.graph.to_dict()) if clone_current else build_default_smiley_graph()
        g.set_source_mode(cur.source_mode)
        tab = VisionTab(
            name=f"Proto {self._tab_seq}",
            graph=g,
            source_mode=cur.source_mode,
            preset_idx=cur.preset_idx if clone_current else 0,
        )
        self.tabs.append(tab)
        self.active_tab_idx = len(self.tabs) - 1
        return tab

    def close_tab(self, idx: int) -> None:
        if len(self.tabs) <= 1 or not (0 <= idx < len(self.tabs)):
            return
        tab = self.tabs.pop(idx)
        if getattr(tab, "editor_ctx", None) is not None:
            try:
                ed.destroy_editor(tab.editor_ctx)
            except Exception:
                pass
            tab.editor_ctx = None
        self.active_tab_idx = max(0, min(self.active_tab_idx, len(self.tabs) - 1))


def _pin_color(pin_type: str) -> tuple[float, float, float, float]:
    if pin_type == "mask":
        return (0.95, 0.62, 0.12, 1.0)
    if pin_type == "contours":
        return (0.18, 0.78, 0.45, 1.0)
    if pin_type == "text":
        return (0.78, 0.48, 0.92, 1.0)
    return (0.14, 0.62, 0.92, 1.0)


def _draw_node_params(node: VisionNode) -> None:
    """Render compact inline OpenCV parameter widgets inside a graph node."""
    op = node.op
    p = node.params
    imgui.push_item_width(142.0)

    if op == "source":
        _, p["source_mode"] = imgui.combo("##src", int(p.get("source_mode", 0)), SOURCE_MODES)
    elif op == "grayscale":
        _, p["mode"] = imgui.combo("Mode##gs", int(p.get("mode", 0)), ["BGR->Gray", "LAB L", "HSV V", "HSV Sat", "RGB Contrast"])
    elif op == "color_convert":
        _, p["space"] = imgui.combo("Space##cc", int(p.get("space", 0)), ["HSV", "LAB", "YCrCb"])
    elif op == "channel_split":
        ch = max(0, min(2, int(p.get("channel", 0))))
        _, p["channel"] = imgui.combo("Ch##cs", ch, ["0 (B / H / L / Y)", "1 (G / S / A / Cr)", "2 (R / V / B / Cb)"])
    elif op == "clahe":
        _, p["clip_limit"] = imgui.slider_float("Clip##cl", float(p.get("clip_limit", 2.5)), 0.5, 12.0, "%.1f")
        _, p["tile_grid"] = imgui.slider_int("Grid##cl", int(p.get("tile_grid", 8)), 2, 24)
    elif op == "gamma":
        _, p["gamma"] = imgui.slider_float("Gam##gm", float(p.get("gamma", 1.0)), 0.2, 3.0, "%.2f")
        _, p["gain"] = imgui.slider_float("Gain##gm", float(p.get("gain", 1.0)), 0.3, 2.5, "%.2f")
    elif op == "hist_eq":
        _, p["mode"] = imgui.combo("Mode##he", int(p.get("mode", 0)), ["LAB L", "Gray"])
    elif op == "blur":
        _, p["method"] = imgui.combo("Type##bl", int(p.get("method", 0)), ["Gaussian", "Median", "Bilateral"])
        _, k = imgui.slider_int("K##bl", int(p.get("ksize", 5)), 1, 21)
        p["ksize"] = k | 1
        _, p["sigma"] = imgui.slider_float("Sig##bl", float(p.get("sigma", 1.2)), 0.1, 6.0, "%.1f")
    elif op == "sharpen":
        _, p["amount"] = imgui.slider_float("Amt##sh", float(p.get("amount", 1.2)), 0.1, 4.0, "%.2f")
        _, r = imgui.slider_int("Rad##sh", int(p.get("radius", 3)), 3, 15)
        p["radius"] = r | 1
    elif op == "normalize":
        _, p["minmax"] = imgui.checkbox("MinMax##nm", bool(p.get("minmax", True)))
        if not p["minmax"]:
            _, p["alpha"] = imgui.slider_float("Gain##nm", float(p.get("alpha", 1.2)), 0.2, 4.0, "%.2f")
            _, p["beta"] = imgui.slider_float("Bias##nm", float(p.get("beta", 0.0)), -100.0, 100.0, "%.0f")
    elif op == "threshold":
        _, p["mode"] = imgui.combo("Mode##th", int(p.get("mode", 3)), ["Binary", "Bin Inv", "Otsu", "Otsu Inv", "Triangle", "Tri Inv"])
        if int(p["mode"]) < 2:
            _, p["thresh"] = imgui.slider_int("Val##th", int(p.get("thresh", 120)), 0, 255)
    elif op == "adaptive_thresh":
        _, p["method"] = imgui.combo("Meth##at", int(p.get("method", 1)), ["Mean", "Gaussian"])
        _, b = imgui.slider_int("Blk##at", int(p.get("block_size", 21)), 3, 75)
        p["block_size"] = b | 1
        _, p["c_val"] = imgui.slider_int("C##at", int(p.get("c_val", 6)), -25, 35)
        _, p["invert"] = imgui.checkbox("Invert##at", bool(p.get("invert", True)))
    elif op == "hsv_range":
        _, p["h_min"] = imgui.slider_int("H min##hr", int(p.get("h_min", 0)), 0, 179)
        _, p["h_max"] = imgui.slider_int("H max##hr", int(p.get("h_max", 179)), 0, 179)
        _, p["s_min"] = imgui.slider_int("S min##hr", int(p.get("s_min", 0)), 0, 255)
        _, p["s_max"] = imgui.slider_int("S max##hr", int(p.get("s_max", 255)), 0, 255)
        _, p["v_min"] = imgui.slider_int("V min##hr", int(p.get("v_min", 0)), 0, 255)
        _, p["v_max"] = imgui.slider_int("V max##hr", int(p.get("v_max", 255)), 0, 255)
        _, p["invert"] = imgui.checkbox("Invert##hr", bool(p.get("invert", False)))
    elif op == "lab_range":
        _, p["l_min"] = imgui.slider_int("L min##lr", int(p.get("l_min", 0)), 0, 255)
        _, p["l_max"] = imgui.slider_int("L max##lr", int(p.get("l_max", 255)), 0, 255)
        _, p["a_min"] = imgui.slider_int("A min##lr", int(p.get("a_min", 0)), 0, 255)
        _, p["a_max"] = imgui.slider_int("A max##lr", int(p.get("a_max", 255)), 0, 255)
        _, p["b_min"] = imgui.slider_int("B min##lr", int(p.get("b_min", 0)), 0, 255)
        _, p["b_max"] = imgui.slider_int("B max##lr", int(p.get("b_max", 255)), 0, 255)
        _, p["invert"] = imgui.checkbox("Invert##lr", bool(p.get("invert", False)))
    elif op == "morphology":
        _, p["op"] = imgui.combo("Op##mo", int(p.get("op", 1)), ["Open", "Close", "Erode", "Dilate", "Gradient", "TopHat", "BlackHat"])
        _, p["shape"] = imgui.combo("Ker##mo", int(p.get("shape", 1)), ["Rect", "Ellipse"])
        _, k = imgui.slider_int("K##mo", int(p.get("ksize", 3)), 1, 19)
        p["ksize"] = k | 1
        _, p["iterations"] = imgui.slider_int("Iter##mo", int(p.get("iterations", 1)), 1, 6)
    elif op == "blob_filter":
        _, p["min_area"] = imgui.slider_int("MinA##bf", int(p.get("min_area", 80)), 5, 5000)
        _, p["max_area"] = imgui.slider_int("MaxA##bf", int(p.get("max_area", 60000)), 200, 150000)
    elif op == "canny":
        _, p["t1"] = imgui.slider_int("T1##cn", int(p.get("t1", 50)), 0, 255)
        _, p["t2"] = imgui.slider_int("T2##cn", int(p.get("t2", 150)), 0, 255)
    elif op == "sobel_laplacian":
        _, p["method"] = imgui.combo("Op##sl", int(p.get("method", 0)), ["Sobel Mag", "Laplacian"])
        _, k = imgui.slider_int("K##sl", int(p.get("ksize", 3)), 1, 7)
        p["ksize"] = k | 1
    elif op == "distance_transform":
        _, p["metric"] = imgui.combo("Dist##dt", int(p.get("metric", 0)), ["L2", "L1"])
    elif op == "bitwise":
        _, p["op"] = imgui.combo("Op##bw", int(p.get("op", 0)), ["Mask Img", "AND", "OR", "XOR", "Subtract", "Mask (White BG)"])
    elif op == "overlay":
        _, p["alpha"] = imgui.slider_float("Alpha##ov", float(p.get("alpha", 0.45)), 0.05, 1.0, "%.2f")
        _, p["color_idx"] = imgui.combo("Col##ov", int(p.get("color_idx", 0)), ["Green", "Cyan", "Yellow", "Red"])
    elif op == "find_contours":
        _, p["mode"] = imgui.combo("Mode##fc", int(p.get("mode", 0)), ["External", "Tree", "List"])
        _, p["min_area"] = imgui.slider_int("MinA##fc", int(p.get("min_area", 120)), 10, 5000)
        _, p["max_area"] = imgui.slider_int("MaxA##fc", int(p.get("max_area", 80000)), 500, 200000)
    elif op == "ellipse_filter":
        _, p["min_area"] = imgui.slider_int("MinA##ef", int(p.get("min_area", 180)), 20, 8000)
        _, p["max_area"] = imgui.slider_int("MaxA##ef", int(p.get("max_area", 45000)), 500, 150000)
        _, p["min_aspect"] = imgui.slider_float("MinAsp##ef", float(p.get("min_aspect", 0.55)), 0.1, 1.0, "%.2f")
        _, p["max_aspect"] = imgui.slider_float("MaxAsp##ef", float(p.get("max_aspect", 1.80)), 1.0, 3.0, "%.2f")
        _, p["min_circularity"] = imgui.slider_float("MinCirc##ef", float(p.get("min_circularity", 0.45)), 0.05, 1.0, "%.2f")
        _, p["min_solidity"] = imgui.slider_float("MinSol##ef", float(p.get("min_solidity", 0.65)), 0.1, 1.0, "%.2f")
        _, p["draw_ellipse"] = imgui.checkbox("Ellipse##ef", bool(p.get("draw_ellipse", True)))
        imgui.same_line()
        _, p["draw_bbox"] = imgui.checkbox("Box##ef", bool(p.get("draw_bbox", True)))
    elif op == "symmetry_score":
        _, p["min_area"] = imgui.slider_int("MinA##sy", int(p.get("min_area", 180)), 20, 8000)
        _, p["min_aspect"] = imgui.slider_float("MinAsp##sy", float(p.get("min_aspect", 0.55)), 0.1, 1.0, "%.2f")
        _, p["min_circ"] = imgui.slider_float("MinCirc##sy", float(p.get("min_circ", 0.45)), 0.05, 1.0, "%.2f")
        _, p["min_inner_contrast"] = imgui.slider_float("Contrast##sy", float(p.get("min_inner_contrast", 14.0)), 2.0, 60.0, "%.1f")
    elif op == "roi_crop":
        _, p["index"] = imgui.slider_int("ROI##rc", int(p.get("index", 0)), 0, 5)
        _, p["pad"] = imgui.slider_int("Pad##rc", int(p.get("pad", 0)), 0, 60)
        _, p["square_pad"] = imgui.checkbox("Square##rc", bool(p.get("square_pad", False)))
        imgui.same_line()
        _, p["fit_view"] = imgui.checkbox("Fit##rc", bool(p.get("fit_view", False)))
    elif op == "pad_square":
        _, p["color"] = imgui.combo("Fill##ps", int(p.get("color", 0)), ["White (255)", "Black (0)", "Gray (128)"])
    elif op == "resize":
        _, p["preset"] = imgui.combo("Size##rs", int(p.get("preset", 1)), ["32x32", "64x64", "128x128", "Custom"])
        if int(p["preset"]) == 3:
            _, p["width"] = imgui.slider_int("W##rs", int(p.get("width", 64)), 8, 512)
            _, p["height"] = imgui.slider_int("H##rs", int(p.get("height", 64)), 8, 512)
        _, p["interp"] = imgui.combo("Interp##rs", int(p.get("interp", 0)), ["Auto", "Nearest", "Linear", "Area", "Cubic"])
    elif op == "invert":
        pass
    elif op == "undistort":
        _, p["model"] = imgui.combo("Model##ud", int(p.get("model", 0)), ["Fisheye (KB)", "Pinhole"])
        _, p["balance"] = imgui.slider_float("Bal##ud", float(p.get("balance", 0.0)), 0.0, 1.0, "%.2f")
        _, p["fov_scale"] = imgui.slider_float("FOVx##ud", float(p.get("fov_scale", 1.0)), 0.3, 2.0, "%.2f")
    elif op == "smiley_32x32":
        _, p["size"] = imgui.combo("Size##s32", int(p.get("size", 0)), ["32x32", "64x64", "128x128"])
        _, p["mode"] = imgui.combo("Out##s32", int(p.get("mode", 2)), ["Grayscale", "Otsu Bin", "Adaptive Bin", "As-Is"])
        _, p["index"] = imgui.slider_int("ROI##s32", int(p.get("index", 0)), 0, 5)
        _, p["pad"] = imgui.slider_int("Pad##s32", int(p.get("pad", 4)), 0, 24)
        _, p["square_pad"] = imgui.checkbox("Square##s32", bool(p.get("square_pad", True)))
        imgui.same_line()
        _, p["invert"] = imgui.checkbox("Inv##s32", bool(p.get("invert", False)))
    elif op == "smiley_algo":
        _, p["curve_thresh"] = imgui.slider_float("Curve##sa", float(p.get("curve_thresh", 1.4)), 0.4, 4.0, "%.2f")
        _, p["invert"] = imgui.checkbox("Inv Strokes##sa", bool(p.get("invert", True)))
    elif op == "cognitive_rings":
        _, p["num_rays"] = imgui.slider_int("Rays##cr", int(p.get("num_rays", 16)), 4, 48)
        _, p["sat_thresh"] = imgui.slider_int("SatMin##cr", int(p.get("sat_thresh", 55)), 15, 160)
        _, p["val_black"] = imgui.slider_int("BlkMax##cr", int(p.get("val_black", 65)), 15, 140)
        _, p["index"] = imgui.slider_int("ROI##cr", int(p.get("index", 0)), 0, 5)
        _, p["only_when_cognitive"] = imgui.checkbox("Gate on CNN=='cognitive'##cr", bool(p.get("only_when_cognitive", True)))
    elif op == "onnx_classifier":
        imgui.set_next_item_width(140.0)
        _, p["onnx_path"] = imgui.input_text("ONNX##ox", str(p.get("onnx_path", "models/smiley_32x32.onnx")))
        _, p["conf_thresh"] = imgui.slider_float("Conf##ox", float(p.get("conf_thresh", 0.55)), 0.1, 0.99, "%.2f")
    elif op == "hough_circles":
        _, p["dp"] = imgui.slider_float("dp##hc", float(p.get("dp", 1.2)), 1.0, 2.5, "%.1f")
        _, p["min_dist"] = imgui.slider_int("Dist##hc", int(p.get("min_dist", 28)), 5, 120)
        _, p["param1"] = imgui.slider_int("P1##hc", int(p.get("param1", 100)), 20, 250)
        _, p["param2"] = imgui.slider_int("P2##hc", int(p.get("param2", 32)), 10, 120)
        _, p["min_radius"] = imgui.slider_int("Rmin##hc", int(p.get("min_radius", 8)), 2, 100)
        _, p["max_radius"] = imgui.slider_int("Rmax##hc", int(p.get("max_radius", 110)), 10, 250)

    imgui.pop_item_width()


def _live_detection_label(graph: VisionGraph) -> str:
    """Extract the most relevant live detection/classification string from graph nodes."""
    priority = ("cognitive_rings", "onnx_classifier", "smiley_algo")
    for op in priority:
        for node in graph.nodes.values():
            if node.op == op and not node.bypass and node.last_info:
                info = node.last_info.strip()
                if info and info.lower() not in ("skipped", "none", "-"):
                    return info
    return ""


def _draw_fitted_image(
    tex_glo: int,
    label: str,
    aspect: float,
    max_h: float,
    *,
    icon: str = "",
    header_col: tuple[float, float, float, float] | None = None,
    card_id: str = "##VisionCamCard",
    dark_theme: bool = True,
) -> None:
    pal = get_palette(dark_theme)
    card_h = max(130.0, max_h)
    imgui.push_style_color(imgui.Col_.child_bg, pal.canvas_bg)
    imgui.push_style_color(imgui.Col_.border, pal.border_subtle)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (10.0, 8.0))
    imgui.push_style_var(imgui.StyleVar_.child_rounding, 7.0)

    if imgui.begin_child(card_id, (0.0, card_h), imgui.ChildFlags_.borders):
        hdr = f"{icon}  {label}" if icon else label
        with bold_font():
            imgui.text_colored(header_col or pal.text, hdr)
        imgui.separator()

        avail = imgui.get_content_region_avail()
        if tex_glo == 0:
            msg = "Waiting for frame..."
            ts = imgui.calc_text_size(msg)
            imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, (avail.x - ts.x) * 0.5))
            imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + max(0.0, (avail.y - ts.y) * 0.5))
            imgui.text_colored(pal.text_muted, msg)
        else:
            aw = max(64.0, avail.x)
            ah = max(48.0, avail.y)
            safe_aspect = max(0.2, float(aspect))
            if aw / ah > safe_aspect:
                img_h = ah
                img_w = img_h * safe_aspect
            else:
                img_w = aw
                img_h = img_w / safe_aspect
            cur_x = imgui.get_cursor_pos_x()
            cur_y = imgui.get_cursor_pos_y()
            imgui.set_cursor_pos_x(cur_x + (aw - img_w) * 0.5)
            imgui.set_cursor_pos_y(cur_y + (ah - img_h) * 0.5)
            p0 = imgui.get_cursor_screen_pos()
            imgui.image(imgui.ImTextureRef(tex_glo), (img_w, img_h), uv0=(0, 1), uv1=(1, 0))
            dl = imgui.get_window_draw_list()
            dl.add_rect(
                p0,
                (p0.x + img_w, p0.y + img_h),
                imgui.get_color_u32(pal.border),
                rounding=2.0,
                thickness=1.0,
            )
    imgui.end_child()
    imgui.pop_style_var(2)
    imgui.pop_style_color(2)


def _ensure_editor(state: VisionState) -> None:
    if state.editor_ctx is None:
        cfg = ed.Config()
        cfg.settings_file = ""
        state.editor_ctx = ed.create_editor(cfg)


def _draw_add_node_menu(state: VisionState, spawn_pos: tuple[float, float]) -> None:
    cats: dict[str, list[tuple[str, str]]] = {}
    for cat, op, title, _, _, _ in NODE_CATALOG:
        if op in ("smiley_32x32", "symmetry_score"):
            continue
        cats.setdefault(cat, []).append((op, title))
    for cat, items in cats.items():
        if imgui.begin_menu(cat):
            for op, title in items:
                if imgui.menu_item(title, "", False, True)[0]:
                    n = state.graph.add_node(op, spawn_pos)
                    state.selected_node_id = n.id
            imgui.end_menu()


def draw_vision_tab(state: VisionState, dark_theme: bool = False) -> bool:
    """Draw the dockable Vision windows (Vision Cameras + Vision Node Graph).

    Returns True if the user clicked 'Capture Random Victim'.
    """
    capture_victim = False
    src_mode = state.source_mode
    if not imgui.get_io().want_capture_keyboard and imgui.is_key_pressed(imgui.Key.n, False):
        capture_victim = True

    pal = get_palette(dark_theme)
    root_p = Path(__file__).resolve().parents[4]

    # ---- WINDOW 1: Dual Camera Displays + ROI Crops ----
    if imgui.begin("Vision Cameras"):
        # Compact source & mode toolbar
        imgui.align_text_to_frame_padding()
        imgui.text_colored(pal.text_muted, f"{fa6.ICON_FA_CAMERA} Source")
        imgui.same_line(spacing=6.0)
        imgui.push_item_width(215.0)
        ch, new_src = imgui.combo("##vsrc", src_mode, SOURCE_MODES)
        imgui.pop_item_width()
        if ch:
            state.source_mode = new_src
            state.graph.set_source_mode(new_src)

        if state.source_mode == 0:
            imgui.same_line(spacing=8.0)
            if primary_button("Next Victim (N)", fa6.ICON_FA_SHUFFLE, width=0.0, height=26.0, tone="accent"):
                capture_victim = True
        elif state.source_mode == 1:
            imgui.same_line(spacing=8.0)
            if toggle_pill(
                "Show Raw",
                state.dual_show_raw,
                icon=fa6.ICON_FA_EYE,
                tone="teal",
                height=26.0,
                tooltip="Show raw dual camera feed",
            ):
                state.dual_show_raw = not state.dual_show_raw

        imgui.same_line(spacing=8.0)
        if toggle_pill(
            "Inspect Node",
            state.inspect_selected_node,
            icon=fa6.ICON_FA_MAGNIFYING_GLASS,
            tone="info",
            height=26.0,
            tooltip="Preview the selected node's intermediate output",
        ):
            state.inspect_selected_node = not state.inspect_selected_node

        # Semantic status badge strip
        det_lbl = _live_detection_label(state.graph)
        badge(f"{len(state.graph.nodes)} nodes", tone="neutral", icon=fa6.ICON_FA_CIRCLE_NODES)
        if det_lbl:
            imgui.same_line(spacing=6.0)
            badge(det_lbl, tone="ok", icon=fa6.ICON_FA_CROSSHAIRS)
        imgui.same_line(spacing=6.0)
        badge(
            f"ROIs: {state.graph.last_roi_count}",
            tone="teal" if state.graph.last_roi_count > 0 else "neutral",
            icon=fa6.ICON_FA_EXPAND,
        )
        imgui.same_line(spacing=6.0)
        badge(f"{state.graph.last_total_ms:.1f} ms", tone="info", icon=fa6.ICON_FA_CLOCK)
        if state.inspect_selected_node and state.selected_node_id in state.graph.nodes:
            sel_n = state.graph.nodes[state.selected_node_id]
            imgui.same_line(spacing=6.0)
            badge(f"Inspect: {sel_n.title}", tone="accent", icon=fa6.ICON_FA_EYE)

        imgui.separator()

        avail = imgui.get_content_region_avail()
        has_rois = len(state.graph.last_rois) > 0 and len(state.roi_crop_glos) > 0
        roi_strip_h = 112.0 if has_rois else 0.0
        max_h = max(135.0, avail.y - roi_strip_h - 6.0)

        if imgui.begin_table("##VisionCamPair", 2, imgui.TableFlags_.sizing_stretch_same):
            imgui.table_next_row()
            imgui.table_set_column_index(0)
            _draw_fitted_image(
                state.left_tex_glo,
                state.left_label,
                4.0 / 3.0,
                max_h,
                icon=fa6.ICON_FA_CAMERA,
                header_col=pal.info,
                card_id="##VisionCamLeft",
                dark_theme=dark_theme,
            )
            imgui.table_set_column_index(1)
            _draw_fitted_image(
                state.right_tex_glo,
                state.right_label,
                state.right_aspect,
                max_h,
                icon=fa6.ICON_FA_DIAGRAM_PROJECT,
                header_col=pal.teal,
                card_id="##VisionCamRight",
                dark_theme=dark_theme,
            )
            imgui.end_table()

        if has_rois:
            imgui.separator()
            with bold_font():
                imgui.text_colored(pal.text_muted, f"{fa6.ICON_FA_CROSSHAIRS}  Detected ROI Crops")
            n_show = min(len(state.graph.last_rois), len(state.roi_crop_glos), 4)
            if imgui.begin_table("##ROICrops", n_show, imgui.TableFlags_.sizing_stretch_same):
                imgui.table_next_row()
                for idx in range(n_show):
                    imgui.table_set_column_index(idx)
                    r = state.graph.last_rois[idx]
                    imgui.push_style_color(imgui.Col_.child_bg, pal.input_bg)
                    imgui.push_style_color(imgui.Col_.border, pal.border_subtle)
                    imgui.push_style_var(imgui.StyleVar_.window_padding, (6.0, 6.0))
                    imgui.push_style_var(imgui.StyleVar_.child_rounding, 6.0)
                    if imgui.begin_child(f"##roi_card_{idx}", (0.0, 72.0), imgui.ChildFlags_.borders):
                        p0 = imgui.get_cursor_screen_pos()
                        imgui.image(imgui.ImTextureRef(state.roi_crop_glos[idx]), (56.0, 56.0), uv0=(0, 1), uv1=(1, 0))
                        imgui.get_window_draw_list().add_rect(
                            p0,
                            (p0.x + 56.0, p0.y + 56.0),
                            imgui.get_color_u32(pal.border),
                            rounding=2.0,
                            thickness=1.0,
                        )
                        imgui.same_line(spacing=8.0)
                        with mono_font():
                            imgui.text_colored(
                                pal.text_muted,
                                f"#{idx + 1}\nA:{int(r['area'])}\nAsp:{r['aspect']:.2f}\nC:{r['circ']:.2f}",
                            )
                    imgui.end_child()
                    imgui.pop_style_var(2)
                    imgui.pop_style_color(2)
                imgui.end_table()
    imgui.end()

    # ---- WINDOW 2: 2D OpenCV Node Graph ----
    if imgui.begin("Vision Node Graph"):
        # Clean prototype tab bar
        close_idx: int | None = None
        for idx, tab in enumerate(state.tabs):
            if idx > 0:
                imgui.same_line(spacing=5.0)
            is_act = idx == state.active_tab_idx
            if is_act:
                imgui.push_style_color(imgui.Col_.button, pal.accent)
                imgui.push_style_color(imgui.Col_.button_hovered, pal.accent_hover)
                imgui.push_style_color(imgui.Col_.button_active, pal.accent)
                imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
            if imgui.button(f"{fa6.ICON_FA_DIAGRAM_PROJECT}  {tab.name}##vtab{idx}"):
                state.active_tab_idx = idx
            if is_act:
                imgui.pop_style_color(4)
            if len(state.tabs) > 1:
                imgui.same_line(spacing=2.0)
                if imgui.small_button(f"{fa6.ICON_FA_XMARK}##vtabc{idx}"):
                    close_idx = idx
        if close_idx is not None:
            state.close_tab(close_idx)

        imgui.same_line(spacing=8.0)
        if imgui.small_button(f"{fa6.ICON_FA_PLUS} Tab"):
            state.add_tab(clone_current=False)
        if imgui.is_item_hovered():
            imgui.set_tooltip("New prototype graph tab")
        imgui.same_line(spacing=4.0)
        if imgui.small_button(f"{fa6.ICON_FA_CLONE} Clone"):
            state.add_tab(clone_current=True)
        if imgui.is_item_hovered():
            imgui.set_tooltip("Clone active graph into a new tab")

        if state.status_msg:
            imgui.same_line(spacing=10.0)
            st_tone = "err" if "err" in state.status_msg.lower() else "info"
            badge(state.status_msg, tone=st_tone)

        imgui.separator()

        # Streamlined graph & I/O toolbar
        if primary_button("Add Node", fa6.ICON_FA_PLUS, width=0.0, height=26.0, tone="accent"):
            imgui.open_popup("##AddVisionNodePopup")
        if imgui.begin_popup("##AddVisionNodePopup"):
            _draw_add_node_menu(state, (260.0, 160.0))
            imgui.end_popup()

        imgui.same_line(spacing=6.0)
        imgui.push_item_width(178.0)
        p_ch, new_p = imgui.combo("##PresetCombo", state.preset_idx, VISION_PRESETS)
        imgui.pop_item_width()
        if imgui.is_item_hovered():
            imgui.set_tooltip("Load built-in pipeline preset")
        if p_ch:
            state.preset_idx = new_p
            state.graph = build_preset_graph(new_p)
            state.graph.set_source_mode(state.source_mode)
            state.selected_node_id = None
            state.pending_fit = True
            state.status_msg = f"Preset: {VISION_PRESETS[new_p]}"

        imgui.same_line(spacing=6.0)
        if imgui.button(f"{fa6.ICON_FA_EXPAND} Fit##vis_fit", (0.0, 26.0)):
            state.pending_fit = True
        if imgui.is_item_hovered():
            imgui.set_tooltip("Fit node graph to viewport")

        imgui.same_line(spacing=10.0)
        imgui.push_item_width(130.0)
        _, state.preset_name = imgui.input_text("##PresetName", state.preset_name)
        imgui.pop_item_width()

        presets_dir = root_p / "assets" / "vision_pipelines"
        imgui.same_line(spacing=5.0)
        if imgui.button(f"{fa6.ICON_FA_FLOPPY_DISK} Save JSON##vis_save", (0.0, 26.0)):
            try:
                save_vision_graph(state.graph, presets_dir / state.preset_name)
                state.status_msg = f"Saved {state.preset_name}"
            except Exception as exc:
                state.status_msg = f"Save err: {exc}"
        if imgui.is_item_hovered():
            imgui.set_tooltip("Save current graph to JSON")

        imgui.same_line(spacing=5.0)
        if imgui.button(f"{fa6.ICON_FA_FOLDER_OPEN} Load JSON##vis_load", (0.0, 26.0)):
            try:
                state.graph = load_vision_graph(presets_dir / state.preset_name)
                state.source_mode = state.graph.get_source_mode()
                state.pending_fit = True
                state.status_msg = f"Loaded {state.preset_name}"
            except Exception as exc:
                state.status_msg = f"Load err: {exc}"
        if imgui.is_item_hovered():
            imgui.set_tooltip("Load graph from JSON filename")

        imgui.same_line(spacing=4.0)
        if imgui.button(f"{fa6.ICON_FA_SLIDERS}##vis_io", (0.0, 26.0)):
            presets_dir.mkdir(parents=True, exist_ok=True)

            def _on_pick_graph(rel_p: str) -> None:
                p_sel = root_p / rel_p
                state.preset_name = p_sel.name
                try:
                    state.graph = load_vision_graph(p_sel)
                    state.source_mode = state.graph.get_source_mode()
                    state.pending_fit = True
                    state.status_msg = f"Loaded {p_sel.name}"
                except Exception as exc:
                    state.status_msg = f"Load err: {exc}"

            open_file_browser(
                state.file_browser,
                title="Browse Vision Pipelines",
                base_dir=presets_dir,
                root_dir=root_p,
                extensions=(".json",),
                on_select=_on_pick_graph,
            )
        if imgui.is_item_hovered():
            imgui.set_tooltip("Browse saved vision pipeline JSON files")

        imgui.same_line(spacing=8.0)
        if imgui.button(f"{fa6.ICON_FA_FILE_CODE} Export C++", (0.0, 26.0)):
            try:
                cpp_name = Path(state.preset_name).stem + ".cpp"
                export_graph_to_cpp(state.graph, presets_dir / cpp_name)
                state.status_msg = f"Exported {cpp_name}"
            except Exception as exc:
                state.status_msg = f"C++ err: {exc}"
        if imgui.is_item_hovered():
            imgui.set_tooltip("Export graph to standalone OpenCV C++ code")

        imgui.same_line(spacing=6.0)
        if primary_button("Deploy CM5", fa6.ICON_FA_MICROCHIP, width=0.0, height=26.0, tone="teal"):
            state.status_msg = "Deploying C++ to CM5..."
            g_snap = VisionGraph.from_dict(state.graph.to_dict())

            def _bg_deploy(g: VisionGraph = g_snap, rp: Path = root_p) -> None:
                try:
                    state.status_msg = deploy_vision_cpp_to_cm5(g, rp)
                except Exception as exc:
                    state.status_msg = f"CM5 deploy err: {exc}"

            threading.Thread(target=_bg_deploy, daemon=True).start()
        if imgui.is_item_hovered():
            imgui.set_tooltip("Export & deploy C++ pipeline directly to Raspberry Pi CM5")

        _ensure_editor(state)
        ed.set_current_editor(state.editor_ctx)

        if not dark_theme:
            ed.push_style_color(ed.StyleColor.bg, imgui.ImVec4(*pal.canvas_bg))
            ed.push_style_color(ed.StyleColor.grid, imgui.ImVec4(0.84, 0.86, 0.90, 0.85))
            ed.push_style_color(ed.StyleColor.node_bg, imgui.ImVec4(pal.card_bg[0], pal.card_bg[1], pal.card_bg[2], 0.98))
            ed.push_style_color(ed.StyleColor.node_border, imgui.ImVec4(*pal.border))
        else:
            ed.push_style_color(ed.StyleColor.bg, imgui.ImVec4(*pal.canvas_bg))
            ed.push_style_color(ed.StyleColor.grid, imgui.ImVec4(0.15, 0.17, 0.22, 0.85))
            ed.push_style_color(ed.StyleColor.node_bg, imgui.ImVec4(pal.card_bg[0], pal.card_bg[1], pal.card_bg[2], 0.96))
            ed.push_style_color(ed.StyleColor.node_border, imgui.ImVec4(*pal.border))
        ed.push_style_color(ed.StyleColor.hov_node_border, imgui.ImVec4(*pal.info))
        ed.push_style_color(ed.StyleColor.sel_node_border, imgui.ImVec4(*pal.accent))
        ed.push_style_color(ed.StyleColor.hov_link_border, imgui.ImVec4(*pal.info))
        ed.push_style_color(ed.StyleColor.sel_link_border, imgui.ImVec4(*pal.warn))

        ed.push_style_var(ed.StyleVar.node_rounding, 8.0)
        ed.push_style_var(ed.StyleVar.node_border_width, 1.5)
        ed.push_style_var(ed.StyleVar.hovered_node_border_width, 2.5)
        ed.push_style_var(ed.StyleVar.selected_node_border_width, 3.0)
        ed.push_style_var(ed.StyleVar.link_strength, 95.0)
        ed.push_style_var(ed.StyleVar.source_direction, imgui.ImVec2(1.0, 0.0))
        ed.push_style_var(ed.StyleVar.target_direction, imgui.ImVec2(-1.0, 0.0))
        ed.push_style_var(ed.StyleVar.snap_link_to_pin_dir, 1.0)
        ed.push_style_var(ed.StyleVar.pin_arrow_size, 0.0)
        ed.push_style_var(ed.StyleVar.pin_arrow_width, 0.0)
        ed.push_style_var(ed.StyleVar.highlight_connected_links, 1.0)

        ed.begin("##VisionNodeGraph", imgui.ImVec2(0.0, 0.0))

        connected_pins: set[int] = set()
        for lk in state.graph.links.values():
            connected_pins.add(lk.src_pin)
            connected_pins.add(lk.dst_pin)

        for node in state.graph.nodes.values():
            if node.op == "source":
                if int(node.params.get("source_mode", 0)) != state.source_mode:
                    state.source_mode = int(node.params.get("source_mode", 0))

        if state.graph.needs_pos_init:
            for node in state.graph.nodes.values():
                ed.set_node_position(ed.NodeId(node.id), imgui.ImVec2(node.pos[0], node.pos[1]))
            state.graph.needs_pos_init = False

        dl = imgui.get_window_draw_list()
        to_delete: list[int] = []
        for node in list(state.graph.nodes.values()):
            cat = NODE_CATALOG_MAP.get(node.op, ("I/O",))[0]
            hcol = CAT_COLORS.get(cat, (0.3, 0.5, 0.7, 1.0))

            ed.begin_node(ed.NodeId(node.id))
            node_row_start_x = imgui.get_cursor_pos_x()
            node_pin_w = 176.0
            dot_sp = imgui.get_cursor_screen_pos()
            dl.add_circle_filled((dot_sp.x + 5.0, dot_sp.y + 8.0), 4.5, imgui.get_color_u32(hcol))
            imgui.dummy((12.0, 14.0))
            imgui.same_line(spacing=4.0)
            with bold_font():
                imgui.text_colored(hcol, node.title)
            if node.inputs and node.outputs:
                imgui.same_line()
                was_bypass = node.bypass
                if was_bypass:
                    imgui.push_style_color(imgui.Col_.button, pal.warn)
                    imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
                if imgui.small_button(f"B##b{node.id}"):
                    node.bypass = not node.bypass
                    state.graph.mark_dirty()
                if was_bypass:
                    imgui.pop_style_color(2)
            if node.op not in ("source", "output"):
                imgui.same_line()
                if imgui.small_button(f"{fa6.ICON_FA_XMARK}##d{node.id}"):
                    to_delete.append(node.id)
            if node.last_info:
                with mono_font():
                    imgui.text_colored(pal.ok, node.last_info)

            max_pins = max(len(node.inputs), len(node.outputs))
            for idx in range(max_pins):
                if idx < len(node.inputs):
                    pin = node.inputs[idx]
                    pcol = _pin_color(pin.pin_type)
                    col_u32 = imgui.get_color_u32(pcol)
                    ed.begin_pin(ed.PinId(pin.id), ed.PinKind.input)
                    sp = imgui.get_cursor_screen_pos()
                    cx, cy = sp.x + 5.0, sp.y + 8.0
                    imgui.dummy((14.0, 16.0))
                    if pin.id in connected_pins:
                        dl.add_circle_filled((cx, cy), 5.0, col_u32)
                    else:
                        dl.add_circle((cx, cy), 5.0, col_u32, 12, 1.8)
                    imgui.same_line(spacing=2.0)
                    imgui.text(pin.name)
                    ed.pin_rect(imgui.ImVec2(cx - 8.0, cy - 8.0), imgui.ImVec2(cx + 8.0, cy + 8.0))
                    ed.pin_pivot_rect(imgui.ImVec2(cx - 4.0, cy - 4.0), imgui.ImVec2(cx + 4.0, cy + 4.0))
                    ed.end_pin()

                if idx < len(node.outputs):
                    pin = node.outputs[idx]
                    pcol = _pin_color(pin.pin_type)
                    col_u32 = imgui.get_color_u32(pcol)
                    if idx < len(node.inputs):
                        imgui.same_line()
                    lbl_w = imgui.calc_text_size(pin.name).x
                    imgui.set_cursor_pos_x(max(imgui.get_cursor_pos_x() + 12.0, node_row_start_x + node_pin_w - lbl_w - 18.0))
                    ed.begin_pin(ed.PinId(pin.id), ed.PinKind.output)
                    imgui.text(pin.name)
                    imgui.same_line(spacing=4.0)
                    sp = imgui.get_cursor_screen_pos()
                    cx, cy = sp.x + 5.0, sp.y + 8.0
                    imgui.dummy((14.0, 16.0))
                    if pin.id in connected_pins:
                        dl.add_circle_filled((cx, cy), 5.0, col_u32)
                    else:
                        dl.add_circle((cx, cy), 5.0, col_u32, 12, 1.8)
                    ed.pin_rect(imgui.ImVec2(cx - 8.0, cy - 8.0), imgui.ImVec2(cx + 8.0, cy + 8.0))
                    ed.pin_pivot_rect(imgui.ImVec2(cx - 4.0, cy - 4.0), imgui.ImVec2(cx + 4.0, cy + 4.0))
                    ed.end_pin()

            params_before = dict(node.params)
            imgui.push_id(node.id)
            _draw_node_params(node)
            imgui.pop_id()
            if node.params != params_before:
                state.graph.mark_dirty()
            ed.end_node()
            pos = ed.get_node_position(ed.NodeId(node.id))
            node.pos = [float(pos.x), float(pos.y)]

        for nid in to_delete:
            state.graph.remove_node(nid)
            if state.selected_node_id == nid:
                state.selected_node_id = None

        for lk in list(state.graph.links.values()):
            found_src = state.graph.find_pin(lk.src_pin)
            lcol = _pin_color(found_src[1].pin_type) if found_src else (0.14, 0.62, 0.92, 1.0)
            ed.link(
                ed.LinkId(lk.id),
                ed.PinId(lk.src_pin),
                ed.PinId(lk.dst_pin),
                imgui.ImVec4(*lcol),
                2.6,
            )

        if ed.begin_create(imgui.ImVec4(0.14, 0.62, 0.92, 0.95), 2.6):
            p_start = ed.PinId()
            p_end = ed.PinId()
            if ed.query_new_link(p_start, p_end):
                sid, eid = p_start.id(), p_end.id()
                if sid != 0 and eid != 0:
                    fa = state.graph.find_pin(sid)
                    fb = state.graph.find_pin(eid)
                    valid = False
                    if fa and fb and fa[1].kind != fb[1].kind and fa[0].id != fb[0].id:
                        src_n = fa[0] if fa[1].kind == "out" else fb[0]
                        dst_n = fb[0] if fa[1].kind == "out" else fa[0]
                        src_p = fa[1] if fa[1].kind == "out" else fb[1]
                        dst_p = fb[1] if fa[1].kind == "out" else fa[1]
                        type_ok = src_p.pin_type == dst_p.pin_type or {src_p.pin_type, dst_p.pin_type} <= {"image", "mask"}
                        valid = type_ok and not state.graph.would_create_cycle(src_n.id, dst_n.id)
                    if not valid:
                        ed.reject_new_item(imgui.ImVec4(0.95, 0.25, 0.25, 1.0), 2.5)
                    elif ed.accept_new_item(imgui.ImVec4(0.18, 0.85, 0.48, 1.0), 3.0):
                        state.graph.add_link(sid, eid)
        ed.end_create()

        if ed.begin_delete():
            l_id = ed.LinkId()
            while ed.query_deleted_link(l_id):
                if ed.accept_deleted_item():
                    state.graph.remove_link(l_id.id())
            n_id = ed.NodeId()
            while ed.query_deleted_node(n_id):
                nd_del = state.graph.nodes.get(n_id.id())
                if nd_del is not None and nd_del.op in ("source", "output"):
                    ed.reject_deleted_item()
                elif ed.accept_deleted_item():
                    state.graph.remove_node(n_id.id())
                    if state.selected_node_id == n_id.id():
                        state.selected_node_id = None
        ed.end_delete()

        ed.suspend()
        if ed.show_background_context_menu():
            mpos = imgui.get_mouse_pos()
            cpos = ed.screen_to_canvas(mpos)
            state.context_spawn_pos = (float(cpos.x), float(cpos.y))
            imgui.open_popup("##CanvasAddNode")
        ctx_link = ed.LinkId()
        if ed.show_link_context_menu(ctx_link):
            state.context_link_id = ctx_link.id()
            imgui.open_popup("##LinkCtxPopup")
        if imgui.begin_popup("##CanvasAddNode"):
            _draw_add_node_menu(state, state.context_spawn_pos)
            imgui.end_popup()
        if imgui.begin_popup("##LinkCtxPopup"):
            if imgui.menu_item("Disconnect Link", "", False, True)[0]:
                state.graph.remove_link(state.context_link_id)
            imgui.end_popup()
        ed.resume()

        sel = ed.get_selected_nodes()
        if sel:
            state.selected_node_id = sel[0].id()

        if state.pending_fit:
            ed.navigate_to_content(0.15)
            state.pending_fit = False

        ed.end()
        ed.pop_style_var(11)
        ed.pop_style_color(8)
    imgui.end()

    draw_file_browser_modal(state.file_browser)
    return capture_victim
