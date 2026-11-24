"""Built-in VisionGraph preset builders for RCJ Rescue Maze 2027."""

from __future__ import annotations

from .graph import VisionGraph
from .registry import VisionNode

VISION_PRESETS = [
    "Smiley Adaptive + Ellipse",
    "Smiley Otsu + Fill Holes",
    "Color-Invariant Contrast (LAB)",
    "Hough Circle Detector",
    "Canny Edge + Convex Hull",
    "Smiley CNN Ready (32x32 Gray)",
    "Modular ROI 64x64 (Separate Nodes)",
    "Cognitive 5-Ring Ray-Sampler",
    "Gray+HSV-Sat ROI -> CNN -> Cognitive",
]


def _wire_modular_ellipse_roi(
    g: VisionGraph,
    ell: VisionNode,
    img_node: VisionNode,
    size_preset: int,
    x0: float,
    y0: float,
    binarize: bool = True,
) -> None:
    """Wire modular ellipse-mask (white outside) -> tight crop -> pad square -> resize -> CLAHE/thresh -> output."""
    step = 220
    mask_w = g.add_node("bitwise", (x0, y0))
    mask_w.params["op"] = 5  # Mask (White BG)
    crop = g.add_node("roi_crop", (x0 + step, y0))
    crop.params.update({"index": 0, "pad": 0, "square_pad": False, "fit_view": False})
    pad_sq = g.add_node("pad_square", (x0 + step * 2, y0))
    pad_sq.params["color"] = 0  # White (255)
    scale = g.add_node("resize", (x0 + step * 3, y0))
    scale.params.update({"preset": size_preset, "interp": 0})
    clahe_roi = g.add_node("clahe", (x0 + step * 4, y0))
    clahe_roi.params.update({"clip_limit": 2.2, "tile_grid": 4})

    g.add_link(img_node.outputs[0].id, mask_w.inputs[0].id)
    g.add_link(ell.outputs[2].id, mask_w.inputs[1].id)
    g.add_link(ell.outputs[1].id, crop.inputs[0].id)
    g.add_link(mask_w.outputs[0].id, crop.inputs[1].id)
    g.add_link(crop.outputs[0].id, pad_sq.inputs[0].id)
    g.add_link(pad_sq.outputs[0].id, scale.inputs[0].id)
    g.add_link(scale.outputs[0].id, clahe_roi.inputs[0].id)

    if binarize:
        ath_roi = g.add_node("adaptive_thresh", (x0 + step * 5, y0))
        ath_roi.params.update({"method": 1, "block_size": 9, "c_val": 2, "invert": False})
        out = g.add_node("output", (x0 + step * 6, y0))
        g.add_link(clahe_roi.outputs[0].id, ath_roi.inputs[0].id)
        g.add_link(ath_roi.outputs[0].id, out.inputs[0].id)
    else:
        out = g.add_node("output", (x0 + step * 5, y0))
        g.add_link(clahe_roi.outputs[0].id, out.inputs[0].id)


def build_default_smiley_graph() -> VisionGraph:
    """Create a ready-to-run modular smiley ROI detection pipeline ending in a 32x32 output."""
    g = VisionGraph()
    src = g.add_node("source", (20, 60))
    clahe = g.add_node("clahe", (230, 60))
    blur = g.add_node("blur", (440, 60))
    ath = g.add_node("adaptive_thresh", (650, 60))
    morph = g.add_node("morphology", (230, 290))
    cnts = g.add_node("find_contours", (440, 290))
    ell = g.add_node("ellipse_filter", (650, 290))

    g.add_link(src.outputs[0].id, clahe.inputs[0].id)
    g.add_link(clahe.outputs[0].id, blur.inputs[0].id)
    g.add_link(blur.outputs[0].id, ath.inputs[0].id)
    g.add_link(ath.outputs[0].id, morph.inputs[0].id)
    g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
    g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
    g.add_link(src.outputs[0].id, ell.inputs[1].id)
    _wire_modular_ellipse_roi(g, ell, clahe, size_preset=0, x0=880, y0=290, binarize=True)
    return g


def build_preset_graph(preset_idx: int) -> VisionGraph:
    """Build one of the built-in victim/smiley ROI detection presets."""
    if preset_idx == 1:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        gray = g.add_node("grayscale", (230, 60))
        gray.params["mode"] = 1
        gam = g.add_node("gamma", (440, 60))
        clahe = g.add_node("clahe", (650, 60))
        th = g.add_node("threshold", (230, 290))
        fill = g.add_node("fill_holes", (440, 290))
        blob = g.add_node("blob_filter", (650, 290))
        cnts = g.add_node("find_contours", (860, 290))
        ell = g.add_node("ellipse_filter", (860, 60))
        out = g.add_node("output", (1090, 60))
        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, gam.inputs[0].id)
        g.add_link(gam.outputs[0].id, clahe.inputs[0].id)
        g.add_link(clahe.outputs[0].id, th.inputs[0].id)
        g.add_link(th.outputs[0].id, fill.inputs[0].id)
        g.add_link(fill.outputs[0].id, blob.inputs[0].id)
        g.add_link(blob.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        g.add_link(ell.outputs[0].id, out.inputs[0].id)
        return g

    if preset_idx == 2:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        gray = g.add_node("grayscale", (230, 60))
        gray.params["mode"] = 4
        norm = g.add_node("normalize", (440, 60))
        blur = g.add_node("blur", (650, 60))
        ath = g.add_node("adaptive_thresh", (230, 290))
        morph = g.add_node("morphology", (440, 290))
        cnts = g.add_node("find_contours", (650, 290))
        sym = g.add_node("symmetry_score", (870, 290))
        out = g.add_node("output", (1100, 290))
        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, norm.inputs[0].id)
        g.add_link(norm.outputs[0].id, blur.inputs[0].id)
        g.add_link(blur.outputs[0].id, ath.inputs[0].id)
        g.add_link(ath.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, sym.inputs[0].id)
        g.add_link(src.outputs[0].id, sym.inputs[1].id)
        g.add_link(sym.outputs[0].id, out.inputs[0].id)
        return g

    if preset_idx == 3:
        g = VisionGraph()
        src = g.add_node("source", (30, 140))
        clahe = g.add_node("clahe", (250, 140))
        blur = g.add_node("blur", (470, 140))
        blur.params["method"] = 1
        hc = g.add_node("hough_circles", (690, 140))
        out = g.add_node("output", (920, 140))
        g.add_link(src.outputs[0].id, clahe.inputs[0].id)
        g.add_link(clahe.outputs[0].id, blur.inputs[0].id)
        g.add_link(blur.outputs[0].id, hc.inputs[0].id)
        g.add_link(hc.outputs[0].id, out.inputs[0].id)
        return g

    if preset_idx == 4:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        clahe = g.add_node("clahe", (230, 60))
        blur = g.add_node("blur", (440, 60))
        canny = g.add_node("canny", (650, 60))
        morph = g.add_node("morphology", (230, 290))
        cnts = g.add_node("find_contours", (440, 290))
        hull = g.add_node("convex_hull", (650, 290))
        ell = g.add_node("ellipse_filter", (870, 290))
        out = g.add_node("output", (1090, 290))
        g.add_link(src.outputs[0].id, clahe.inputs[0].id)
        g.add_link(clahe.outputs[0].id, blur.inputs[0].id)
        g.add_link(blur.outputs[0].id, canny.inputs[0].id)
        g.add_link(canny.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, hull.inputs[0].id)
        g.add_link(hull.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        g.add_link(ell.outputs[0].id, out.inputs[0].id)
        return g

    if preset_idx == 5:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        gray = g.add_node("grayscale", (220, 60))
        gray.params["mode"] = 1
        clahe = g.add_node("clahe", (420, 60))
        clahe.params.update({"clip_limit": 2.8, "tile_grid": 8})
        blur = g.add_node("blur", (620, 60))
        blur.params.update({"method": 0, "ksize": 3, "sigma": 0.9})
        ath = g.add_node("adaptive_thresh", (830, 60))
        ath.params.update({"method": 1, "block_size": 23, "c_val": 5, "invert": True})
        morph = g.add_node("morphology", (220, 300))
        morph.params.update({"op": 1, "shape": 1, "ksize": 3, "iterations": 1})
        cnts = g.add_node("find_contours", (420, 300))
        cnts.params.update({"mode": 1, "min_area": 120, "max_area": 65000})
        ell = g.add_node("ellipse_filter", (630, 300))
        ell.params.update({
            "min_area": 150,
            "max_area": 55000,
            "min_aspect": 0.45,
            "max_aspect": 2.10,
            "min_circularity": 0.35,
            "min_solidity": 0.55,
        })
        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, clahe.inputs[0].id)
        g.add_link(clahe.outputs[0].id, blur.inputs[0].id)
        g.add_link(blur.outputs[0].id, ath.inputs[0].id)
        g.add_link(ath.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        _wire_modular_ellipse_roi(g, ell, clahe, size_preset=0, x0=860, y0=300, binarize=False)
        return g

    if preset_idx == 6:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        gray = g.add_node("grayscale", (210, 60))
        gray.params["mode"] = 1
        clahe1 = g.add_node("clahe", (400, 60))
        clahe1.params.update({"clip_limit": 2.4, "tile_grid": 8})
        blur = g.add_node("blur", (590, 60))
        blur.params.update({"method": 0, "ksize": 3, "sigma": 0.9})
        ath1 = g.add_node("adaptive_thresh", (780, 60))
        ath1.params.update({"method": 1, "block_size": 23, "c_val": 5, "invert": True})
        morph = g.add_node("morphology", (210, 300))
        morph.params.update({"op": 1, "shape": 1, "ksize": 3, "iterations": 1})
        cnts = g.add_node("find_contours", (400, 300))
        cnts.params.update({"mode": 1, "min_area": 120, "max_area": 65000})
        ell = g.add_node("ellipse_filter", (590, 300))
        ell.params.update({
            "min_area": 150,
            "max_area": 55000,
            "min_aspect": 0.45,
            "max_aspect": 2.10,
            "min_circularity": 0.35,
            "min_solidity": 0.55,
        })
        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, clahe1.inputs[0].id)
        g.add_link(clahe1.outputs[0].id, blur.inputs[0].id)
        g.add_link(blur.outputs[0].id, ath1.inputs[0].id)
        g.add_link(ath1.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        _wire_modular_ellipse_roi(g, ell, gray, size_preset=1, x0=780, y0=300, binarize=True)
        return g

    if preset_idx == 7:
        g = VisionGraph()
        src = g.add_node("source", (20, 60))
        gray = g.add_node("grayscale", (220, 60))
        gray.params["mode"] = 1
        clahe = g.add_node("clahe", (420, 60))
        clahe.params.update({"clip_limit": 2.4, "tile_grid": 8})
        ath = g.add_node("adaptive_thresh", (620, 60))
        ath.params.update({"method": 1, "block_size": 25, "c_val": 5, "invert": True})
        morph = g.add_node("morphology", (220, 300))
        morph.params.update({"op": 1, "shape": 1, "ksize": 3, "iterations": 1})
        cnts = g.add_node("find_contours", (420, 300))
        cnts.params.update({"mode": 0, "min_area": 180, "max_area": 70000})
        ell = g.add_node("ellipse_filter", (620, 300))
        ell.params.update({
            "min_area": 200,
            "max_area": 65000,
            "min_aspect": 0.45,
            "max_aspect": 2.10,
            "min_circularity": 0.40,
            "min_solidity": 0.60,
        })
        cog = g.add_node("cognitive_rings", (860, 300))
        cog.params.update({"num_rays": 16, "sat_thresh": 55, "val_black": 65, "index": 0})
        out = g.add_node("output", (1090, 300))

        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, clahe.inputs[0].id)
        g.add_link(clahe.outputs[0].id, ath.inputs[0].id)
        g.add_link(ath.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        g.add_link(src.outputs[0].id, cog.inputs[0].id)
        g.add_link(ell.outputs[1].id, cog.inputs[1].id)
        g.add_link(cog.outputs[0].id, out.inputs[0].id)
        return g

    if preset_idx == 8:
        g = VisionGraph()
        src = g.add_node("source", (20, 180))

        gray = g.add_node("grayscale", (220, 40))
        gray.params["mode"] = 1
        th_l = g.add_node("threshold", (420, 40))
        th_l.params.update({"mode": 1, "thresh": 185})

        to_hsv = g.add_node("color_convert", (220, 240))
        to_hsv.params["space"] = 0
        hsv_s = g.add_node("channel_split", (420, 240))
        hsv_s.params["channel"] = 1
        th_s = g.add_node("threshold", (620, 240))
        th_s.params.update({"mode": 0, "thresh": 42})

        lor = g.add_node("bitwise", (840, 130))
        lor.params["op"] = 2
        fill = g.add_node("fill_holes", (1020, 130))
        morph = g.add_node("morphology", (1200, 130))
        morph.params.update({"op": 1, "shape": 1, "ksize": 3, "iterations": 1})
        cnts = g.add_node("find_contours", (1380, 130))
        cnts.params.update({"mode": 0, "min_area": 140, "max_area": 70000})
        ell = g.add_node("ellipse_filter", (1580, 130))
        ell.params.update({
            "min_area": 160,
            "max_area": 65000,
            "min_aspect": 0.45,
            "min_circularity": 0.42,
            "min_inner_contrast": 0.0,
        })

        roi = g.add_node("roi_crop", (1380, 340))
        roi.params.update({"size": 32, "pad": 4, "index": 0})
        clf = g.add_node("onnx_classifier", (1580, 340))
        clf.params.update({"onnx_path": "models/smiley_32x32.onnx", "conf_thresh": 0.55})

        cog = g.add_node("cognitive_rings", (1800, 260))
        cog.params.update({"num_rays": 16, "sat_thresh": 45, "val_black": 65, "index": 0, "only_when_cognitive": True})
        ovl = g.add_node("victim_overlay", (2040, 160))
        out = g.add_node("output", (2260, 160))

        g.add_link(src.outputs[0].id, gray.inputs[0].id)
        g.add_link(gray.outputs[0].id, th_l.inputs[0].id)
        g.add_link(src.outputs[0].id, to_hsv.inputs[0].id)
        g.add_link(to_hsv.outputs[0].id, hsv_s.inputs[0].id)
        g.add_link(hsv_s.outputs[0].id, th_s.inputs[0].id)
        g.add_link(th_l.outputs[0].id, lor.inputs[0].id)
        g.add_link(th_s.outputs[0].id, lor.inputs[1].id)
        g.add_link(lor.outputs[0].id, morph.inputs[0].id)
        g.add_link(morph.outputs[0].id, fill.inputs[0].id)
        g.add_link(fill.outputs[0].id, cnts.inputs[0].id)
        g.add_link(cnts.outputs[0].id, ell.inputs[0].id)
        g.add_link(src.outputs[0].id, ell.inputs[1].id)
        g.add_link(ell.outputs[1].id, roi.inputs[0].id)
        g.add_link(src.outputs[0].id, roi.inputs[1].id)
        g.add_link(roi.outputs[0].id, clf.inputs[0].id)
        g.add_link(ell.outputs[1].id, clf.inputs[1].id)
        g.add_link(src.outputs[0].id, cog.inputs[0].id)
        g.add_link(ell.outputs[1].id, cog.inputs[1].id)
        g.add_link(clf.outputs[1].id, cog.inputs[2].id)
        g.add_link(src.outputs[0].id, ovl.inputs[0].id)
        g.add_link(ell.outputs[1].id, ovl.inputs[1].id)
        g.add_link(clf.outputs[1].id, ovl.inputs[2].id)
        g.add_link(cog.outputs[1].id, ovl.inputs[3].id)
        g.add_link(ovl.outputs[0].id, out.inputs[0].id)
        return g

    return build_default_smiley_graph()
