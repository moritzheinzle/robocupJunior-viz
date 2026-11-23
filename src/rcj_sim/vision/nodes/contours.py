"""Contour, ellipse, circle, convex hull, and symmetry-ring ROI nodes."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from ..registry import bool_param, enum_param, float_param, int_param, str_param
from ..registry import CppEmitContext, EvalContext, VisionNode, ensure_bgr, ensure_gray, register_node


def _cpp_find_contours(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    p = node.params
    rmode = ("cv::RETR_EXTERNAL", "cv::RETR_TREE", "cv::RETR_LIST")[int(p.get("mode", 0)) % 3]
    min_a, max_a = float(p.get("min_area", 120)), float(p.get("max_area", 80000))
    ctx.lines.append(f"    std::vector<std::vector<cv::Point>> raw_c_{nid}, {outs[0]};")
    ctx.lines.append(f"    cv::findContours(ensure_gray({iv}), raw_c_{nid}, {rmode}, cv::CHAIN_APPROX_SIMPLE);")
    ctx.lines.append(
        f"    for (const auto& c : raw_c_{nid}) {{ double a = cv::contourArea(c); "
        f"if (a >= {min_a:.1f} && a <= {max_a:.1f}) {outs[0]}.push_back(c); }}"
    )


@register_node(
    op="find_contours",
    category="ROI / Smiley",
    label="Find Contours",
    inputs=[("Mask", "mask")],
    outputs=[("Contours", "contours")],
    default_params={"mode": 0, "min_area": 120, "max_area": 80000},
    params_spec={
        "mode": enum_param(['External', 'Tree', 'List']),
        "min_area": int_param(10, 5000, 1),
        "max_area": int_param(500, 200000, 1),
    },
    cpp_emit_fn=_cpp_find_contours,
)
def eval_find_contours(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    mask = ctx.get_in(node, 0)
    if mask is None:
        return None
    p = node.params
    m = ensure_gray(mask)
    rmode = (cv2.RETR_EXTERNAL, cv2.RETR_TREE, cv2.RETR_LIST)[int(p.get("mode", 0)) % 3]
    contours, _ = cv2.findContours(m, rmode, cv2.CHAIN_APPROX_SIMPLE)
    min_a = float(p.get("min_area", 120))
    max_a = float(p.get("max_area", 80000))
    kept = [c for c in contours if min_a <= cv2.contourArea(c) <= max_a]
    node.last_info = f"C={len(kept)}"
    ctx.set_out(node, 0, kept)
    vis = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(vis, kept, -1, (0, 220, 255), 2)
    return vis


def ellipse_gate_reason(c: np.ndarray, p: dict[str, Any]) -> str | None:
    """Why ``ellipse_filter`` with params ``p`` rejects contour ``c`` (None when it keeps it).

    Mirrors the checks of :func:`eval_ellipse_filter` in the same order (debug view; ``test_eval_debug`` pins both)."""
    if len(c) < 5:
        return "fewer than 5 points"
    area = cv2.contourArea(c)
    min_a, max_a = float(p.get("min_area", 180)), float(p.get("max_area", 45000))
    if not (min_a <= area <= max_a):
        return f"area {area:.0f} outside {min_a:.0f}..{max_a:.0f}"
    perim = cv2.arcLength(c, True)
    if perim <= 1e-3:
        return "zero perimeter"
    circ = 4.0 * math.pi * area / (perim * perim)
    min_circ = float(p.get("min_circ", p.get("min_circularity", 0.45)))
    if circ < min_circ:
        return f"circularity {circ:.2f} < {min_circ:.2f}"
    hull_area = cv2.contourArea(cv2.convexHull(c))
    solidity = area / hull_area if hull_area > 1e-3 else 0.0
    min_sol = float(p.get("min_solidity", 0.65))
    if solidity < min_sol:
        return f"solidity {solidity:.2f} < {min_sol:.2f}"
    (_cx, _cy), (w, h), _ang = cv2.fitEllipse(c)
    if w <= 1.0 or h <= 1.0:
        return "degenerate ellipse"
    asp = min(w, h) / max(w, h)
    min_asp, max_asp = float(p.get("min_aspect", 0.55)), float(p.get("max_aspect", 1.80))
    if not (min_asp <= asp <= max_asp):
        return f"aspect {asp:.2f} outside {min_asp:.2f}..{max_asp:.2f}"
    ell_area = math.pi * (w * 0.5) * (h * 0.5)
    ell_fill = area / ell_area if ell_area > 1e-3 else 0.0
    min_ef, max_ef = float(p.get("min_ell_fill", 0.70)), float(p.get("max_ell_fill", 1.30))
    if not (min_ef <= ell_fill <= max_ef):
        return f"ellipse fill {ell_fill:.2f} outside {min_ef:.2f}..{max_ef:.2f}"
    return None


def _cpp_ellipse_filter(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    cv_in = ctx.in_var(node, 0, "std::vector<std::vector<cv::Point>>{}")
    bv = ctx.in_var(node, 1)
    outs = ctx.out_vars(node)
    p = node.params
    min_a, max_a = float(p.get("min_area", 180)), float(p.get("max_area", 45000))
    min_asp, max_asp = float(p.get("min_aspect", 0.55)), float(p.get("max_aspect", 1.80))
    min_circ = float(p.get("min_circ", p.get("min_circularity", 0.45)))
    min_sol = float(p.get("min_solidity", 0.65))
    min_ef = float(p.get("min_ell_fill", 0.70))
    max_ef = float(p.get("max_ell_fill", 1.30))
    min_c = float(p.get("min_inner_contrast", 0.0))
    ctx.lines.extend([
        f"    cv::Mat {outs[0]} = ensure_bgr({bv}).clone();",
        f"    cv::Mat gsrc_{nid} = ensure_gray(src_bgr);",
        f"    std::vector<std::vector<cv::Point>> {outs[1]};",
        f"    cv::Mat {outs[2]} = cv::Mat::zeros({outs[0]}.size(), CV_8UC1);",
        f"    for (const auto& c : {cv_in}) {{",
        f"        if (c.size() < 5) continue;",
        f"        double area = cv::contourArea(c); if (area < {min_a:.1f} || area > {max_a:.1f}) continue;",
        f"        double perim = cv::arcLength(c, true); if (perim <= 1e-3) continue;",
        f"        double circ = 4.0 * M_PI * area / (perim * perim); if (circ < {min_circ:.3f}) continue;",
        f"        std::vector<cv::Point> hull_{nid}; cv::convexHull(c, hull_{nid}); double ha_{nid} = cv::contourArea(hull_{nid});",
        f"        if (ha_{nid} <= 1e-3 || (area / ha_{nid}) < {min_sol:.3f}) continue;",
        f"        cv::RotatedRect el = cv::fitEllipse(c); float mn = std::min(el.size.width, el.size.height), mx = std::max(el.size.width, el.size.height);",
        f"        if (mx <= 1.0f || (mn / mx) < {min_asp:.3f} || (mn / mx) > {max_asp:.3f}) continue;",
        f"        double ell_a = M_PI * (el.size.width * 0.5) * (el.size.height * 0.5);",
        f"        double ell_f = ell_a > 1e-3 ? (area / ell_a) : 0.0; if (ell_f < {min_ef:.3f} || ell_f > {max_ef:.3f}) continue;",
    ])
    if min_c > 0.0:
        ctx.lines.extend([
            f"        cv::Rect br = cv::boundingRect(c) & cv::Rect(0, 0, gsrc_{nid}.cols, gsrc_{nid}.rows);",
            f"        cv::Scalar mean_s, std_s; cv::meanStdDev(gsrc_{nid}(br), mean_s, std_s);",
            f"        if (std_s[0] < {min_c:.2f}) continue;",
        ])
    ctx.lines.extend([
        f"        {outs[1]}.push_back(c); cv::ellipse({outs[2]}, el, cv::Scalar(255), -1); cv::ellipse({outs[0]}, el, cv::Scalar(60, 255, 110), 2);",
        "    }",
        f"    std::sort({outs[1]}.begin(), {outs[1]}.end(), [](const auto& a, const auto& b){{ return cv::contourArea(a) > cv::contourArea(b); }});",
    ])


@register_node(
    op="ellipse_filter",
    category="ROI / Smiley",
    label="Ellipse Filter",
    inputs=[("Contours", "contours"), ("Base", "image")],
    outputs=[("Overlay", "image"), ("Contours", "contours"), ("Mask", "mask")],
    default_params={
        "min_area": 180,
        "max_area": 45000,
        "min_aspect": 0.55,
        "max_aspect": 1.80,
        "min_circularity": 0.45,
        "min_solidity": 0.65,
        "draw_ellipse": True,
        "draw_bbox": True,
        "draw_center": True,
    },
    params_spec={
        "min_area": int_param(20, 8000, 1),
        "max_area": int_param(500, 150000, 1),
        "min_aspect": float_param(0.1, 1.0, 0.01),
        "max_aspect": float_param(1.0, 3.0, 0.01),
        "min_circularity": float_param(0.05, 1.0, 0.01),
        "min_solidity": float_param(0.1, 1.0, 0.01),
        "draw_ellipse": bool_param(),
        "draw_bbox": bool_param(),
        "draw_center": bool_param(),
    },
    cpp_emit_fn=_cpp_ellipse_filter,
)
def eval_ellipse_filter(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    p = node.params
    src_bgr = ctx.src_bgr
    contours = ctx.get_in(node, 0)
    base = ctx.get_in(node, 1)
    vis = ensure_bgr(base).copy() if base is not None else src_bgr.copy()
    mask_out = np.zeros(vis.shape[:2], dtype=np.uint8)
    if contours is None:
        contours = []
    min_a = float(p.get("min_area", 180))
    max_a = float(p.get("max_area", 45000))
    min_asp = float(p.get("min_aspect", 0.55))
    max_asp = float(p.get("max_aspect", 1.80))
    min_circ = float(p.get("min_circ", p.get("min_circularity", 0.45)))
    min_sol = float(p.get("min_solidity", 0.65))
    min_ef = float(p.get("min_ell_fill", 0.70))
    max_ef = float(p.get("max_ell_fill", 1.30))
    draw_ell = bool(p.get("draw_ellipse", True))
    draw_box = bool(p.get("draw_bbox", True))
    draw_ctr = bool(p.get("draw_center", True))

    kept: list[np.ndarray] = []
    for c in contours:
        if len(c) < 5:
            continue
        area = cv2.contourArea(c)
        if not (min_a <= area <= max_a):
            continue
        perim = cv2.arcLength(c, True)
        if perim <= 1e-3:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < min_circ:
            continue
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 1e-3 else 0.0
        if solidity < min_sol:
            continue
        ellipse = cv2.fitEllipse(c)
        (cx, cy), (w, h), _angle = ellipse
        if w <= 1.0 or h <= 1.0:
            continue
        asp = min(w, h) / max(w, h)
        if not (min_asp <= asp <= max_asp):
            continue
        ell_area = math.pi * (w * 0.5) * (h * 0.5)
        ell_fill = area / ell_area if ell_area > 1e-3 else 0.0
        if not (min_ef <= ell_fill <= max_ef):
            continue
        kept.append(c)
        cv2.ellipse(mask_out, ellipse, 255, -1)
        x, y, bw, bh = cv2.boundingRect(c)
        if ctx.collect_roi_crops:
            crop_src = vis if base is not None else src_bgr
            pad = 6
            y0, y1 = max(0, y - pad), min(crop_src.shape[0], y + bh + pad)
            x0, x1 = max(0, x - pad), min(crop_src.shape[1], x + bw + pad)
            ctx.graph.last_rois.append({
                "cx": float(cx), "cy": float(cy), "area": float(area),
                "aspect": float(asp), "circ": float(circ), "sol": float(solidity),
                "bbox": (int(x), int(y), int(x + bw), int(y + bh)),
                "crop": crop_src[y0:y1, x0:x1].copy(),
            })
        if draw_ell:
            cv2.ellipse(vis, ellipse, (60, 255, 110), 2)
        if draw_box:
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 200, 40), 1)
        if draw_ctr:
            cv2.circle(vis, (int(cx), int(cy)), 3, (40, 80, 255), -1)

    kept.sort(key=cv2.contourArea, reverse=True)
    if ctx.collect_roi_crops:
        ctx.graph.last_rois.sort(key=lambda r: r["area"], reverse=True)
        ctx.graph.last_rois = ctx.graph.last_rois[:6]
    ctx.graph.last_roi_count = len(kept)
    node.last_info = f"ROI={len(kept)}"
    ctx.set_out(node, 0, vis)
    ctx.set_out(node, 1, kept)
    ctx.set_out(node, 2, mask_out)
    return vis


def _cpp_hough_circles(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    p = node.params
    dp = max(1.0, float(p.get("dp", 1.2)))
    min_dist = max(4, int(p.get("min_dist", 28)))
    p1 = max(10.0, float(p.get("param1", 100)))
    p2 = max(5.0, float(p.get("param2", 32)))
    min_r = max(2, int(p.get("min_radius", 8)))
    max_r = max(4, int(p.get("max_radius", 110)))
    ctx.lines.extend([
        f"    cv::Mat {outs[0]} = ensure_bgr({iv}).clone();",
        f"    std::vector<cv::Vec3f> circs_{nid};",
        f"    cv::HoughCircles(ensure_gray({iv}), circs_{nid}, cv::HOUGH_GRADIENT, {dp:.2f}, {min_dist}, {p1:.1f}, {p2:.1f}, {min_r}, {max_r});",
        f"    for (const auto& cf : circs_{nid}) {{",
        f"        cv::Point ctr(std::lround(cf[0]), std::lround(cf[1])); int rad = std::lround(cf[2]);",
        f"        cv::circle({outs[0]}, ctr, rad, cv::Scalar(60, 255, 110), 2);",
        f"        cv::circle({outs[0]}, ctr, 2, cv::Scalar(40, 80, 255), -1);",
        f"    }}",
    ])


@register_node(
    op="hough_circles",
    category="ROI / Smiley",
    label="Hough Circles",
    inputs=[("In", "image")],
    outputs=[("Overlay", "image")],
    default_params={"dp": 1.2, "min_dist": 28, "param1": 100, "param2": 32, "min_radius": 8, "max_radius": 110},
    params_spec={
        "dp": float_param(1.0, 2.5, 0.1),
        "min_dist": int_param(5, 120, 1),
        "param1": int_param(20, 250, 1),
        "param2": int_param(10, 120, 1),
        "min_radius": int_param(2, 100, 1),
        "max_radius": int_param(10, 250, 1),
    },
    cpp_emit_fn=_cpp_hough_circles,
)
def eval_hough_circles(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    p = node.params
    gray = ensure_gray(img)
    vis = ensure_bgr(img).copy()
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=max(1.0, float(p.get("dp", 1.2))),
        minDist=max(4, int(p.get("min_dist", 28))),
        param1=max(10, float(p.get("param1", 100))),
        param2=max(5, float(p.get("param2", 32))),
        minRadius=max(2, int(p.get("min_radius", 8))),
        maxRadius=max(4, int(p.get("max_radius", 110))),
    )
    cnt = 0
    if circles is not None:
        pts = np.round(circles[0, :]).astype(int)
        cnt = len(pts)
        for cx, cy, r in pts:
            cv2.circle(vis, (cx, cy), r, (60, 255, 110), 2)
            cv2.circle(vis, (cx, cy), 2, (40, 80, 255), -1)
    ctx.graph.last_roi_count = cnt
    node.last_info = f"Circ={cnt}"
    ctx.set_out(node, 0, vis)
    return vis


def _cpp_convex_hull(node: VisionNode, ctx: CppEmitContext) -> None:
    cv_in = ctx.in_var(node, 0, "std::vector<std::vector<cv::Point>>{}")
    outs = ctx.out_vars(node)
    ctx.lines.extend([
        f"    std::vector<std::vector<cv::Point>> {outs[0]};",
        f"    {outs[0]}.reserve({cv_in}.size());",
        f"    for (const auto& c : {cv_in}) {{ std::vector<cv::Point> h; cv::convexHull(c, h); {outs[0]}.push_back(std::move(h)); }}",
        f"    cv::Mat {outs[1]} = cv::Mat::zeros(src_bgr.size(), CV_8UC1);",
        f"    cv::drawContours({outs[1]}, {outs[0]}, -1, cv::Scalar(255), -1);",
    ])


@register_node(
    op="convex_hull",
    category="ROI / Smiley",
    label="Convex Hull",
    inputs=[("Contours", "contours")],
    outputs=[("Contours", "contours"), ("Mask", "mask")],
    default_params={},
    params_spec={},
    cpp_emit_fn=_cpp_convex_hull,
)
def eval_convex_hull(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    contours = ctx.get_in(node, 0)
    if contours is None:
        return None
    hulls = [cv2.convexHull(c) for c in contours]
    vis = np.zeros((ctx.src_bgr.shape[0], ctx.src_bgr.shape[1]), dtype=np.uint8)
    cv2.drawContours(vis, hulls, -1, 255, -1)
    node.last_info = f"H={len(hulls)}"
    ctx.set_out(node, 0, hulls)
    ctx.set_out(node, 1, vis)
    return vis


def _cpp_symmetry_score(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    cv_in = ctx.in_var(node, 0, "std::vector<std::vector<cv::Point>>{}")
    bv = ctx.in_var(node, 1)
    outs = ctx.out_vars(node)
    p = node.params
    min_a = float(p.get("min_area", 180))
    max_a = float(p.get("max_area", 45000))
    min_asp = float(p.get("min_aspect", 0.55))
    min_circ = float(p.get("min_circ", 0.45))
    min_c = float(p.get("min_inner_contrast", 14.0))
    ctx.lines.extend([
        f"    cv::Mat {outs[0]} = ensure_bgr({bv}).clone();",
        f"    cv::Mat gsrc_{nid} = ensure_gray(src_bgr);",
        f"    std::vector<std::vector<cv::Point>> {outs[1]};",
        f"    for (const auto& c : {cv_in}) {{",
        f"        if (c.size() < 5) continue;",
        f"        double area = cv::contourArea(c); if (area < {min_a:.1f} || area > {max_a:.1f}) continue;",
        f"        double perim = cv::arcLength(c, true); double circ = perim > 1e-3 ? (4.0 * M_PI * area / (perim * perim)) : 0.0;",
        f"        if (circ < {min_circ:.3f}) continue;",
        f"        cv::RotatedRect el = cv::fitEllipse(c); float mn = std::min(el.size.width, el.size.height), mx = std::max(el.size.width, el.size.height);",
        f"        if (mn <= 2.0f || mx <= 2.0f || (mn / mx) < {min_asp:.3f}) continue;",
        f"        cv::Rect br = cv::boundingRect(c) & cv::Rect(0, 0, gsrc_{nid}.cols, gsrc_{nid}.rows);",
        f"        if (br.width <= 0 || br.height <= 0) continue;",
        f"        cv::Scalar ms_{nid}, ss_{nid}; cv::meanStdDev(gsrc_{nid}(br), ms_{nid}, ss_{nid});",
        f"        if (ss_{nid}[0] < {min_c:.2f}) continue;",
        f"        {outs[1]}.push_back(c);",
        f"        cv::ellipse({outs[0]}, el, cv::Scalar(60, 255, 110), 2);",
        f"    }}",
    ])


@register_node(
    op="symmetry_score",
    category="ROI / Smiley",
    label="Smiley Ring / Symmetry",
    inputs=[("Contours", "contours"), ("Base", "image")],
    outputs=[("Overlay", "image"), ("Contours", "contours")],
    default_params={"min_area": 180, "max_area": 45000, "min_aspect": 0.55, "min_inner_contrast": 14.0, "min_circ": 0.45},
    params_spec={
        "min_area": int_param(20, 8000, 1),
        "max_area": int_param(500, 150000, 1),
        "min_aspect": float_param(0.1, 1.0, 0.01),
        "min_inner_contrast": float_param(2.0, 60.0, 0.1),
        "min_circ": float_param(0.05, 1.0, 0.01),
    },
    cpp_emit_fn=_cpp_symmetry_score,
)
def eval_symmetry_score(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    p = node.params
    src_bgr = ctx.src_bgr
    contours = ctx.get_in(node, 0)
    base = ctx.get_in(node, 1)
    vis = ensure_bgr(base).copy() if base is not None else src_bgr.copy()
    gray_src = ensure_gray(src_bgr)
    if contours is None:
        contours = []
    min_a = float(p.get("min_area", 180))
    max_a = float(p.get("max_area", 45000))
    min_asp = float(p.get("min_aspect", 0.55))
    min_circ = float(p.get("min_circ", 0.45))
    min_c = float(p.get("min_inner_contrast", 14.0))
    kept_s: list[np.ndarray] = []
    for c in contours:
        if len(c) < 5:
            continue
        area = cv2.contourArea(c)
        if not (min_a <= area <= max_a):
            continue
        perim = cv2.arcLength(c, True)
        circ = 4.0 * math.pi * area / (perim * perim) if perim > 1e-3 else 0.0
        if circ < min_circ:
            continue
        ellipse = cv2.fitEllipse(c)
        (cx, cy), (w, h), _ = ellipse
        if w <= 2.0 or h <= 2.0:
            continue
        asp = min(w, h) / max(w, h)
        if asp < min_asp:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        patch = gray_src[max(0, y) : min(gray_src.shape[0], y + bh), max(0, x) : min(gray_src.shape[1], x + bw)]
        if patch.size == 0 or float(np.std(patch)) < min_c:
            continue
        kept_s.append(c)
        if ctx.collect_roi_crops and len(ctx.graph.last_rois) < 6:
            ctx.graph.last_rois.append({
                "cx": float(cx), "cy": float(cy), "area": float(area),
                "aspect": float(asp), "circ": float(circ), "sol": float(np.std(patch)),
                "bbox": (int(x), int(y), int(x + bw), int(y + bh)),
                "crop": (vis if base is not None else src_bgr)[
                    max(0, y - 4) : min((vis if base is not None else src_bgr).shape[0], y + bh + 4),
                    max(0, x - 4) : min((vis if base is not None else src_bgr).shape[1], x + bw + 4),
                ].copy(),
            })
        cv2.ellipse(vis, ellipse, (60, 255, 110), 2)
        cv2.putText(vis, f"{circ:.2f}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 255, 110), 1)
    ctx.graph.last_roi_count = len(kept_s)
    node.last_info = f"Sym={len(kept_s)}"
    ctx.set_out(node, 0, vis)
    ctx.set_out(node, 1, kept_s)
    return vis
