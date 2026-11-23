"""ROI crop, square padding, resize, smiley ROI/algo classifier, and victim overlay nodes."""

from __future__ import annotations

import cv2
import numpy as np

from ..registry import bool_param, enum_param, float_param, int_param, str_param
from ..registry import CppEmitContext, EvalContext, VisionNode, ensure_bgr, ensure_gray, register_node


def _cpp_roi_crop(node: VisionNode, ctx: CppEmitContext) -> None:
    cv_in = ctx.in_var(node, 0, "std::vector<std::vector<cv::Point>>{}")
    iv = ctx.in_var(node, 1)
    outs = ctx.out_vars(node)
    p = node.params
    pad = max(0, int(p.get("pad", 6)))
    tsz = int(p.get("size", 0))
    sq_pad = bool(p.get("square_pad", True))
    empty_sz = tsz if tsz > 0 else 64
    ctx.lines.extend([
        f"    cv::Mat {outs[0]} = cv::Mat::zeros({empty_sz}, {empty_sz}, {iv}.type());",
        f"    if (!{cv_in}.empty()) {{",
        f"        auto best_it = std::max_element({cv_in}.begin(), {cv_in}.end(), [](const auto& a, const auto& b){{ return cv::contourArea(a) < cv::contourArea(b); }});",
        f"        cv::Rect r = cv::boundingRect(*best_it);",
    ])
    if sq_pad:
        ctx.lines.extend([
            f"        int side = std::max(r.width, r.height) + 2 * {pad};",
            f"        int cx = r.x + r.width / 2, cy = r.y + r.height / 2;",
            f"        int sx0 = cx - side / 2, sy0 = cy - side / 2, sx1 = sx0 + side, sy1 = sy0 + side;",
            f"        int ix0 = std::max(0, sx0), iy0 = std::max(0, sy0), ix1 = std::min({iv}.cols, sx1), iy1 = std::min({iv}.rows, sy1);",
            f"        if (ix1 > ix0 && iy1 > iy0) {{",
            f"            cv::Mat sub = {iv}(cv::Rect(ix0, iy0, ix1 - ix0, iy1 - iy0));",
            f"            if (ix0 != sx0 || iy0 != sy0 || ix1 != sx1 || iy1 != sy1)",
            f"                cv::copyMakeBorder(sub, sub, iy0 - sy0, sy1 - iy1, ix0 - sx0, sx1 - ix1, cv::BORDER_CONSTANT, cv::Scalar::all(255));",
        ])
    else:
        ctx.lines.extend([
            f"        int ix0 = std::max(0, r.x - {pad}), iy0 = std::max(0, r.y - {pad});",
            f"        int ix1 = std::min({iv}.cols, r.x + r.width + {pad}), iy1 = std::min({iv}.rows, r.y + r.height + {pad});",
            f"        if (ix1 > ix0 && iy1 > iy0) {{",
            f"            cv::Mat sub = {iv}(cv::Rect(ix0, iy0, ix1 - ix0, iy1 - iy0));",
        ])
    if tsz > 0:
        ctx.lines.append(f"            cv::resize(sub, {outs[0]}, cv::Size({tsz}, {tsz}), 0, 0, cv::INTER_AREA);")
    else:
        ctx.lines.append(f"            {outs[0]} = sub.clone();")
    ctx.lines.extend([
        "        }",
        "    }",
    ])


@register_node(
    op="roi_crop",
    category="ROI / Smiley",
    label="ROI Crop",
    inputs=[("Contours", "contours"), ("Base", "image")],
    outputs=[("Crop", "image")],
    default_params={"index": 0, "pad": 0, "square_pad": False, "fit_view": False, "size": 0},
    params_spec={
        "index": int_param(0, 5, 1),
        "pad": int_param(0, 60, 1),
        "square_pad": bool_param(),
        "fit_view": bool_param(),
        "size": int_param(0, 512, 1),
    },
    cpp_emit_fn=_cpp_roi_crop,
)
def eval_roi_crop(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    p = node.params
    src_bgr = ctx.src_bgr
    contours = ctx.get_in(node, 0)
    base = ctx.get_in(node, 1)
    img_ref = gray_ref = base if base is not None else src_bgr
    tsz = max(0, int(p.get("size", 0)))
    empty_sz = tsz if tsz > 0 else 64
    if not contours:
        node.last_info = "No ROI"
        out = (
            np.zeros((empty_sz, empty_sz), dtype=np.uint8)
            if img_ref.ndim == 2
            else np.zeros((empty_sz, empty_sz, 3), dtype=np.uint8)
        )
        ctx.set_out(node, 0, out)
        return out
    sorted_c = sorted(contours, key=cv2.contourArea, reverse=True)
    if ctx.graph.last_roi_count == 0:
        ctx.graph.last_roi_count = len(sorted_c)
        if ctx.collect_roi_crops:
            for c_r in sorted_c[:6]:
                rx, ry, rbw, rbh = cv2.boundingRect(c_r)
                ctx.graph.last_rois.append({
                    "cx": float(rx + rbw * 0.5),
                    "cy": float(ry + rbh * 0.5),
                    "area": float(cv2.contourArea(c_r)),
                    "aspect": float(rbw) / max(float(rbh), 1.0),
                    "circ": 1.0,
                    "sol": 1.0,
                    "bbox": (int(rx), int(ry), int(rx + rbw), int(ry + rbh)),
                    "crop": gray_ref[
                        max(0, ry - 4) : min(gray_ref.shape[0], ry + rbh + 4),
                        max(0, rx - 4) : min(gray_ref.shape[1], rx + rbw + 4),
                    ].copy(),
                })
    idx = min(max(0, int(p.get("index", 0))), len(sorted_c) - 1)
    pad = max(0, int(p.get("pad", 6)))
    x, y, bw, bh = cv2.boundingRect(sorted_c[idx])
    if bool(p.get("square_pad", True)):
        side = max(bw, bh) + 2 * pad
        cx_r, cy_r = x + bw * 0.5, y + bh * 0.5
        sx0 = int(round(cx_r - side * 0.5))
        sy0 = int(round(cy_r - side * 0.5))
        sx1, sy1 = sx0 + side, sy0 + side
        ix0, iy0 = max(0, sx0), max(0, sy0)
        ix1, iy1 = min(img_ref.shape[1], sx1), min(img_ref.shape[0], sy1)
        sub = img_ref[iy0:iy1, ix0:ix1]
        if sub.size == 0 or (ix0 == sx0 and iy0 == sy0 and ix1 == sx1 and iy1 == sy1):
            crop = sub
        else:
            fill_v = 255 if img_ref.ndim == 2 else (255, 255, 255)
            crop = cv2.copyMakeBorder(
                sub,
                iy0 - sy0,
                sy1 - iy1,
                ix0 - sx0,
                sx1 - ix1,
                cv2.BORDER_CONSTANT,
                value=fill_v,
            )
    else:
        y0, y1 = max(0, y - pad), min(img_ref.shape[0], y + bh + pad)
        x0, x1 = max(0, x - pad), min(img_ref.shape[1], x + bw + pad)
        crop = img_ref[y0:y1, x0:x1]
    if crop.size == 0:
        node.last_info = "Empty"
        ctx.set_out(node, 0, img_ref)
        return img_ref
    if bool(p.get("fit_view", False)):
        out = cv2.resize(crop, (img_ref.shape[1], img_ref.shape[0]), interpolation=cv2.INTER_NEAREST)
    elif tsz > 0:
        interp = cv2.INTER_AREA if (crop.shape[1] >= tsz and crop.shape[0] >= tsz) else cv2.INTER_LINEAR
        out = cv2.resize(crop, (tsz, tsz), interpolation=interp)
    else:
        out = crop.copy()
    node.last_info = f"{out.shape[1]}x{out.shape[0]}"
    ctx.set_out(node, 0, out)
    return out


def _cpp_pad_square(node: VisionNode, ctx: CppEmitContext) -> None:
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    val = (255, 0, 128)[max(0, min(2, int(node.params.get("color", 0))))]
    ctx.lines.extend([
        f"    cv::Mat {outs[0]} = {iv};",
        f"    if ({iv}.rows != {iv}.cols) {{",
        f"        int side = std::max({iv}.rows, {iv}.cols);",
        f"        int top = (side - {iv}.rows) / 2, left = (side - {iv}.cols) / 2;",
        f"        cv::copyMakeBorder({iv}, {outs[0]}, top, side - {iv}.rows - top, left, side - {iv}.cols - left, cv::BORDER_CONSTANT, cv::Scalar::all({val}));",
        "    }",
    ])


@register_node(
    op="pad_square",
    category="ROI / Smiley",
    label="Pad to Square",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"color": 0},  # 0=White (255), 1=Black (0), 2=Gray (128)
    params_spec={
        "color": enum_param(['White (255)', 'Black (0)', 'Gray (128)']),
    },
    cpp_emit_fn=_cpp_pad_square,
)
def eval_pad_square(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img_in = ctx.get_in(node, 0)
    if img_in is None:
        return None
    h, w = img_in.shape[:2]
    if h == w:
        out = img_in
    else:
        side = max(h, w)
        val = (255, 0, 128)[max(0, min(2, int(node.params.get("color", 0))))]
        shape = (side, side) if img_in.ndim == 2 else (side, side, img_in.shape[2])
        out = np.full(shape, val, dtype=img_in.dtype)
        y0 = (side - h) // 2
        x0 = (side - w) // 2
        out[y0 : y0 + h, x0 : x0 + w] = img_in
    node.last_info = f"{out.shape[1]}x{out.shape[0]}"
    ctx.set_out(node, 0, out)
    return out


def _cpp_resize(node: VisionNode, ctx: CppEmitContext) -> None:
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    p = node.params
    preset = int(p.get("preset", 1))
    tw, th = (
        (32, 32)
        if preset == 0
        else (
            (64, 64)
            if preset == 1
            else (
                (128, 128)
                if preset == 2
                else (max(8, int(p.get("width", 64))), max(8, int(p.get("height", 64))))
            )
        )
    )
    interp_idx = int(p.get("interp", 0))
    interp_map = {1: "cv::INTER_NEAREST", 2: "cv::INTER_LINEAR", 3: "cv::INTER_AREA", 4: "cv::INTER_CUBIC"}
    interp_cpp = interp_map.get(interp_idx, "cv::INTER_AREA")
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::resize({iv}, {outs[0]}, cv::Size({tw}, {th}), 0, 0, {interp_cpp});")


@register_node(
    op="resize",
    category="ROI / Smiley",
    label="Resize / Scale",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"preset": 1, "width": 64, "height": 64, "interp": 0},
    params_spec={
        "preset": enum_param(['32x32', '64x64', '128x128', 'Custom']),
        "width": int_param(8, 512, 1, visible_if={'param': 'preset', 'in': [3]}),
        "height": int_param(8, 512, 1, visible_if={'param': 'preset', 'in': [3]}),
        "interp": enum_param(['Auto', 'Nearest', 'Linear', 'Area', 'Cubic']),
    },
    cpp_emit_fn=_cpp_resize,
)
def eval_resize(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img_in = ctx.get_in(node, 0)
    if img_in is None:
        return None
    p = node.params
    preset = int(p.get("preset", 1))
    if preset == 0:
        tw, th = 32, 32
    elif preset == 1:
        tw, th = 64, 64
    elif preset == 2:
        tw, th = 128, 128
    else:
        tw = max(8, int(p.get("width", 64)))
        th = max(8, int(p.get("height", 64)))
    ih, iw = img_in.shape[:2]
    interp_idx = int(p.get("interp", 0))
    if interp_idx == 1:
        interp = cv2.INTER_NEAREST
    elif interp_idx == 2:
        interp = cv2.INTER_LINEAR
    elif interp_idx == 3:
        interp = cv2.INTER_AREA
    elif interp_idx == 4:
        interp = cv2.INTER_CUBIC
    else:
        interp = cv2.INTER_AREA if (iw >= tw and ih >= th) else cv2.INTER_LINEAR
    out = cv2.resize(img_in, (tw, th), interpolation=interp)
    node.last_info = f"{tw}x{th}"
    ctx.set_out(node, 0, out)
    return out


def _cpp_smiley_32x32(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    cv_in = ctx.in_var(node, 0, "std::vector<std::vector<cv::Point>>{}")
    iv = ctx.in_var(node, 1)
    outs = ctx.out_vars(node)
    p = node.params
    pad = max(0, int(p.get("pad", 4)))
    mode = int(p.get("mode", 2))
    inv = bool(p.get("invert", False))
    tsz = (32, 64, 128)[max(0, min(2, int(p.get("size", 0))))]
    ctx.member_decls.append(f"    cv::Ptr<cv::CLAHE> clahe_{nid}_;")
    ctx.ctor_inits.append(f"        clahe_{nid}_ = cv::createCLAHE(2.2, cv::Size(4, 4));")
    ctx.lines.extend([
        f"    cv::Mat gray_ref_{nid} = ensure_gray({iv});",
        f"    cv::Mat {outs[0]} = cv::Mat::zeros({tsz}, {tsz}, CV_8UC1);",
        f"    if (!{cv_in}.empty()) {{",
        f"        auto best_it = std::max_element({cv_in}.begin(), {cv_in}.end(), [](const auto& a, const auto& b){{ return cv::contourArea(a) < cv::contourArea(b); }});",
        f"        cv::Rect r = cv::boundingRect(*best_it);",
        f"        int side = std::max(r.width, r.height) + 2 * {pad};",
        f"        int cx = r.x + r.width / 2, cy = r.y + r.height / 2;",
        f"        cv::Rect roi(std::max(0, cx - side / 2), std::max(0, cy - side / 2), 0, 0);",
        f"        roi.width = std::min(gray_ref_{nid}.cols - roi.x, side); roi.height = std::min(gray_ref_{nid}.rows - roi.y, side);",
        f"        if (roi.width > 0 && roi.height > 0) {{",
        f"            cv::Mat scaled; cv::resize(gray_ref_{nid}(roi), scaled, cv::Size({tsz}, {tsz}), 0, 0, cv::INTER_AREA);",
        f"            clahe_{nid}_->apply(scaled, scaled);",
    ])
    if mode == 1:
        ctx.lines.append(f"            cv::threshold(scaled, {outs[0]}, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);")
    elif mode == 2:
        ctx.lines.append(f"            cv::adaptiveThreshold(scaled, {outs[0]}, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY, 9, 2);")
    else:
        ctx.lines.append(f"            {outs[0]} = scaled;")
    if inv:
        ctx.lines.append(f"            cv::bitwise_not({outs[0]}, {outs[0]});")
    ctx.lines.extend([
        "        }",
        "    }",
    ])


@register_node(
    op="smiley_32x32",
    category="ROI / Smiley",
    label="Smiley ROI 32/64",
    inputs=[("Contours", "contours"), ("Img/Mask", "image")],
    outputs=[("ROI", "image")],
    default_params={"mode": 2, "size": 0, "index": 0, "pad": 4, "square_pad": True, "invert": False},
    params_spec={
        "mode": enum_param(['Grayscale', 'Otsu Bin', 'Adaptive Bin', 'As-Is']),
        "size": enum_param(['32x32', '64x64', '128x128']),
        "index": int_param(0, 5, 1),
        "pad": int_param(0, 24, 1),
        "square_pad": bool_param(),
        "invert": bool_param(),
    },
    cpp_emit_fn=_cpp_smiley_32x32,
)
def eval_smiley_32x32(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    p = node.params
    src_bgr = ctx.src_bgr
    contours = ctx.get_in(node, 0)
    img_in = ctx.get_in(node, 1)
    gray_ref = ensure_gray(img_in) if img_in is not None else ensure_gray(src_bgr)
    tsz = (32, 64, 128)[max(0, min(2, int(p.get("size", 0))))]
    if not contours:
        node.last_info = "No ROI"
        out = np.zeros((tsz, tsz), dtype=np.uint8)
        ctx.set_out(node, 0, out)
        return out

    sorted_c = sorted(contours, key=cv2.contourArea, reverse=True)
    if ctx.graph.last_roi_count == 0:
        ctx.graph.last_roi_count = len(sorted_c)
        if ctx.collect_roi_crops:
            for c_r in sorted_c[:6]:
                rx, ry, rbw, rbh = cv2.boundingRect(c_r)
                ctx.graph.last_rois.append({
                    "cx": float(rx + rbw * 0.5),
                    "cy": float(ry + rbh * 0.5),
                    "area": float(cv2.contourArea(c_r)),
                    "aspect": float(rbw) / max(float(rbh), 1.0),
                    "circ": 1.0,
                    "sol": 1.0,
                    "bbox": (int(rx), int(ry), int(rx + rbw), int(ry + rbh)),
                    "crop": gray_ref[
                        max(0, ry - 4) : min(gray_ref.shape[0], ry + rbh + 4),
                        max(0, rx - 4) : min(gray_ref.shape[1], rx + rbw + 4),
                    ].copy(),
                })
    idx = min(max(0, int(p.get("index", 0))), len(sorted_c) - 1)
    pad = max(0, int(p.get("pad", 4)))
    x, y, bw, bh = cv2.boundingRect(sorted_c[idx])
    if bool(p.get("square_pad", True)):
        side = max(bw, bh) + 2 * pad
        cx_r, cy_r = x + bw * 0.5, y + bh * 0.5
        x0 = max(0, int(round(cx_r - side * 0.5)))
        y0 = max(0, int(round(cy_r - side * 0.5)))
        x1 = min(gray_ref.shape[1], int(round(cx_r + side * 0.5)))
        y1 = min(gray_ref.shape[0], int(round(cy_r + side * 0.5)))
    else:
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(gray_ref.shape[1], x + bw + pad), min(gray_ref.shape[0], y + bh + pad)

    crop = gray_ref[y0:y1, x0:x1]
    if crop.size == 0:
        out = np.zeros((tsz, tsz), dtype=np.uint8)
        node.last_info = "Empty"
        ctx.set_out(node, 0, out)
        return out

    interp = cv2.INTER_AREA if min(crop.shape[:2]) >= tsz else cv2.INTER_LINEAR
    scaled = cv2.resize(crop, (tsz, tsz), interpolation=interp)
    scaled = ctx.graph.get_clahe(2.2, 4).apply(scaled)
    mode = int(p.get("mode", 2))
    if mode == 1:
        _, out = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    elif mode == 2:
        out = cv2.adaptiveThreshold(scaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 9, 2)
    else:
        out = scaled
    if bool(p.get("invert", False)):
        out = cv2.bitwise_not(out)
    node.last_info = f"{tsz}x{tsz} OK"
    ctx.set_out(node, 0, out)
    return out


def _cpp_smiley_algo(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    p = node.params
    inv = bool(p.get("invert", True))
    ct = float(p.get("curve_thresh", 0.85))
    ctx.lines.extend([
        f"    cv::Mat g32_{nid} = ensure_gray({iv});",
        f"    if (g32_{nid}.rows != 32 || g32_{nid}.cols != 32) cv::resize(g32_{nid}, g32_{nid}, cv::Size(32, 32), 0, 0, cv::INTER_AREA);",
        f"    cv::Mat bw_{nid}; cv::threshold(g32_{nid}, bw_{nid}, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);",
    ])
    if inv:
        ctx.lines.append(f"    cv::bitwise_not(bw_{nid}, bw_{nid});")
    ctx.lines.extend([
        f"    int l_cnt_{nid} = cv::countNonZero(bw_{nid}(cv::Rect(6, 7, 10, 10)));",
        f"    int r_cnt_{nid} = cv::countNonZero(bw_{nid}(cv::Rect(16, 7, 10, 10)));",
        f"    cv::Mat mouth_{nid} = bw_{nid}(cv::Rect(9, 17, 14, 8));",
        f"    std::vector<cv::Point> mpts_{nid}; cv::findNonZero(mouth_{nid}, mpts_{nid});",
        f'    std::string lbl_{nid} = "fake/none";',
        f"    double ratio_{nid} = static_cast<double>(l_cnt_{nid}) / std::max(r_cnt_{nid}, 1);",
        f"    if (l_cnt_{nid} >= 2 && r_cnt_{nid} >= 2 && ratio_{nid} >= 0.3 && ratio_{nid} <= 3.3 && mpts_{nid}.size() >= 5) {{",
        f"        int x0 = 999, x1 = -1;",
        f"        for (const auto& pt : mpts_{nid}) {{ x0 = std::min(x0, pt.x); x1 = std::max(x1, pt.x); }}",
        f"        int span = x1 - x0;",
        f"        if (span >= 6) {{",
        f"            double t1 = x0 + span * 0.33, t2 = x0 + span * 0.67;",
        f"            double end_sum = 0.0, mid_sum = 0.0; int end_n = 0, mid_n = 0;",
        f"            for (const auto& pt : mpts_{nid}) {{",
        f"                if (pt.x <= t1 || pt.x >= t2) {{ end_sum += pt.y; end_n++; }}",
        f"                else {{ mid_sum += pt.y; mid_n++; }}",
        f"            }}",
        f"            if (end_n > 0 && mid_n > 0) {{",
        f"                double diff = (mid_sum / mid_n) - (end_sum / end_n);",
        f'                if (diff > {ct:.3f}) lbl_{nid} = "happy";',
        f'                else if (diff < {-ct:.3f}) lbl_{nid} = "sad";',
        f'                else lbl_{nid} = "neutral";',
        f"            }}",
        f"        }}",
        f"    }}",
        f"    cv::Mat {outs[0]}; cv::resize(ensure_bgr(g32_{nid}), {outs[0]}, cv::Size(128, 128), 0, 0, cv::INTER_NEAREST);",
        f'    bool valid_{nid} = (lbl_{nid} == "happy" || lbl_{nid} == "sad" || lbl_{nid} == "neutral");',
        f'    if (valid_{nid} && !_has_victim) {{ _last_cnn_label = lbl_{nid}; _has_victim = true; }}',
        f"    cv::putText({outs[0]}, lbl_{nid}, cv::Point(6, 18), cv::FONT_HERSHEY_SIMPLEX, 0.55, valid_{nid} ? cv::Scalar(60, 240, 100) : cv::Scalar(60, 80, 240), 2);",
    ])


@register_node(
    op="smiley_algo",
    category="ROI / Smiley",
    label="Smiley Algo Classifier",
    inputs=[("32x32", "image")],
    outputs=[("Annotated", "image")],
    default_params={"curve_thresh": 1.4, "invert": True},
    params_spec={
        "curve_thresh": float_param(0.4, 4.0, 0.01),
        "invert": bool_param(),
    },
    cpp_emit_fn=_cpp_smiley_algo,
)
def eval_smiley_algo(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img_in = ctx.get_in(node, 0)
    if img_in is None:
        return None
    p = node.params
    g32 = ensure_gray(img_in)
    if g32.shape != (32, 32):
        g32 = cv2.resize(g32, (32, 32), interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(g32, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if bool(p.get("invert", True)):
        bw = cv2.bitwise_not(bw)

    eyes_l = bw[7:17, 6:16]
    eyes_r = bw[7:17, 16:26]
    l_cnt = int(np.count_nonzero(eyes_l))
    r_cnt = int(np.count_nonzero(eyes_r))
    mouth = bw[17:25, 9:23]
    ys, xs = np.where(mouth > 0)

    label = "fake/none"
    if l_cnt >= 2 and r_cnt >= 2 and 0.3 <= (l_cnt / max(r_cnt, 1)) <= 3.3 and len(xs) >= 5:
        span = int(xs.max() - xs.min())
        if span >= 6:
            x0, x1 = int(xs.min()), int(xs.max())
            t1 = x0 + span * 0.33
            t2 = x0 + span * 0.67
            ends_y = ys[(xs <= t1) | (xs >= t2)]
            mid_y = ys[(xs > t1) & (xs < t2)]
            if len(ends_y) > 0 and len(mid_y) > 0:
                diff = float(np.mean(mid_y) - np.mean(ends_y))
                ct = float(p.get("curve_thresh", 0.85))
                if diff > ct:
                    label = "happy"
                elif diff < -ct:
                    label = "sad"
                else:
                    label = "neutral"

    vis = cv2.resize(ensure_bgr(g32), (128, 128), interpolation=cv2.INTER_NEAREST)
    col = (60, 240, 100) if label in ("happy", "sad", "neutral") else (60, 80, 240)
    cv2.putText(vis, label.upper(), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    node.last_info = label.upper()
    if label in ("happy", "sad", "neutral") and ctx.graph.last_detection is None:
        ctx.graph.last_detection = (label, 0.85)
    ctx.set_out(node, 0, vis)
    return vis


def _cpp_victim_overlay(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    cv_in = ctx.in_var(node, 1, "std::vector<std::vector<cv::Point>>{}")
    cnn_in = ctx.in_var(node, 2, '""')
    cog_in = ctx.in_var(node, 3, '""')
    outs = ctx.out_vars(node)
    ctx.lines.extend([
        f"    cv::Mat {outs[0]} = ensure_bgr({iv}).clone();",
        f'    bool valid_cnn_{nid} = !{cnn_in}.empty() && {cnn_in}[0] != \'?\' && {cnn_in}.find("unknown") == std::string::npos;',
        f"    for (size_t i = 0; i < {cv_in}.size() && i < 3; ++i) {{",
        f"        if ({cv_in}[i].size() >= 5) cv::ellipse({outs[0]}, cv::fitEllipse({cv_in}[i]), valid_cnn_{nid} ? cv::Scalar(60, 255, 110) : cv::Scalar(170, 170, 170), 2);",
        "    }",
        f'    if (!{cnn_in}.empty()) cv::putText({outs[0]}, "CNN: " + {cnn_in}, cv::Point(8, 22), cv::FONT_HERSHEY_SIMPLEX, 0.56, valid_cnn_{nid} ? cv::Scalar(60, 255, 110) : cv::Scalar(0, 180, 255), 2);',
        f'    if (!{cog_in}.empty()) cv::putText({outs[0]}, "COG: " + {cog_in}, cv::Point(8, 46), cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(0, 220, 255), 2);',
    ])


@register_node(
    op="victim_overlay",
    category="ROI / Smiley",
    label="Victim Overlay",
    inputs=[("Img", "image"), ("Contours", "contours"), ("CNN", "text"), ("Cognitive", "text")],
    outputs=[("Annotated", "image")],
    default_params={},
    params_spec={},
    cpp_emit_fn=_cpp_victim_overlay,
)
def eval_victim_overlay(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img_in = ctx.get_in(node, 0)
    vis = ensure_bgr(img_in).copy() if img_in is not None else ctx.src_bgr.copy()
    contours = ctx.get_in(node, 1)
    cnn_txt = ctx.get_in(node, 2)
    cog_txt = ctx.get_in(node, 3)

    cnn_s = str(cnn_txt).strip() if cnn_txt else ""
    cog_s = str(cog_txt).strip() if cog_txt else ""
    is_valid_cnn = (
        bool(cnn_s)
        and not cnn_s.startswith("?")
        and "unknown" not in cnn_s.lower()
        and cnn_s != "no ROI"
    )

    if contours:
        col_c = (60, 255, 110) if is_valid_cnn else (170, 170, 170)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            if len(c) >= 5:
                try:
                    cv2.ellipse(vis, cv2.fitEllipse(c), col_c, 2)
                    continue
                except cv2.error:
                    pass
            cv2.drawContours(vis, [c], -1, col_c, 2)

    if cnn_s:
        col_t = (60, 255, 110) if is_valid_cnn else (0, 180, 255)
        cv2.putText(vis, f"CNN: {cnn_s}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col_t, 2, cv2.LINE_AA)
    else:
        cv2.putText(vis, "CNN: --", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 160, 160), 1, cv2.LINE_AA)

    if cog_s and cog_s != "gated":
        cv2.putText(vis, f"COG: {cog_s}", (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 220, 255), 2, cv2.LINE_AA)
        node.last_info = f"{cnn_s} | {cog_s}"
    else:
        node.last_info = cnn_s or "idle"

    ctx.set_out(node, 0, vis)
    return vis
