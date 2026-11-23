"""Morphology, edge detection, bitwise/combine, and mask logic nodes."""

from __future__ import annotations

import cv2
import numpy as np

from ..registry import bool_param, enum_param, float_param, int_param, str_param
from ..registry import CppEmitContext, EvalContext, VisionNode, ensure_bgr, ensure_gray, register_node


def _cpp_morphology(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    p = node.params
    mops = (
        "cv::MORPH_OPEN",
        "cv::MORPH_CLOSE",
        "cv::MORPH_ERODE",
        "cv::MORPH_DILATE",
        "cv::MORPH_GRADIENT",
        "cv::MORPH_TOPHAT",
        "cv::MORPH_BLACKHAT",
    )
    mop = mops[int(p.get("op", 1)) % 7]
    shp = "cv::MORPH_ELLIPSE" if int(p.get("shape", 1)) == 1 else "cv::MORPH_RECT"
    k = max(1, int(p.get("ksize", 3)) | 1)
    it = max(1, int(p.get("iterations", 1)))
    ctx.member_decls.append(f"    cv::Mat ker_{nid}_;")
    ctx.ctor_inits.append(f"        ker_{nid}_ = cv::getStructuringElement({shp}, cv::Size({k}, {k}));")
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::morphologyEx(ensure_gray({iv}), {outs[0]}, {mop}, ker_{nid}_, cv::Point(-1, -1), {it});")


@register_node(
    op="morphology",
    category="Morphology",
    label="Morphology",
    inputs=[("Mask", "mask")],
    outputs=[("Mask", "mask")],
    default_params={"op": 1, "shape": 1, "ksize": 3, "iterations": 1},
    params_spec={
        "op": enum_param(['Open', 'Close', 'Erode', 'Dilate', 'Gradient', 'TopHat', 'BlackHat']),
        "shape": enum_param(['Rect', 'Ellipse']),
        "ksize": int_param(1, 19, 2, odd=True),
        "iterations": int_param(1, 6, 1),
    },
    cpp_emit_fn=_cpp_morphology,
)
def eval_morphology(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    mask = ctx.get_in(node, 0)
    if mask is None:
        return None
    p = node.params
    m = ensure_gray(mask)
    mop = (
        cv2.MORPH_OPEN,
        cv2.MORPH_CLOSE,
        cv2.MORPH_ERODE,
        cv2.MORPH_DILATE,
        cv2.MORPH_GRADIENT,
        cv2.MORPH_TOPHAT,
        cv2.MORPH_BLACKHAT,
    )[int(p.get("op", 1)) % 7]
    shape = cv2.MORPH_ELLIPSE if int(p.get("shape", 1)) == 1 else cv2.MORPH_RECT
    k = max(1, int(p.get("ksize", 3)) | 1)
    iters = max(1, int(p.get("iterations", 1)))
    ker = ctx.graph.get_structuring_element(shape, k)
    out = cv2.morphologyEx(m, mop, ker, iterations=iters)
    ctx.set_out(node, 0, out)
    return out


def _cpp_canny(node: VisionNode, ctx: CppEmitContext) -> None:
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    t1 = int(node.params.get("t1", 50))
    t2 = int(node.params.get("t2", 150))
    ap = int(node.params.get("aperture", 3))
    if ap not in (3, 5, 7):
        ap = 3
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::Canny(ensure_gray({iv}), {outs[0]}, {t1}, {t2}, {ap});")


@register_node(
    op="canny",
    category="Edges",
    label="Canny Edges",
    inputs=[("In", "image")],
    outputs=[("Edges", "mask")],
    default_params={"t1": 50, "t2": 150, "aperture": 3},
    params_spec={
        "t1": int_param(0, 255, 1),
        "t2": int_param(0, 255, 1),
        "aperture": enum_param(['3', '5', '7'], values=[3, 5, 7]),
    },
    cpp_emit_fn=_cpp_canny,
)
def eval_canny(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    gray = ensure_gray(img)
    t1 = int(node.params.get("t1", 50))
    t2 = int(node.params.get("t2", 150))
    ap = int(node.params.get("aperture", 3))
    if ap not in (3, 5, 7):
        ap = 3
    out = cv2.Canny(gray, t1, t2, apertureSize=ap)
    ctx.set_out(node, 0, out)
    return out


def _cpp_sobel_laplacian(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    k = min(7, max(1, int(node.params.get("ksize", 3)) | 1))
    if int(node.params.get("method", 0)) == 1:
        ctx.lines.append(f"    cv::Mat lap_{nid}, {outs[0]}; cv::Laplacian(ensure_gray({iv}), lap_{nid}, CV_16S, {k});")
        ctx.lines.append(f"    cv::convertScaleAbs(lap_{nid}, {outs[0]});")
    else:
        ctx.lines.append(f"    cv::Mat g_{nid} = ensure_gray({iv}), gx_{nid}, gy_{nid}, mag_{nid}, {outs[0]};")
        ctx.lines.append(f"    cv::Sobel(g_{nid}, gx_{nid}, CV_32F, 1, 0, {k}); cv::Sobel(g_{nid}, gy_{nid}, CV_32F, 0, 1, {k});")
        ctx.lines.append(f"    cv::magnitude(gx_{nid}, gy_{nid}, mag_{nid}); mag_{nid}.convertTo({outs[0]}, CV_8U);")


@register_node(
    op="sobel_laplacian",
    category="Edges",
    label="Sobel / Laplacian",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"method": 0, "ksize": 3},
    params_spec={
        "method": enum_param(['Sobel Mag', 'Laplacian']),
        "ksize": int_param(1, 7, 2, odd=True),
    },
    cpp_emit_fn=_cpp_sobel_laplacian,
)
def eval_sobel_laplacian(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    gray = ensure_gray(img)
    k = max(1, int(node.params.get("ksize", 3)) | 1)
    if int(node.params.get("method", 0)) == 1:
        lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=min(k, 7))
        out = cv2.convertScaleAbs(lap)
    else:
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=min(k, 7))
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=min(k, 7))
        mag = cv2.magnitude(gx, gy)
        out = np.clip(mag, 0, 255).astype(np.uint8)
    ctx.set_out(node, 0, out)
    return out


def _cpp_bitwise(node: VisionNode, ctx: CppEmitContext) -> None:
    av = ctx.in_var(node, 0)
    bv = ctx.in_var(node, 1)
    outs = ctx.out_vars(node)
    op_idx = int(node.params.get("op", 0))
    if op_idx == 5:
        ctx.lines.append(f"    cv::Mat {outs[0]}({av}.size(), {av}.type(), cv::Scalar::all(255));")
        ctx.lines.append(f"    {av}.copyTo({outs[0]}, ensure_gray({bv}));")
    elif op_idx == 0:
        ctx.lines.append(f"    cv::Mat {outs[0]}; {av}.copyTo({outs[0]}, ensure_gray({bv}));")
    else:
        fn = ("cv::bitwise_and", "cv::bitwise_and", "cv::bitwise_or", "cv::bitwise_xor", "cv::subtract")[op_idx % 5]
        ctx.lines.append(f"    cv::Mat {outs[0]}; {fn}({av}, {bv}, {outs[0]});")


@register_node(
    op="bitwise",
    category="Combine",
    label="Bitwise / Mask",
    inputs=[("A", "image"), ("B", "mask")],
    outputs=[("Out", "image")],
    default_params={"op": 0},  # 0=Mask Image, 1=AND, 2=OR, 3=XOR, 4=Subtract, 5=Mask (White BG)
    params_spec={
        "op": enum_param(['Mask Img', 'AND', 'OR', 'XOR', 'Subtract', 'Mask (White BG)']),
    },
    cpp_emit_fn=_cpp_bitwise,
)
def eval_bitwise(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    a = ctx.get_in(node, 0)
    b = ctx.get_in(node, 1)
    if a is None:
        return None
    if b is None:
        ctx.set_out(node, 0, a)
        return a
    op_idx = int(node.params.get("op", 0))
    if op_idx == 0:
        abgr = ensure_bgr(a)
        m = ensure_gray(b)
        out = cv2.bitwise_and(abgr, abgr, mask=m)
    elif op_idx == 5:
        m = ensure_gray(b)
        out = np.full_like(a, 255)
        out[m > 0] = a[m > 0]
    else:
        ag = ensure_bgr(a)
        bg = ensure_bgr(b)
        if op_idx == 1:
            out = cv2.bitwise_and(ag, bg)
        elif op_idx == 2:
            out = cv2.bitwise_or(ag, bg)
        elif op_idx == 3:
            out = cv2.bitwise_xor(ag, bg)
        else:
            out = cv2.subtract(ag, bg)
    ctx.set_out(node, 0, out)
    return out


def _cpp_overlay(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    bv = ctx.in_var(node, 0)
    mv = ctx.in_var(node, 1, "")
    outs = ctx.out_vars(node)
    colors = ((40, 220, 80), (220, 220, 40), (40, 220, 240), (60, 60, 240))
    c0, c1, c2 = colors[int(node.params.get("color_idx", 0)) % 4]
    alpha = float(node.params.get("alpha", 0.45))
    ctx.lines.append(f"    cv::Mat {outs[0]} = ensure_bgr({bv}).clone();")
    if mv:
        ctx.lines.append(f"    cv::Mat om_{nid} = ensure_gray({mv});")
        ctx.lines.append(f"    cv::Mat tint_{nid}({outs[0]}.size(), CV_8UC3, cv::Scalar({c0}, {c1}, {c2}));")
        ctx.lines.append(f"    cv::Mat blend_{nid}; cv::addWeighted({outs[0]}, {1.0 - alpha:.3f}, tint_{nid}, {alpha:.3f}, 0.0, blend_{nid});")
        ctx.lines.append(f"    blend_{nid}.copyTo({outs[0]}, om_{nid});")


@register_node(
    op="overlay",
    category="Combine",
    label="Overlay Mask",
    inputs=[("Base", "image"), ("Mask", "mask")],
    outputs=[("Out", "image")],
    default_params={"alpha": 0.45, "color_idx": 0},
    params_spec={
        "alpha": float_param(0.05, 1.0, 0.01),
        "color_idx": enum_param(['Green', 'Cyan', 'Yellow', 'Red']),
    },
    cpp_emit_fn=_cpp_overlay,
)
def eval_overlay(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    base = ctx.get_in(node, 0)
    mask = ctx.get_in(node, 1)
    if base is None:
        return None
    out = ensure_bgr(base).copy()
    if mask is not None:
        m = ensure_gray(mask) > 0
        colors = ((40, 220, 80), (220, 220, 40), (40, 220, 240), (60, 60, 240))
        col = np.array(colors[int(node.params.get("color_idx", 0)) % 4], dtype=np.float32)
        alpha = float(node.params.get("alpha", 0.45))
        out[m] = (out[m].astype(np.float32) * (1.0 - alpha) + col * alpha).astype(np.uint8)
    ctx.set_out(node, 0, out)
    return out


def _cpp_and_gate(node: VisionNode, ctx: CppEmitContext) -> None:
    av, bv = ctx.in_var(node, 0), ctx.in_var(node, 1)
    outs = ctx.out_vars(node)
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::bitwise_and(ensure_gray({av}), ensure_gray({bv}), {outs[0]});")


@register_node(
    op="and_gate",
    category="Logic",
    label="AND Gate",
    inputs=[("A", "mask"), ("B", "mask")],
    outputs=[("Out", "mask")],
    default_params={},
    params_spec={},
    cpp_emit_fn=_cpp_and_gate,
)
def eval_and_gate(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    a = ctx.get_in(node, 0)
    b = ctx.get_in(node, 1)
    if a is None and b is None:
        return None
    if a is None or b is None:
        out = ensure_gray(a if a is not None else b)
    else:
        out = cv2.bitwise_and(ensure_gray(a), ensure_gray(b))
    ctx.set_out(node, 0, out)
    return out


def _cpp_or_gate(node: VisionNode, ctx: CppEmitContext) -> None:
    av, bv = ctx.in_var(node, 0), ctx.in_var(node, 1)
    outs = ctx.out_vars(node)
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::bitwise_or(ensure_gray({av}), ensure_gray({bv}), {outs[0]});")


@register_node(
    op="or_gate",
    category="Logic",
    label="OR Gate",
    inputs=[("A", "mask"), ("B", "mask")],
    outputs=[("Out", "mask")],
    default_params={},
    params_spec={},
    cpp_emit_fn=_cpp_or_gate,
)
def eval_or_gate(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    a = ctx.get_in(node, 0)
    b = ctx.get_in(node, 1)
    if a is None and b is None:
        return None
    if a is None or b is None:
        out = ensure_gray(a if a is not None else b)
    else:
        out = cv2.bitwise_or(ensure_gray(a), ensure_gray(b))
    ctx.set_out(node, 0, out)
    return out


def _cpp_not_gate(node: VisionNode, ctx: CppEmitContext) -> None:
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::bitwise_not(ensure_gray({iv}), {outs[0]});")


@register_node(
    op="not_gate",
    category="Logic",
    label="NOT Gate",
    inputs=[("In", "mask")],
    outputs=[("Out", "mask")],
    default_params={},
    params_spec={},
    cpp_emit_fn=_cpp_not_gate,
)
def eval_not_gate(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    a = ctx.get_in(node, 0)
    if a is None:
        return None
    out = cv2.bitwise_not(ensure_gray(a))
    ctx.set_out(node, 0, out)
    return out


def _cpp_fill_holes(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    ctx.lines.append(f"    cv::Mat m_{nid} = ensure_gray({iv});")
    ctx.lines.append(f"    cv::Mat pad_{nid}; cv::copyMakeBorder(m_{nid}, pad_{nid}, 1, 1, 1, 1, cv::BORDER_CONSTANT, cv::Scalar(0));")
    ctx.lines.append(f"    cv::floodFill(pad_{nid}, cv::Point(0, 0), cv::Scalar(255));")
    ctx.lines.append(f"    cv::Mat ff_inv_{nid}; cv::bitwise_not(pad_{nid}(cv::Rect(1, 1, m_{nid}.cols, m_{nid}.rows)), ff_inv_{nid});")
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::bitwise_or(m_{nid}, ff_inv_{nid}, {outs[0]});")


@register_node(
    op="fill_holes",
    category="Morphology",
    label="Fill Holes",
    inputs=[("Mask", "mask")],
    outputs=[("Mask", "mask")],
    default_params={},
    params_spec={},
    cpp_emit_fn=_cpp_fill_holes,
)
def eval_fill_holes(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    mask = ctx.get_in(node, 0)
    if mask is None:
        return None
    m = ensure_gray(mask)
    h_m, w_m = m.shape
    padded = np.zeros((h_m + 2, w_m + 2), np.uint8)
    padded[1:-1, 1:-1] = m
    ff = np.zeros((h_m + 4, w_m + 4), np.uint8)
    flood = padded.copy()
    cv2.floodFill(flood, ff, (0, 0), 255)
    out = m | cv2.bitwise_not(flood[1:-1, 1:-1])
    ctx.set_out(node, 0, out)
    return out


def _cpp_blob_filter(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    min_a = int(node.params.get("min_area", 80))
    max_a = int(node.params.get("max_area", 60000))
    ctx.lines.extend([
        f"    cv::Mat bm_{nid} = ensure_gray({iv}), labels_{nid}, stats_{nid}, cent_{nid};",
        f"    int n_lbl_{nid} = cv::connectedComponentsWithStats(bm_{nid}, labels_{nid}, stats_{nid}, cent_{nid}, 8);",
        f"    cv::Mat {outs[0]} = cv::Mat::zeros(bm_{nid}.size(), CV_8UC1);",
        f"    for (int li = 1; li < n_lbl_{nid}; ++li) {{",
        f"        int area = stats_{nid}.at<int>(li, cv::CC_STAT_AREA);",
        f"        if (area >= {min_a} && area <= {max_a}) {outs[0]}.setTo(255, labels_{nid} == li);",
        f"    }}",
    ])


@register_node(
    op="blob_filter",
    category="Morphology",
    label="Blob Size Filter",
    inputs=[("Mask", "mask")],
    outputs=[("Mask", "mask")],
    default_params={"min_area": 80, "max_area": 60000},
    params_spec={
        "min_area": int_param(5, 5000, 1),
        "max_area": int_param(200, 150000, 1),
    },
    cpp_emit_fn=_cpp_blob_filter,
)
def eval_blob_filter(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    mask = ctx.get_in(node, 0)
    if mask is None:
        return None
    m = ensure_gray(mask)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_a = int(node.params.get("min_area", 80))
    max_a = int(node.params.get("max_area", 60000))
    areas = stats[1:, cv2.CC_STAT_AREA]
    valid = (areas >= min_a) & (areas <= max_a)
    lut = np.zeros(n_lbl, dtype=np.uint8)
    lut[1:][valid] = 255
    kept_b = int(np.count_nonzero(valid))
    out = lut[labels]
    node.last_info = f"B={kept_b}"
    ctx.set_out(node, 0, out)
    return out


def _cpp_distance_transform(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    dtype = "cv::DIST_L2" if int(node.params.get("metric", 0)) == 0 else "cv::DIST_L1"
    ctx.lines.append(f"    cv::Mat dt_{nid}, dtn_{nid}, {outs[0]};")
    ctx.lines.append(f"    cv::distanceTransform(ensure_gray({iv}), dt_{nid}, {dtype}, 5);")
    ctx.lines.append(f"    cv::normalize(dt_{nid}, dtn_{nid}, 0, 255, cv::NORM_MINMAX); dtn_{nid}.convertTo({outs[0]}, CV_8U);")


@register_node(
    op="distance_transform",
    category="Edges",
    label="Distance Transform",
    inputs=[("Mask", "mask")],
    outputs=[("Out", "image")],
    default_params={"metric": 0},
    params_spec={
        "metric": enum_param(['L2', 'L1']),
    },
    cpp_emit_fn=_cpp_distance_transform,
)
def eval_distance_transform(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    mask = ctx.get_in(node, 0)
    if mask is None:
        return None
    m = ensure_gray(mask)
    dist_type = cv2.DIST_L2 if int(node.params.get("metric", 0)) == 0 else cv2.DIST_L1
    dt = cv2.distanceTransform(m, dist_type, 5)
    out = cv2.normalize(dt, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    ctx.set_out(node, 0, out)
    return out
