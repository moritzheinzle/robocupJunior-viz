"""Thresholding and color-range segmentation nodes."""

from __future__ import annotations

import cv2
import numpy as np

from ..registry import bool_param, enum_param, float_param, int_param, str_param
from ..registry import CppEmitContext, EvalContext, VisionNode, ensure_bgr, ensure_gray, register_node


def _cpp_threshold(node: VisionNode, ctx: CppEmitContext) -> None:
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    th = int(node.params.get("thresh", 120))
    flags = (
        "cv::THRESH_BINARY",
        "cv::THRESH_BINARY_INV",
        "cv::THRESH_BINARY | cv::THRESH_OTSU",
        "cv::THRESH_BINARY_INV | cv::THRESH_OTSU",
        "cv::THRESH_BINARY | cv::THRESH_TRIANGLE",
        "cv::THRESH_BINARY_INV | cv::THRESH_TRIANGLE",
    )[int(node.params.get("mode", 3)) % 6]
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::threshold(ensure_gray({iv}), {outs[0]}, {th}, 255, {flags});")


@register_node(
    op="threshold",
    category="Threshold",
    label="Threshold / Otsu",
    inputs=[("In", "image")],
    outputs=[("Mask", "mask")],
    default_params={"mode": 3, "thresh": 120},
    params_spec={
        "mode": enum_param(['Binary', 'Bin Inv', 'Otsu', 'Otsu Inv', 'Triangle', 'Tri Inv']),
        "thresh": int_param(0, 255, 1, visible_if={'param': 'mode', 'in': [0, 1]}),
    },
    cpp_emit_fn=_cpp_threshold,
)
def eval_threshold(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    gray = ensure_gray(img)
    mode = int(node.params.get("mode", 3))
    th = int(node.params.get("thresh", 120))
    flags = (
        cv2.THRESH_BINARY,
        cv2.THRESH_BINARY_INV,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
        cv2.THRESH_BINARY | cv2.THRESH_TRIANGLE,
        cv2.THRESH_BINARY_INV | cv2.THRESH_TRIANGLE,
    )[mode % 6]
    val, out = cv2.threshold(gray, th, 255, flags)
    node.last_info = f"T={int(val)}"
    ctx.set_out(node, 0, out)
    return out


def _cpp_adaptive_thresh(node: VisionNode, ctx: CppEmitContext) -> None:
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    meth = "cv::ADAPTIVE_THRESH_GAUSSIAN_C" if int(node.params.get("method", 1)) == 1 else "cv::ADAPTIVE_THRESH_MEAN_C"
    b = max(3, int(node.params.get("block_size", 21)) | 1)
    c = int(node.params.get("c_val", 6))
    tt = "cv::THRESH_BINARY_INV" if bool(node.params.get("invert", True)) else "cv::THRESH_BINARY"
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::adaptiveThreshold(ensure_gray({iv}), {outs[0]}, 255, {meth}, {tt}, {b}, {c});")


@register_node(
    op="adaptive_thresh",
    category="Threshold",
    label="Adaptive Thresh",
    inputs=[("In", "image")],
    outputs=[("Mask", "mask")],
    default_params={"method": 1, "block_size": 21, "c_val": 6, "invert": True},
    params_spec={
        "method": enum_param(['Mean', 'Gaussian']),
        "block_size": int_param(3, 75, 2, odd=True),
        "c_val": int_param(-25, 35, 1),
        "invert": bool_param(),
    },
    cpp_emit_fn=_cpp_adaptive_thresh,
)
def eval_adaptive_thresh(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    gray = ensure_gray(img)
    method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if int(node.params.get("method", 1)) == 1 else cv2.ADAPTIVE_THRESH_MEAN_C
    bsize = max(3, int(node.params.get("block_size", 21)) | 1)
    cval = int(node.params.get("c_val", 6))
    ttype = cv2.THRESH_BINARY_INV if bool(node.params.get("invert", True)) else cv2.THRESH_BINARY
    out = cv2.adaptiveThreshold(gray, 255, method, ttype, bsize, cval)
    ctx.set_out(node, 0, out)
    return out


def _cpp_hsv_range(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    p = node.params
    ctx.lines.append(f"    cv::Mat hsv_{nid}, {outs[0]}; cv::cvtColor(ensure_bgr({iv}), hsv_{nid}, cv::COLOR_BGR2HSV);")
    ctx.lines.append(
        f"    cv::inRange(hsv_{nid}, "
        f"cv::Scalar({int(p.get('h_min', 0))}, {int(p.get('s_min', 0))}, {int(p.get('v_min', 0))}), "
        f"cv::Scalar({int(p.get('h_max', 179))}, {int(p.get('s_max', 255))}, {int(p.get('v_max', 255))}), {outs[0]});"
    )
    if bool(p.get("invert", False)):
        ctx.lines.append(f"    cv::bitwise_not({outs[0]}, {outs[0]});")


@register_node(
    op="hsv_range",
    category="Threshold",
    label="HSV Range",
    inputs=[("In", "image")],
    outputs=[("Mask", "mask")],
    default_params={"h_min": 0, "h_max": 179, "s_min": 0, "s_max": 255, "v_min": 0, "v_max": 255, "invert": False},
    params_spec={
        "h_min": int_param(0, 179, 1),
        "h_max": int_param(0, 179, 1),
        "s_min": int_param(0, 255, 1),
        "s_max": int_param(0, 255, 1),
        "v_min": int_param(0, 255, 1),
        "v_max": int_param(0, 255, 1),
        "invert": bool_param(),
    },
    cpp_emit_fn=_cpp_hsv_range,
)
def eval_hsv_range(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    p = node.params
    hsv = cv2.cvtColor(ensure_bgr(img), cv2.COLOR_BGR2HSV)
    lo = np.array([int(p.get("h_min", 0)), int(p.get("s_min", 0)), int(p.get("v_min", 0))], dtype=np.uint8)
    hi = np.array([int(p.get("h_max", 179)), int(p.get("s_max", 255)), int(p.get("v_max", 255))], dtype=np.uint8)
    out = cv2.inRange(hsv, lo, hi)
    if bool(p.get("invert", False)):
        out = cv2.bitwise_not(out)
    ctx.set_out(node, 0, out)
    return out


def _cpp_lab_range(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    p = node.params
    ctx.lines.append(f"    cv::Mat lab_{nid}, {outs[0]}; cv::cvtColor(ensure_bgr({iv}), lab_{nid}, cv::COLOR_BGR2Lab);")
    ctx.lines.append(
        f"    cv::inRange(lab_{nid}, "
        f"cv::Scalar({int(p.get('l_min', 0))}, {int(p.get('a_min', 0))}, {int(p.get('b_min', 0))}), "
        f"cv::Scalar({int(p.get('l_max', 255))}, {int(p.get('a_max', 255))}, {int(p.get('b_max', 255))}), {outs[0]});"
    )
    if bool(p.get("invert", False)):
        ctx.lines.append(f"    cv::bitwise_not({outs[0]}, {outs[0]});")


@register_node(
    op="lab_range",
    category="Threshold",
    label="LAB Color Range",
    inputs=[("In", "image")],
    outputs=[("Mask", "mask")],
    default_params={"l_min": 0, "l_max": 255, "a_min": 0, "a_max": 255, "b_min": 0, "b_max": 255, "invert": False},
    params_spec={
        "l_min": int_param(0, 255, 1),
        "l_max": int_param(0, 255, 1),
        "a_min": int_param(0, 255, 1),
        "a_max": int_param(0, 255, 1),
        "b_min": int_param(0, 255, 1),
        "b_max": int_param(0, 255, 1),
        "invert": bool_param(),
    },
    cpp_emit_fn=_cpp_lab_range,
)
def eval_lab_range(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    p = node.params
    lab = cv2.cvtColor(ensure_bgr(img), cv2.COLOR_BGR2LAB)
    lo = np.array([int(p.get("l_min", 0)), int(p.get("a_min", 0)), int(p.get("b_min", 0))], dtype=np.uint8)
    hi = np.array([int(p.get("l_max", 255)), int(p.get("a_max", 255)), int(p.get("b_max", 255))], dtype=np.uint8)
    out = cv2.inRange(lab, lo, hi)
    if bool(p.get("invert", False)):
        out = cv2.bitwise_not(out)
    ctx.set_out(node, 0, out)
    return out
