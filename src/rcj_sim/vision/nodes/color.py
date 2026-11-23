"""Color-space conversion and channel extraction nodes."""

from __future__ import annotations

import cv2
import numpy as np

from ..registry import bool_param, enum_param, float_param, int_param, str_param
from ..registry import CppEmitContext, EvalContext, VisionNode, ensure_bgr, register_node


def _cpp_grayscale(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    m = int(node.params.get("mode", 0))
    if m == 1:
        ctx.lines.append(f"    cv::Mat tmp_{nid}; cv::cvtColor(ensure_bgr({iv}), tmp_{nid}, cv::COLOR_BGR2Lab);")
        ctx.lines.append(f"    std::vector<cv::Mat> ch_{nid}; cv::split(tmp_{nid}, ch_{nid}); cv::Mat {outs[0]} = ch_{nid}[0];")
    elif m in (2, 3):
        ch_i = 2 if m == 2 else 1
        ctx.lines.append(f"    cv::Mat tmp_{nid}; cv::cvtColor(ensure_bgr({iv}), tmp_{nid}, cv::COLOR_BGR2HSV);")
        ctx.lines.append(f"    std::vector<cv::Mat> ch_{nid}; cv::split(tmp_{nid}, ch_{nid}); cv::Mat {outs[0]} = ch_{nid}[{ch_i}];")
    elif m == 4:
        ctx.lines.append(f"    std::vector<cv::Mat> ch_{nid}; cv::split(ensure_bgr({iv}), ch_{nid});")
        ctx.lines.append(f"    cv::Mat {outs[0]}; cv::subtract(cv::max(cv::max(ch_{nid}[0], ch_{nid}[1]), ch_{nid}[2]), cv::min(cv::min(ch_{nid}[0], ch_{nid}[1]), ch_{nid}[2]), {outs[0]});")
    else:
        ctx.lines.append(f"    cv::Mat {outs[0]} = ensure_gray({iv});")


@register_node(
    op="grayscale",
    category="Color",
    label="Grayscale",
    inputs=[("In", "image")],
    outputs=[("Gray", "image")],
    default_params={"mode": 0},  # 0=BGR->Gray, 1=LAB L, 2=HSV V, 3=Sat, 4=Max-Min
    params_spec={
        "mode": enum_param(['BGR->Gray', 'LAB L', 'HSV V', 'HSV Sat', 'RGB Contrast']),
    },
    cpp_emit_fn=_cpp_grayscale,
)
def eval_grayscale(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    if img.ndim == 2:
        out = img
    else:
        m = int(node.params.get("mode", 0))
        if m == 1:
            out = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
        elif m == 2:
            out = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
        elif m == 3:
            out = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
        elif m == 4:
            b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
            out = cv2.subtract(cv2.max(cv2.max(b, g), r), cv2.min(cv2.min(b, g), r))
        else:
            out = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ctx.set_out(node, 0, out)
    return out


def _cpp_color_convert(node: VisionNode, ctx: CppEmitContext) -> None:
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    code = ["cv::COLOR_BGR2HSV", "cv::COLOR_BGR2Lab", "cv::COLOR_BGR2YCrCb"][int(node.params.get("space", 0)) % 3]
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::cvtColor(ensure_bgr({iv}), {outs[0]}, {code});")


@register_node(
    op="color_convert",
    category="Color",
    label="Color Convert",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"space": 0},  # 0=HSV, 1=LAB, 2=YCrCb
    params_spec={
        "space": enum_param(['HSV', 'LAB', 'YCrCb']),
    },
    cpp_emit_fn=_cpp_color_convert,
)
def eval_color_convert(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    bgr = ensure_bgr(img)
    sp = int(node.params.get("space", 0))
    code = (cv2.COLOR_BGR2HSV, cv2.COLOR_BGR2LAB, cv2.COLOR_BGR2YCrCb)[sp % 3]
    out = cv2.cvtColor(bgr, code)
    ctx.set_out(node, 0, out)
    return out


def _cpp_channel_split(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    ch = int(node.params.get("channel", 0))
    ctx.lines.append(f"    std::vector<cv::Mat> ch_{nid}; cv::split({iv}, ch_{nid});")
    ctx.lines.append(f"    cv::Mat {outs[0]} = ch_{nid}[std::min({ch}, static_cast<int>(ch_{nid}.size()) - 1)];")


@register_node(
    op="channel_split",
    category="Color",
    label="Channel Split",
    inputs=[("In", "image")],
    outputs=[("Ch", "image")],
    default_params={"channel": 0},
    params_spec={
        "channel": enum_param(['0 (B / H / L / Y)', '1 (G / S / A / Cr)', '2 (R / V / B / Cb)']),
    },
    cpp_emit_fn=_cpp_channel_split,
)
def eval_channel_split(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    ch = int(node.params.get("channel", 0))
    out = img if img.ndim == 2 else img[:, :, min(ch, img.shape[2] - 1)]
    ctx.set_out(node, 0, out)
    return out
