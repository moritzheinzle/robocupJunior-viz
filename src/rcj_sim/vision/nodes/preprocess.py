"""Preprocessing vision nodes: CLAHE, blur, sharpen, normalize, gamma, hist_eq, invert."""

from __future__ import annotations

import cv2
import numpy as np

from ..registry import bool_param, enum_param, float_param, int_param, str_param
from ..registry import CppEmitContext, EvalContext, VisionNode, register_node


def _cpp_clahe(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    clip = max(0.1, float(node.params.get("clip_limit", 2.5)))
    grid = max(2, int(node.params.get("tile_grid", 8)))
    ctx.member_decls.append(f"    cv::Ptr<cv::CLAHE> clahe_{nid}_;")
    ctx.ctor_inits.append(f"        clahe_{nid}_ = cv::createCLAHE({clip:.2f}, cv::Size({grid}, {grid}));")
    ctx.lines.append(f"    cv::Mat {outs[0]};")
    ctx.lines.append(f"    if ({iv}.channels() == 1) {{ clahe_{nid}_->apply({iv}, {outs[0]}); }}")
    ctx.lines.append(
        f"    else {{ cv::Mat lab_{nid}; cv::cvtColor({iv}, lab_{nid}, cv::COLOR_BGR2Lab); "
        f"std::vector<cv::Mat> lc_{nid}; cv::split(lab_{nid}, lc_{nid}); "
        f"clahe_{nid}_->apply(lc_{nid}[0], lc_{nid}[0]); cv::merge(lc_{nid}, lab_{nid}); "
        f"cv::cvtColor(lab_{nid}, {outs[0]}, cv::COLOR_Lab2BGR); }}"
    )


@register_node(
    op="clahe",
    category="Preprocess",
    label="CLAHE",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"clip_limit": 2.5, "tile_grid": 8},
    params_spec={
        "clip_limit": float_param(0.5, 12.0, 0.1),
        "tile_grid": int_param(2, 24, 1),
    },
    cpp_emit_fn=_cpp_clahe,
)
def eval_clahe(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    clip = max(0.1, float(node.params.get("clip_limit", 2.5)))
    grid = max(2, int(node.params.get("tile_grid", 8)))
    clahe = ctx.graph.get_clahe(clip, grid)
    if img.ndim == 2:
        out = clahe.apply(img)
    else:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    ctx.set_out(node, 0, out)
    return out


def _cpp_blur(node: VisionNode, ctx: CppEmitContext) -> None:
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    k = max(1, int(node.params.get("ksize", 5)) | 1)
    sig = float(node.params.get("sigma", 1.2))
    m = int(node.params.get("method", 0))
    if m == 1:
        ctx.lines.append(f"    cv::Mat {outs[0]}; cv::medianBlur({iv}, {outs[0]}, {k});")
    elif m == 2:
        bsig = max(1.0, sig * 25.0)
        ctx.lines.append(f"    cv::Mat {outs[0]}; cv::bilateralFilter({iv}, {outs[0]}, {k}, {bsig:.1f}, {bsig:.1f});")
    else:
        ctx.lines.append(f"    cv::Mat {outs[0]}; cv::GaussianBlur({iv}, {outs[0]}, cv::Size({k}, {k}), {sig:.2f});")


@register_node(
    op="blur",
    category="Preprocess",
    label="Blur",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"method": 0, "ksize": 5, "sigma": 1.2},  # 0=Gaussian, 1=Median, 2=Bilateral
    params_spec={
        "method": enum_param(['Gaussian', 'Median', 'Bilateral']),
        "ksize": int_param(1, 21, 2, odd=True),
        "sigma": float_param(0.1, 6.0, 0.1),
    },
    cpp_emit_fn=_cpp_blur,
)
def eval_blur(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    k = max(1, int(node.params.get("ksize", 5)) | 1)
    method = int(node.params.get("method", 0))
    if method == 1:
        out = cv2.medianBlur(img, k)
    elif method == 2:
        sig = max(1.0, float(node.params.get("sigma", 1.2)) * 25.0)
        out = cv2.bilateralFilter(img, k, sig, sig)
    else:
        sig = float(node.params.get("sigma", 1.2))
        out = cv2.GaussianBlur(img, (k, k), sig)
    ctx.set_out(node, 0, out)
    return out


def _cpp_sharpen(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    r = max(3, int(node.params.get("radius", 3)) | 1)
    amt = float(node.params.get("amount", 1.2))
    ctx.lines.append(f"    cv::Mat bl_{nid}, {outs[0]}; cv::GaussianBlur({iv}, bl_{nid}, cv::Size({r}, {r}), 0);")
    ctx.lines.append(f"    cv::addWeighted({iv}, {1.0 + amt:.2f}, bl_{nid}, {-amt:.2f}, 0.0, {outs[0]});")


@register_node(
    op="sharpen",
    category="Preprocess",
    label="Sharpen",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"amount": 1.2, "radius": 3},
    params_spec={
        "amount": float_param(0.1, 4.0, 0.01),
        "radius": int_param(3, 15, 2, odd=True),
    },
    cpp_emit_fn=_cpp_sharpen,
)
def eval_sharpen(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    k = max(3, int(node.params.get("radius", 3)) | 1)
    amt = float(node.params.get("amount", 1.2))
    blurred = cv2.GaussianBlur(img, (k, k), 0)
    out = cv2.addWeighted(img, 1.0 + amt, blurred, -amt, 0)
    ctx.set_out(node, 0, out)
    return out


def _cpp_normalize(node: VisionNode, ctx: CppEmitContext) -> None:
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    if bool(node.params.get("minmax", True)):
        ctx.lines.append(f"    cv::Mat {outs[0]}; cv::normalize({iv}, {outs[0]}, 0, 255, cv::NORM_MINMAX);")
    else:
        alpha = float(node.params.get("alpha", 1.2))
        beta = float(node.params.get("beta", 0.0))
        ctx.lines.append(f"    cv::Mat {outs[0]}; cv::convertScaleAbs({iv}, {outs[0]}, {alpha:.3f}, {beta:.3f});")


@register_node(
    op="normalize",
    category="Preprocess",
    label="Contrast Stretch",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"alpha": 1.2, "beta": 0.0, "minmax": True},
    params_spec={
        "minmax": bool_param(),
        "alpha": float_param(0.2, 4.0, 0.01, visible_if={'param': 'minmax', 'in': [False]}),
        "beta": float_param(-100.0, 100.0, 1.0, visible_if={'param': 'minmax', 'in': [False]}),
    },
    cpp_emit_fn=_cpp_normalize,
)
def eval_normalize(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    if bool(node.params.get("minmax", True)):
        out = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    else:
        out = cv2.convertScaleAbs(
            img,
            alpha=float(node.params.get("alpha", 1.2)),
            beta=float(node.params.get("beta", 0.0)),
        )
    ctx.set_out(node, 0, out)
    return out


def _cpp_gamma(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    gam = max(0.1, float(node.params.get("gamma", 1.0)))
    gain = max(0.1, float(node.params.get("gain", 1.0)))
    ctx.member_decls.append(f"    cv::Mat lut_{nid}_;")
    ctx.ctor_inits.extend([
        f"        lut_{nid}_ = cv::Mat(1, 256, CV_8U);",
        f"        for (int i = 0; i < 256; ++i) lut_{nid}_.at<uchar>(i) = cv::saturate_cast<uchar>(std::pow(i / 255.0, {1.0 / gam:.4f}) * 255.0 * {gain:.3f});",
    ])
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::LUT({iv}, lut_{nid}_, {outs[0]});")


@register_node(
    op="gamma",
    category="Preprocess",
    label="Gamma / Exposure",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"gamma": 1.0, "gain": 1.0},
    params_spec={
        "gamma": float_param(0.2, 3.0, 0.01),
        "gain": float_param(0.3, 2.5, 0.01),
    },
    cpp_emit_fn=_cpp_gamma,
)
def eval_gamma(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    gam = max(0.1, float(node.params.get("gamma", 1.0)))
    gain = max(0.1, float(node.params.get("gain", 1.0)))
    lut = ctx.graph.get_gamma_lut(gam, gain)
    out = cv2.LUT(img, lut)
    ctx.set_out(node, 0, out)
    return out


def _cpp_hist_eq(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    mode = int(node.params.get("mode", 0))
    if mode == 0:
        ctx.lines.append(f"    cv::Mat {outs[0]};")
        ctx.lines.append(f"    if ({iv}.channels() == 1) {{ cv::equalizeHist({iv}, {outs[0]}); }}")
        ctx.lines.append(
            f"    else {{ cv::Mat lab_{nid}; cv::cvtColor({iv}, lab_{nid}, cv::COLOR_BGR2Lab); "
            f"std::vector<cv::Mat> lc_{nid}; cv::split(lab_{nid}, lc_{nid}); "
            f"cv::equalizeHist(lc_{nid}[0], lc_{nid}[0]); cv::merge(lc_{nid}, lab_{nid}); "
            f"cv::cvtColor(lab_{nid}, {outs[0]}, cv::COLOR_Lab2BGR); }}"
        )
    else:
        ctx.lines.append(f"    cv::Mat {outs[0]}; cv::equalizeHist(ensure_gray({iv}), {outs[0]});")


@register_node(
    op="hist_eq",
    category="Preprocess",
    label="Hist Equalize",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"mode": 0},  # 0=LAB L, 1=Gray
    params_spec={
        "mode": enum_param(['LAB L', 'Gray']),
    },
    cpp_emit_fn=_cpp_hist_eq,
)
def eval_hist_eq(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    if img.ndim == 2:
        out = cv2.equalizeHist(img)
    elif int(node.params.get("mode", 0)) == 0:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        out = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    ctx.set_out(node, 0, out)
    return out


def _cpp_invert(node: VisionNode, ctx: CppEmitContext) -> None:
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    ctx.lines.append(f"    cv::Mat {outs[0]}; cv::bitwise_not({iv}, {outs[0]});")


@register_node(
    op="invert",
    category="Preprocess",
    label="Invert",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={},
    params_spec={},
    cpp_emit_fn=_cpp_invert,
)
def eval_invert(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    out = cv2.bitwise_not(img)
    ctx.set_out(node, 0, out)
    return out
