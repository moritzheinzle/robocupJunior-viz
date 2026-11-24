"""Lens undistortion vision node (fisheye Kannala-Brandt and pinhole models)."""

from __future__ import annotations


import cv2
import numpy as np

from ..registry import enum_param, float_param
from ..graph_geometry import UndistortTransform
from ..registry import CppEmitContext, EvalContext, VisionNode, register_node


def _focal_norm(cal: object, aspect: float) -> tuple[float, float]:
    """Focal length / width and / height; falls back to the simulated lens model when uncalibrated."""
    from ...render.fisheye_rig import FisheyeParams

    params = cal if isinstance(cal, FisheyeParams) else FisheyeParams(
        **{k: getattr(cal, k) for k in FisheyeParams.__dataclass_fields__ if hasattr(cal, k)}
    )
    return params.focal_norm(aspect)


def _cpp_undistort(node: VisionNode, ctx: CppEmitContext) -> None:
    nid = node.id
    iv = ctx.in_var(node, 0)
    outs = ctx.out_vars(node)
    p = node.params
    cal = ctx.graph.active_calib
    k1 = float(getattr(cal, "k1", -0.042))
    k2 = float(getattr(cal, "k2", 0.012))
    k3 = float(getattr(cal, "k3", -0.004))
    k4 = float(getattr(cal, "k4", 0.001))
    cx_n = float(getattr(cal, "cx_norm", 0.5))
    cy_n = float(getattr(cal, "cy_norm", 0.5))
    fx_n, fy_n = _focal_norm(cal, 4.0 / 3.0)
    bal = max(0.0, min(1.0, float(p.get("balance", 0.5))))
    fsc = max(0.3, min(2.0, float(p.get("fov_scale", 1.0))))
    mod = int(p.get("model", 0))

    ctx.member_decls.extend([
        f"    cv::Mat map1_{nid}_, map2_{nid}_;",
        f"    cv::Size map_sz_{nid}_{{0, 0}};",
    ])
    ctx.lines.extend([
        f"    if (map_sz_{nid}_ != {iv}.size()) {{",
        f"        int uw = {iv}.cols, uh = {iv}.rows;",
        f"        double fx_px = {fx_n:.6f} * uw;",
        f"        double fy_px = {fy_n:.6f} * uh;",
        f"        cv::Mat K_{nid} = (cv::Mat_<double>(3, 3) << fx_px, 0.0, {cx_n:.6f} * uw, 0.0, fy_px, {cy_n:.6f} * uh, 0.0, 0.0, 1.0);",
        f"        cv::Mat D_{nid} = (cv::Mat_<double>(4, 1) << {k1:.8f}, {k2:.8f}, {k3:.8f}, {k4:.8f});",
        f"        cv::Mat new_K_{nid};",
    ])
    if mod == 0:
        ctx.lines.extend([
            f"        cv::fisheye::estimateNewCameraMatrixForUndistortRectify(K_{nid}, D_{nid}, {iv}.size(), cv::Mat::eye(3, 3, CV_64F), new_K_{nid}, {bal:.3f}, {iv}.size(), {fsc:.3f});",
            f"        cv::fisheye::initUndistortRectifyMap(K_{nid}, D_{nid}, cv::Mat::eye(3, 3, CV_64F), new_K_{nid}, {iv}.size(), CV_16SC2, map1_{nid}_, map2_{nid}_);",
        ])
    else:
        ctx.lines.extend([
            f"        new_K_{nid} = cv::getOptimalNewCameraMatrix(K_{nid}, D_{nid}, {iv}.size(), {bal:.3f}, {iv}.size());",
            f"        cv::initUndistortRectifyMap(K_{nid}, D_{nid}, cv::Mat(), new_K_{nid}, {iv}.size(), CV_16SC2, map1_{nid}_, map2_{nid}_);",
        ])
    ctx.lines.extend([
        f"        map_sz_{nid}_ = {iv}.size();",
        "    }",
        f"    cv::Mat {outs[0]}; cv::remap({iv}, {outs[0]}, map1_{nid}_, map2_{nid}_, cv::INTER_LINEAR, cv::BORDER_CONSTANT);",
    ])


@register_node(
    op="undistort",
    category="Enhance",
    label="Undistort (Calib)",
    inputs=[("In", "image")],
    outputs=[("Out", "image")],
    default_params={"balance": 0.5, "fov_scale": 1.0, "model": 0},
    params_spec={
        "balance": float_param(0.0, 1.0, 0.01),
        "fov_scale": float_param(0.3, 2.0, 0.01),
        "model": enum_param(['Fisheye (KB)', 'Pinhole']),
    },
    cpp_emit_fn=_cpp_undistort,
)
def eval_undistort(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img_in = ctx.get_in(node, 0)
    if img_in is None:
        return None
    p = node.params
    h, w = img_in.shape[:2]
    cal = ctx.graph.active_calib
    fov_deg = float(getattr(cal, "fov_deg", 160.0))
    k1 = float(getattr(cal, "k1", -0.042))
    k2 = float(getattr(cal, "k2", 0.012))
    k3 = float(getattr(cal, "k3", -0.004))
    k4 = float(getattr(cal, "k4", 0.001))
    cx_n = float(getattr(cal, "cx_norm", 0.5))
    cy_n = float(getattr(cal, "cy_norm", 0.5))
    asp = float(getattr(cal, "aspect_ratio", 1.0))
    fx_n, fy_n = _focal_norm(cal, w / max(float(h), 1.0))
    bal = max(0.0, min(1.0, float(p.get("balance", 0.5))))
    fsc = max(0.3, min(2.0, float(p.get("fov_scale", 1.0))))
    mod = int(p.get("model", 0))
    ckey = (
        w, h, round(fov_deg, 3), round(k1, 6), round(k2, 6), round(k3, 6), round(k4, 6),
        round(cx_n, 4), round(cy_n, 4), round(asp, 4), round(fx_n, 5), round(fy_n, 5),
        round(bal, 3), round(fsc, 3), mod,
    )
    maps = ctx.graph._undistort_cache.get(ckey)
    if maps is not None:
        ctx.graph._undistort_cache.move_to_end(ckey)
    else:
        fx_px, fy_px = fx_n * w, fy_n * h
        k_mat = np.array(
            [[fx_px, 0.0, cx_n * w], [0.0, fy_px, cy_n * h], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        d_vec = np.array([k1, k2, k3, k4], dtype=np.float64)
        if mod == 0:
            new_k = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                k_mat, d_vec, (w, h), np.eye(3), balance=bal, fov_scale=fsc
            )
            if not np.isfinite(new_k).all() or new_k[0, 0] < 10.0 or new_k[0, 0] > w * 10.0:
                new_k = k_mat.copy()
                new_k[0, 0] /= fsc
                new_k[1, 1] /= fsc
            m1, m2 = cv2.fisheye.initUndistortRectifyMap(
                k_mat, d_vec, np.eye(3), new_k, (w, h), cv2.CV_16SC2
            )
        else:
            new_k, _ = cv2.getOptimalNewCameraMatrix(k_mat, d_vec, (w, h), bal, (w, h))
            if not np.isfinite(new_k).all() or new_k[0, 0] < 10.0:
                new_k = k_mat.copy()
            m1, m2 = cv2.initUndistortRectifyMap(k_mat, d_vec, None, new_k, (w, h), cv2.CV_16SC2)
        maps = (m1, m2, UndistortTransform(k_mat, d_vec, new_k, mod == 0))
        while len(ctx.graph._undistort_cache) >= 8:
            ctx.graph._undistort_cache.popitem(last=False)
        ctx.graph._undistort_cache[ckey] = maps
    ctx.graph.last_undistort[node.id] = maps[2]
    out = cv2.remap(img_in, maps[0], maps[1], interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    node.last_info = f"FOV={fov_deg:.0f}"
    ctx.set_out(node, 0, out)
    return out
