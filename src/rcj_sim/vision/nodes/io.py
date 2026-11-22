"""I/O vision nodes: source and output."""

from __future__ import annotations

import numpy as np

from ..registry import bool_param, enum_param, float_param, int_param, str_param
from ..registry import CppEmitContext, EvalContext, VisionNode, ensure_bgr, register_node


def _cpp_source(node: VisionNode, ctx: CppEmitContext) -> None:
    outs = ctx.out_vars(node)
    ctx.lines.append(f"    cv::Mat {outs[0]} = src_bgr.clone();")


@register_node(
    op="source",
    category="I/O",
    label="Source",
    inputs=[],
    outputs=[("Image", "image")],
    default_params={"source_mode": 0},
    params_spec={
        "source_mode": enum_param(['Victim View (3D Capture)', 'Live Dual Cams (Left & Right)', 'Live Left Cam', 'Live Right Cam', 'CM5 Cam Left', 'External Live Right Cam (API)', 'External Dual Cams (API)']),
    },
    cpp_emit_fn=_cpp_source,
)
def eval_source(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.src_bgr.copy()
    ctx.set_out(node, 0, img)
    return img


def _cpp_output(node: VisionNode, ctx: CppEmitContext) -> None:
    ctx.final_var = ctx.in_var(node, 0)
    ctx.lines.append(f"    // Output -> {ctx.final_var}")


@register_node(
    op="output",
    category="I/O",
    label="Output",
    inputs=[("Image", "image")],
    outputs=[],
    default_params={},
    params_spec={},
    cpp_emit_fn=_cpp_output,
)
def eval_output(node: VisionNode, ctx: EvalContext) -> np.ndarray | None:
    img = ctx.get_in(node, 0)
    if img is None:
        return None
    return ensure_bgr(img)
