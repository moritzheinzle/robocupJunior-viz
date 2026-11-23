"""RCJ Vision Pipeline package: node registry, graph engine, presets, GL interop, worker, and C++ export."""

from __future__ import annotations

from .cpp_export import deploy_vision_cpp_to_cm5, export_graph_to_cpp
from .gl_interop import apply_sensor_noise, read_gl_texture_bgr, upload_bgr_to_gl_texture
from .graph import VisionGraph, load_vision_graph, save_vision_graph
from .nodes import NODE_CATALOG, NODE_CATALOG_MAP, NODE_REGISTRY
from .presets import (
    VISION_PRESETS,
    _wire_modular_ellipse_roi,
    build_default_smiley_graph,
    build_preset_graph,
)
from .registry import (
    CppEmitContext,
    EvalContext,
    NodeSpec,
    PinDef,
    VisionLink,
    VisionNode,
    _ensure_bgr,
    _ensure_gray,
    ensure_bgr,
    ensure_gray,
    register_node,
)
from .worker import VisionResult, VisionWorker

__all__ = [
    "CppEmitContext",
    "EvalContext",
    "NODE_CATALOG",
    "NODE_CATALOG_MAP",
    "NODE_REGISTRY",
    "NodeSpec",
    "PinDef",
    "VISION_PRESETS",
    "VisionGraph",
    "VisionLink",
    "VisionNode",
    "VisionResult",
    "VisionWorker",
    "_ensure_bgr",
    "_ensure_gray",
    "_wire_modular_ellipse_roi",
    "apply_sensor_noise",
    "build_default_smiley_graph",
    "build_preset_graph",
    "deploy_vision_cpp_to_cm5",
    "ensure_bgr",
    "ensure_gray",
    "export_graph_to_cpp",
    "load_vision_graph",
    "read_gl_texture_bgr",
    "register_node",
    "save_vision_graph",
    "upload_bgr_to_gl_texture",
]
