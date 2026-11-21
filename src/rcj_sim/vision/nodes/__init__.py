"""Auto-register all built-in vision nodes and build dynamic NODE_CATALOG."""

from __future__ import annotations

# Import every node module so @register_node populates NODE_REGISTRY
from . import (  # noqa: F401
    cognitive,
    color,
    contours,
    io,
    morphology,
    onnx_node,
    preprocess,
    roi,
    threshold,
    undistort,
)
from ..registry import NODE_REGISTRY, build_node_catalog, build_node_catalog_map

NODE_CATALOG = build_node_catalog()
NODE_CATALOG_MAP = build_node_catalog_map()

__all__ = ["NODE_CATALOG", "NODE_CATALOG_MAP", "NODE_REGISTRY"]
