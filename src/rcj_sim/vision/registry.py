"""Vision node plugin registry, core dataclasses, and image channel helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import cv2
import numpy as np

if TYPE_CHECKING:
    from .graph import VisionGraph


@dataclass
class PinDef:
    id: int
    name: str
    kind: str  # "in" | "out"
    pin_type: str  # "image" | "mask" | "contours" | "text"


@dataclass
class VisionNode:
    id: int
    op: str
    title: str
    pos: list[float]  # [x, y]
    params: dict[str, Any] = field(default_factory=dict)
    inputs: list[PinDef] = field(default_factory=list)
    outputs: list[PinDef] = field(default_factory=list)
    bypass: bool = False
    last_ms: float = 0.0
    last_info: str = ""


@dataclass
class VisionLink:
    id: int
    src_node: int
    src_pin: int
    dst_node: int
    dst_pin: int


def ensure_bgr(img: np.ndarray) -> np.ndarray:
    """Ensure an image is 3-channel BGR uint8."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def ensure_gray(img: np.ndarray) -> np.ndarray:
    """Ensure an image is single-channel grayscale uint8."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# Backward-compatible private aliases
_ensure_bgr = ensure_bgr
_ensure_gray = ensure_gray


@dataclass
class EvalContext:
    """Runtime evaluation context passed to each node's eval function."""

    graph: VisionGraph
    src_bgr: np.ndarray
    pin_values: dict[int, Any]
    in_map: dict[int, int]
    collect_roi_crops: bool = True

    def get_in(self, node: VisionNode, idx: int) -> Any:
        if idx >= len(node.inputs):
            return None
        sp = self.in_map.get(node.inputs[idx].id)
        return self.pin_values.get(sp) if sp is not None else None

    def set_out(self, node: VisionNode, idx: int, value: Any) -> None:
        if idx < len(node.outputs):
            self.pin_values[node.outputs[idx].id] = value


@dataclass
class CppEmitContext:
    """Code generation context passed to each node's C++ emitter."""

    graph: VisionGraph
    in_map: dict[int, int]
    lines: list[str] = field(default_factory=list)
    member_decls: list[str] = field(default_factory=list)
    ctor_inits: list[str] = field(default_factory=list)
    final_var: str = "src_bgr"

    def in_var(self, node: VisionNode, idx: int, default: str = "src_bgr") -> str:
        if idx >= len(node.inputs):
            return default
        sp = self.in_map.get(node.inputs[idx].id)
        return f"v_{sp}" if sp is not None else default

    def out_vars(self, node: VisionNode) -> list[str]:
        return [f"v_{o.id}" for o in node.outputs]


EvalFn = Callable[[VisionNode, EvalContext], np.ndarray | None]
CppEmitFn = Callable[[VisionNode, CppEmitContext], None]


ParamSpec = dict[str, Any]


def int_param(min: int, max: int, step: int = 1, *, label: str | None = None,
              odd: bool = False, visible_if: dict[str, Any] | None = None) -> ParamSpec:
    """Integer slider spec. ``odd`` marks kernel sizes that must be odd."""
    return _mk("int", min, max, step, label, odd, visible_if)


def float_param(min: float, max: float, step: float = 0.01, *, label: str | None = None,
                visible_if: dict[str, Any] | None = None) -> ParamSpec:
    """Float slider spec."""
    return _mk("float", min, max, step, label, False, visible_if)


def bool_param(*, label: str | None = None, visible_if: dict[str, Any] | None = None) -> ParamSpec:
    """Checkbox spec."""
    return _mk("bool", None, None, None, label, False, visible_if)


def str_param(*, label: str | None = None, visible_if: dict[str, Any] | None = None) -> ParamSpec:
    """Free text spec (e.g. file path)."""
    return _mk("str", None, None, None, label, False, visible_if)


def enum_param(labels: list[str], values: list[Any] | None = None, *, label: str | None = None,
               visible_if: dict[str, Any] | None = None) -> ParamSpec:
    """Enum spec. ``values`` defaults to the indices 0..n-1 (int-coded enums)."""
    vals = list(range(len(labels))) if values is None else list(values)
    out = _mk("enum", None, None, None, label, False, visible_if)
    out["options"] = [{"value": v, "label": lb} for v, lb in zip(vals, labels)]
    return out


def _mk(kind, lo, hi, step, label, odd, visible_if) -> ParamSpec:
    out: ParamSpec = {"type": kind}
    if lo is not None:
        out.update(min=lo, max=hi, step=step)
    if odd:
        out["odd"] = True
    if label:
        out["label"] = label
    if visible_if:
        # {"param": name, "in": [values]}: widget only shown while that param has one of the values
        out["visible_if"] = visible_if
    return out


def validate_params_spec(op: str, default_params: dict[str, Any], params_spec: dict[str, ParamSpec]) -> list[str]:
    """Return a list of problems between default_params and params_spec (empty when consistent)."""
    errs: list[str] = []
    for k in default_params:
        if k not in params_spec:
            errs.append(f"{op}.{k}: missing spec")
    for k, sp in params_spec.items():
        if k not in default_params:
            errs.append(f"{op}.{k}: spec without default")
            continue
        v, t = default_params[k], sp.get("type")
        if t == "bool":
            ok = isinstance(v, bool)
        elif t == "int":
            ok = isinstance(v, int) and not isinstance(v, bool) and sp["min"] <= v <= sp["max"]
        elif t == "float":
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and sp["min"] <= v <= sp["max"]
        elif t == "enum":
            ok = v in [o["value"] for o in sp.get("options", [])]
        elif t == "str":
            ok = isinstance(v, str)
        else:
            ok = False
        if not ok:
            errs.append(f"{op}.{k}: default {v!r} invalid for spec {sp}")
        vi = sp.get("visible_if")
        if vi and vi.get("param") not in default_params:
            errs.append(f"{op}.{k}: visible_if refers to unknown param")
    return errs


@dataclass
class NodeSpec:
    """Metadata and execution/export hooks for a registered VisionGraph node."""

    op: str
    category: str
    label: str
    inputs: list[tuple[str, str]]
    outputs: list[tuple[str, str]]
    default_params: dict[str, Any]
    eval_fn: EvalFn
    cpp_emit_fn: CppEmitFn | None = None
    params_spec: dict[str, ParamSpec] = field(default_factory=dict)

    def as_catalog_tuple(
        self,
    ) -> tuple[str, str, str, list[tuple[str, str]], list[tuple[str, str]], dict[str, Any]]:
        return (
            self.category,
            self.op,
            self.label,
            list(self.inputs),
            list(self.outputs),
            dict(self.default_params),
        )


NODE_REGISTRY: dict[str, NodeSpec] = {}
_NODE_ORDER: list[str] = []


def register_node(
    op: str,
    category: str,
    label: str,
    inputs: list[tuple[str, str]],
    outputs: list[tuple[str, str]],
    default_params: dict[str, Any] | None = None,
    cpp_emit_fn: CppEmitFn | None = None,
    params_spec: dict[str, ParamSpec] | None = None,
) -> Callable[[EvalFn], EvalFn]:
    """Decorator to register a vision node implementation in NODE_REGISTRY."""

    def _decorator(fn: EvalFn) -> EvalFn:
        spec = NodeSpec(
            op=op,
            category=category,
            label=label,
            inputs=list(inputs),
            outputs=list(outputs),
            default_params=dict(default_params or {}),
            eval_fn=fn,
            cpp_emit_fn=cpp_emit_fn,
            params_spec=dict(params_spec or {}),
        )
        if op not in NODE_REGISTRY:
            _NODE_ORDER.append(op)
        NODE_REGISTRY[op] = spec
        return fn

    return _decorator


def build_node_catalog() -> list[
    tuple[str, str, str, list[tuple[str, str]], list[tuple[str, str]], dict[str, Any]]
]:
    """Build the legacy NODE_CATALOG list dynamically from NODE_REGISTRY."""
    return [NODE_REGISTRY[op].as_catalog_tuple() for op in _NODE_ORDER if op in NODE_REGISTRY]


def build_node_catalog_map() -> dict[
    str, tuple[str, str, str, list[tuple[str, str]], list[tuple[str, str]], dict[str, Any]]
]:
    """Build the legacy NODE_CATALOG_MAP dict dynamically from NODE_REGISTRY."""
    return {op: NODE_REGISTRY[op].as_catalog_tuple() for op in _NODE_ORDER if op in NODE_REGISTRY}
