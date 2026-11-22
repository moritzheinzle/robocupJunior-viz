"""Graph document validation and spec-checked param patches (chunk E1), including the legacy ``min_circ`` override."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from rcj_sim.vision.cpp_export import export_graph_to_cpp
from rcj_sim.vision.graph import VisionGraph, load_vision_graph
from rcj_sim.vision.graph_edit import (
    GraphError,
    ParamError,
    apply_param_patch,
    effective_params,
    validate_graph_dict,
)
from rcj_sim.vision.nodes import NODE_REGISTRY
from rcj_sim.vision.presets import VISION_PRESETS, build_default_smiley_graph, build_preset_graph
from rcj_sim.vision.registry import EvalContext

PIPELINES = Path(__file__).resolve().parents[1] / "assets" / "vision_pipelines"


def _node(g: VisionGraph, op: str):
    return next(n for n in g.nodes.values() if n.op == op)


def test_roundtrip_and_cycle_rejected() -> None:
    g = build_default_smiley_graph()
    assert validate_graph_dict(g.to_dict()).to_dict() == g.to_dict()
    d = copy.deepcopy(g.to_dict())
    # feed adaptive_thresh (downstream of clahe -> blur) back into clahe
    first = next(n for n in d["nodes"] if n["op"] == "clahe")
    last = next(n for n in d["nodes"] if n["op"] == "adaptive_thresh")
    d["links"] = [lk for lk in d["links"] if lk["dst_pin"] != first["inputs"][0]["id"]]
    d["links"].append(
        {"id": 99999, "src_node": last["id"], "src_pin": last["outputs"][0]["id"], "dst_node": first["id"],
         "dst_pin": first["inputs"][0]["id"]}
    )
    with pytest.raises(GraphError, match="cycle"):
        validate_graph_dict(d)


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda d: d["nodes"].append(copy.deepcopy(d["nodes"][0])), "duplicate node id"),
        (lambda d: d["links"].__setitem__(0, {**d["links"][0], "src_node": 9999}), "not an output"),
        (lambda d: d["nodes"][1].__setitem__("op", "no_such_op"), "unknown op"),
        (lambda d: d["links"].append(copy.deepcopy(d["links"][0]) | {"id": 424242}), "already has a link"),
        (lambda d: d.pop("nodes"), "nodes"),
    ],
)
def test_structural_errors(mutate, needle: str) -> None:
    d = build_default_smiley_graph().to_dict()
    mutate(d)
    with pytest.raises(GraphError, match=needle):
        validate_graph_dict(d)


def test_spec_params_validated_on_edit_only() -> None:
    g = build_default_smiley_graph()
    d = copy.deepcopy(g.to_dict())
    blur = next(n for n in d["nodes"] if n["op"] == "blur")
    key = next(k for k, s in NODE_REGISTRY["blur"].params_spec.items() if s["type"] == "int")
    sp = NODE_REGISTRY["blur"].params_spec[key]
    blur["params"][key] = sp["max"] + 1000
    with pytest.raises(GraphError, match=key):
        validate_graph_dict(d, g)
    # the same value, already present in the graph being replaced (legacy), is accepted unchanged
    g.nodes[blur["id"]].params[key] = sp["max"] + 1000
    assert validate_graph_dict(d, g).nodes[blur["id"]].params[key] == sp["max"] + 1000
    # a lenient load never checks values
    assert validate_graph_dict(d, None, check_params=False).nodes[blur["id"]].params[key] == sp["max"] + 1000


def test_unspecced_params_roundtrip_unchanged() -> None:
    g = build_preset_graph(VISION_PRESETS.index("Gray+HSV-Sat ROI -> CNN -> Cognitive"))
    ell = _node(g, "ellipse_filter")
    assert ell.params["min_circ"] == 0.42 and "min_circ" not in NODE_REGISTRY["ellipse_filter"].params_spec
    g2 = validate_graph_dict(g.to_dict(), g)
    assert g2.to_dict() == g.to_dict()
    assert export_graph_to_cpp(g2) == export_graph_to_cpp(g)


@pytest.mark.parametrize("p", sorted(PIPELINES.glob("*.json")), ids=lambda p: p.name)
def test_saved_pipelines_load_and_roundtrip(p: Path) -> None:
    g = load_vision_graph(p)
    g2 = validate_graph_dict(json.loads(p.read_text()), None, check_params=False)
    assert g2.to_dict() == g.to_dict()
    assert validate_graph_dict(g.to_dict(), g).to_dict() == g.to_dict()  # saving back untouched never fails


@pytest.mark.parametrize(
    "key, value",
    [("min_circularity", "x"), ("min_circularity", 7.0), ("min_circularity", True), ("min_circ", 0.5), ("nope", 1)],
)
def test_patch_rejects_bad_values(key: str, value: object) -> None:
    g = build_default_smiley_graph()
    ell = _node(g, "ellipse_filter")
    before = dict(ell.params)
    with pytest.raises(ParamError):
        apply_param_patch(g, ell.id, key, value)
    assert ell.params == before


def test_patch_int_odd_enum_bool() -> None:
    g = build_default_smiley_graph()
    ath = _node(g, "adaptive_thresh")
    odd_key = next(k for k, s in NODE_REGISTRY["adaptive_thresh"].params_spec.items() if s.get("odd"))
    with pytest.raises(ParamError, match="odd"):
        apply_param_patch(g, ath.id, odd_key, 8)
    assert apply_param_patch(g, ath.id, odd_key, 9.0)["value"] == 9 and ath.params[odd_key] == 9
    with pytest.raises(ParamError):
        apply_param_patch(g, ath.id, "method", 99)  # enum
    with pytest.raises(ParamError):
        apply_param_patch(g, ath.id, "invert", 1)  # bool is not an int
    with pytest.raises(GraphError, match="no node"):
        apply_param_patch(g, 12345, "invert", True)


def _ellipse_kept(node, contours) -> int:
    g = VisionGraph()
    ctx = EvalContext(
        graph=g, src_bgr=np.zeros((100, 100, 3), np.uint8),
        pin_values={1: contours, 2: np.zeros((100, 100, 3), np.uint8)},
        in_map={node.inputs[0].id: 1, node.inputs[1].id: 2},
    )
    NODE_REGISTRY["ellipse_filter"].eval_fn(node, ctx)
    return len(ctx.pin_values[node.outputs[1].id])


def _blob() -> list[np.ndarray]:
    m = np.zeros((100, 100), np.uint8)
    cv2.circle(m, (50, 50), 25, 255, -1)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    circ = 4 * math.pi * cv2.contourArea(c) / cv2.arcLength(c, True) ** 2
    assert 0.5 < circ < 0.99
    return [c]


def test_min_circularity_edit_takes_effect_over_legacy_min_circ() -> None:
    g = build_preset_graph(VISION_PRESETS.index("Gray+HSV-Sat ROI -> CNN -> Cognitive"))
    ell = _node(g, "ellipse_filter")
    ell.params["min_area"] = 20
    assert ell.params["min_circ"] == 0.42 and ell.params["min_circularity"] == 0.45
    cs = _blob()
    # untouched: the legacy key governs, the inspector must show it (display overlay), C++ agrees with eval
    assert effective_params(ell) == {"min_circularity": 0.42}
    assert _ellipse_kept(ell, cs) == 1
    assert "circ < 0.420" in export_graph_to_cpp(g)

    out = apply_param_patch(g, ell.id, "min_circularity", 0.99)
    assert out["dropped"] == ["min_circ"] and "min_circ" not in ell.params
    assert effective_params(ell) == {}
    assert _ellipse_kept(ell, cs) == 0  # the visible control now really filters
    assert "circ < 0.990" in export_graph_to_cpp(g)
    # other legacy keys are untouched
    assert ell.params["min_inner_contrast"] == 0.0


def test_patch_without_legacy_key_and_other_nodes_unchanged() -> None:
    g = build_default_smiley_graph()
    ell = _node(g, "ellipse_filter")
    assert apply_param_patch(g, ell.id, "min_circularity", 0.6)["dropped"] == []
    assert ell.params["min_circularity"] == 0.6
