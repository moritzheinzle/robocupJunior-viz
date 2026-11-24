"""Cognitive ring decoding at small sizes and the eval's ring scoring (issue #146)."""

from __future__ import annotations

import itertools

import cv2
import numpy as np
import pytest

from rcj_sim.core.maze_schema import VictimSpec
from rcj_sim.render.textures import generate_victim_pbr
from rcj_sim.vision.cpp_export import export_graph_to_cpp
from rcj_sim.vision.graph import VisionGraph
from rcj_sim.vision.registry import NODE_REGISTRY

COLOURS = {"K": "#212121", "R": "#d32f2f", "Y": "#fbc02d", "G": "#388e3c", "B": "#1976d2"}
SCORE = {"K": -2, "R": -1, "Y": 0, "G": 1, "B": 2}


def _graph(**params: object) -> tuple[VisionGraph, object]:
    g = VisionGraph()
    src = g.add_node("source", (0, 0))
    cog = g.add_node("cognitive_rings", (180, 0))
    out = g.add_node("output", (360, 0))
    cog.params["only_when_cognitive"] = False
    cog.params.update(params)
    g.add_link(src.outputs[0].id, cog.inputs[0].id)
    g.add_link(cog.outputs[0].id, out.inputs[0].id)
    return g, cog


def _target(seq: str, size: int, subtype: str = "harmed") -> np.ndarray:
    v = VictimSpec(
        id="t", col=0, row=0, wall_side="north", type="cognitive", subtype=subtype, rings=[COLOURS[c] for c in seq]
    )
    big = cv2.cvtColor(generate_victim_pbr(v, size=256).albedo, cv2.COLOR_RGBA2BGR)
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)


def test_new_params_default_to_the_legacy_sampler() -> None:
    spec = NODE_REGISTRY["cognitive_rings"]
    assert spec.default_params["ring_model"] == 0
    assert spec.params_spec["ring_model"]["type"] == "enum"
    assert spec.params_spec["ring_count"]["type"] == "int"


@pytest.mark.parametrize(("size", "min_ok"), [(64, 1.0), (40, 1.0), (28, 0.98)])
def test_equal_rings_decode_every_sampled_combination_at_small_size(size: int, min_ok: float) -> None:
    """Targets are 20-40 px in the sim; adjacent equal rings (GGRYY) and thin rings must still decode.

    At 28 px a ring is 2.5 px wide and the innermost one is sampled from ~1 px, so a rare blue/green centre is lost.
    """
    combos = ["".join(c) for c in itertools.product("KRYGB", repeat=5)]
    picked = [combos[i] for i in np.random.default_rng(146).choice(len(combos), 150, replace=False)]
    picked += ["KRYBG", "GGRYY", "YBRKG", "YBBRK", "BBBBB", "KKKKK"]  # the #146 reads and the degenerate ends
    g, cog = _graph(ring_model=1)
    bad = []
    for seq in picked:
        g.evaluate(_target(seq, size))
        if not cog.last_info.endswith(f"[{seq}]"):
            bad.append((seq, cog.last_info))
    assert len(bad) <= (1.0 - min_ok) * len(picked), bad[:5]


def test_equal_rings_report_the_sub_state_of_the_decoded_sum() -> None:
    g, cog = _graph(ring_model=1)
    g.evaluate(_target("YBRKG", 32))  # 0 + 2 - 1 - 2 + 1 = 0, the unharmed target of #146
    assert "UNHARMED (0)" in cog.last_info and "[YBRKG]" in cog.last_info


def test_cpp_emit_equal_rings_samples_fixed_radii_and_legacy_emit_is_unchanged() -> None:
    def emit(**params: object) -> str:
        g = VisionGraph()
        src = g.add_node("source", (0, 0))
        cnt = g.add_node("find_contours", (100, 0))
        cog = g.add_node("cognitive_rings", (200, 0))
        cog.params.update(params)
        g.add_link(src.outputs[0].id, cnt.inputs[0].id)
        g.add_link(src.outputs[0].id, cog.inputs[0].id)
        g.add_link(cnt.outputs[0].id, cog.inputs[1].id)
        return export_graph_to_cpp(g)

    fixed = emit(ring_model=1, ring_count=5)
    assert "std::vector<std::vector<char>> rv_" in fixed
    assert "cv::medianBlur(hsv_" in fixed  # the Python sampler reads a 3x3 median of the HSV image
    assert "(1.0f - (k + 0.5f) / 5.0f" in fixed  # ring k centre at t = 1 - (k + 0.5) / n
    assert "seq_votes" not in fixed
    assert fixed.count("{") == fixed.count("}")
    assert "(1.0f - (k + 0.5f) / 4.0f" in emit(ring_model=1, ring_count=4)

    legacy = emit()
    assert "seq_votes" in legacy and "rv_" not in legacy and "medianBlur(hsv_" not in legacy
    assert legacy == emit(ring_model=0, ring_count=5)  # ring_count is ignored by the edge sampler


def _blank_ring(img: np.ndarray, k: int, n: int = 5) -> np.ndarray:
    """Paint ring ``k`` of an ``n``-ring target the card's white, as if that ring were unreadable."""
    size = img.shape[0]
    r_out = size * 0.44 * (1.0 - k / n)
    r_in = size * 0.44 * (1.0 - (k + 1) / n)
    yy, xx = np.mgrid[0:size, 0:size]
    d = np.hypot(xx + 0.5 - size / 2, yy + 0.5 - size / 2)
    out = img.copy()
    out[(d <= r_out) & (d > r_in)] = 245
    return out


@pytest.mark.parametrize("ring", [0, 2, 4])
def test_equal_rings_report_a_missing_ring_as_partial_not_as_a_shorter_code(ring: int) -> None:
    g, cog = _graph(ring_model=1)
    g.evaluate(_target("YBRKG", 64))
    assert "UNHARMED (0)" in cog.last_info  # sanity: the intact target decodes
    g.evaluate(_blank_ring(_target("YBRKG", 64), ring))
    assert cog.last_info == "? [partial]"
    from rcj_sim.core.maze_evaluator import graph_detection

    det, sub = graph_detection(g)
    assert det is None and sub == "? [partial]"  # no label, no fallback cognitive detection


def test_cpp_emit_equal_rings_requires_votes_on_every_ring_and_legacy_emit_ignores_it() -> None:
    def emit(**params: object) -> str:
        g = VisionGraph()
        src = g.add_node("source", (0, 0))
        cnt = g.add_node("find_contours", (100, 0))
        cog = g.add_node("cognitive_rings", (200, 0))
        cog.params.update(params)
        g.add_link(src.outputs[0].id, cnt.inputs[0].id)
        g.add_link(src.outputs[0].id, cog.inputs[0].id)
        g.add_link(cnt.outputs[0].id, cog.inputs[1].id)
        return export_graph_to_cpp(g)

    fixed = emit(ring_model=1)
    assert "votes.size()) < 4) partial_" in fixed  # ceil(0.25 * 16 rays)
    assert '"? [partial]"' in fixed and "if (votes.empty()) continue;" not in fixed
    assert "mid_lo_" in fixed and "0.44f" in fixed and "0.56f" in fixed
    legacy = emit(ring_model=0)
    assert "partial_" not in legacy and "? [partial]" not in legacy


@pytest.mark.parametrize("size", [64, 40, 28])
@pytest.mark.parametrize("seq", ["YBRK", "BYKK", "BBGY", "RRBY"])
def test_equal_rings_reject_4ring_decoys_as_partial(size: int, seq: str) -> None:
    """4-ring decoys have a colour edge at t=0.50 (inside 5-ring #2) and must not decode as 5-ring codes (#168)."""
    g, cog = _graph(ring_model=1)
    g.evaluate(_target(seq, size, subtype="fake_4ring"))
    assert cog.last_info == "? [partial]"
    from rcj_sim.core.maze_evaluator import graph_detection

    det, sub = graph_detection(g)
    assert det is None and sub == "? [partial]"
