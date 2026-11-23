"""Victim mapping from geometry and decoy-aware scoring (#166). No GL."""

from __future__ import annotations

import numpy as np

from rcj_sim.core.maze_evaluator import _score_victims, expected_victims, is_decoy_victim
from rcj_sim.core.maze_schema import VictimSpec
from rcj_sim.core.victim_mapper import pixel_to_cam_ray
from rcj_sim.render.fisheye_rig import FisheyeParams, project_world_point_fisheye


def test_pixel_ray_inverts_the_fisheye_projection() -> None:
    p = FisheyeParams()
    w, h = 640, 480
    rot = np.eye(3, dtype=np.float32)
    for pt in ([0.3, 0.1, 1.0], [-0.8, -0.4, 0.6], [1.5, 0.3, 0.5]):
        wp = np.array(pt, dtype=np.float32)
        uv = project_world_point_fisheye(wp, np.zeros(3, dtype=np.float32), rot, p, w, h)
        assert uv is not None
        ray = pixel_to_cam_ray(uv[0], uv[1], w, h, p)
        assert ray is not None
        assert np.allclose(ray, wp / np.linalg.norm(wp), atol=2e-3)


def _v(sub: str, along: float = 0.0, rings: list[str] | None = None, typ: str = "smiley") -> VictimSpec:
    kw = {"rings": rings} if rings else {}
    return VictimSpec(id=sub, col=1, row=0, wall_side="north", type=typ, subtype=sub, offset_xy=(along, 0.0), **kw)  # type: ignore[arg-type]


def test_decoys_are_not_expected() -> None:
    real, fake = _v("happy"), _v("fake_x_eyes")
    bad_ring = _v("fake", rings=["#1976d2"] * 5, typ="cognitive")
    assert not is_decoy_victim(real)
    assert is_decoy_victim(fake) and is_decoy_victim(bad_ring)
    assert expected_victims([real, fake, bad_ring]) == [real]


def test_decoy_reported_is_false_positive_and_ignored_decoy_counts_nothing() -> None:
    gts = [_v("happy", -0.05), _v("fake_x_eyes", 0.05)]
    s = 0.28
    rec = {"col": 1, "row": 0, "wall_side": "north", "label": "happy", "sub_label": "", "conf": 0.9}
    real_x = 1.5 * s - 0.05
    tp, fp, fn, _, _, m = _score_victims(gts, [{**rec, "along": real_x}], maze=_Maze(s))
    assert (tp, fp, fn) == (1, 0, 0)
    assert [x["status"] for x in m] == ["MATCH", "IGNORED"]
    # a second record on the decoy's position is a false positive; the real target keeps its own record
    tp, fp, fn, _, _, m = _score_victims(gts, [{**rec, "along": real_x}, {**rec, "along": 1.5 * s + 0.05}], maze=_Maze(s))
    assert (tp, fp, fn) == (1, 1, 0)
    assert [x["status"] for x in m] == ["MATCH", "FALSE_POS"]


class _Maze:
    def __init__(self, s: float) -> None:
        self.settings = type("S", (), {"tile_size_m": s})()
