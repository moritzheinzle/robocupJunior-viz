from __future__ import annotations

import numpy as np

from rcj_sim.render import overlay_geometry as og


def test_ribbons_flat_and_camera_facing() -> None:
    p0, p1 = np.array([[0, 0, 0.0]]), np.array([[1, 0, 0.0]])
    flat = og.ribbons(p0, p1, 0.1, (1, 0, 0, 1), (1, 0, 0, 0.5))
    assert flat.shape == (6, og.VERT_FLOATS)
    assert np.allclose(np.abs(flat[:, 2]), 0.05)  # offset along z, lies in the floor plane
    assert set(flat[:, 7]) == {1.0, -1.0}
    assert flat[:, 6].min() == 0.5 and flat[:, 6].max() == 1.0  # alpha gradient along the length
    cam = np.array([0.5, 0.0, 2.0], dtype=np.float32)
    face = og.ribbons(p0, p1, 0.1, (1, 0, 0, 1), (1, 0, 0, 1), cam)
    assert np.allclose(face[:, 2], 0.0) and np.allclose(np.abs(face[:, 1]), 0.05)  # widened towards the camera


def test_screen_width_scales_with_distance() -> None:
    cam = np.zeros(3, dtype=np.float32)
    near = og.screen_width(cam, np.array([0, 0, 1.0]), 4.0, 960)
    far = og.screen_width(cam, np.array([0, 0, 2.0]), 4.0, 960)
    assert abs(far - 2 * near) < 1e-6


def test_dashes_cover_segment_and_end_on_dash() -> None:
    s, e = og.dashes(np.array([[0, 0, 0.0]]), np.array([[0.3, 0, 0.0]]), 0.03, 0.02)
    assert len(s) == len(e) >= 5
    assert np.isclose(s[0][0], 0.0) and np.isclose(e[-1][0], 0.3)
    assert np.all(e[:, 0] > s[:, 0]) and np.all(s[1:, 0] > e[:-1, 0])  # gaps between dashes


def test_polyline_fades_towards_head() -> None:
    pts = np.array([[i * 0.05, 0, 0] for i in range(6)], dtype=np.float32)
    v = og.polyline(pts, 0.01, (0, 0, 1, 0.0), (0, 0, 1, 0.8))
    assert v.shape[0] == 5 * 6
    assert v[0, 6] == 0.0 and np.isclose(v[-1, 6], 0.8)
    assert og.polyline(pts[:1], 0.01, (0, 0, 0, 0), (0, 0, 0, 1)).shape[0] == 0


def test_edge_key_is_shared_between_neighbours() -> None:
    assert og.edge_key(2, 3, "east") == og.edge_key(3, 3, "west")
    assert og.edge_key(2, 3, "south") == og.edge_key(2, 4, "north")
    a, b = og.edge_endpoints(("v", 3, 3), 0.3, 0.0)
    assert np.allclose(a, [0.9, 0, 0.9]) and np.allclose(b, [0.9, 0, 1.2])


def test_classify_walls_matches_eval_classes() -> None:
    discovered = {(0, 0, 0): {"north", "east"}}
    truth = {
        (0, 0, 0): {"north": True, "east": False, "south": True, "west": False},
        (1, 0, 0): {"north": False, "east": False, "south": False, "west": False},
    }
    c = og.classify_walls(discovered, truth, {(0, 0, 0), (1, 0, 0)})
    assert c[("h", 0, 0, 0)] == "mapped"  # found and real
    assert c[("v", 1, 0, 0)] == "false"  # found, not real
    assert c[("h", 0, 1, 0)] == "missed"  # real, not found, tile visited
    assert ("v", 0, 0, 0) not in c  # no wall there at all
    assert og.classify_walls({}, truth) == {}  # unvisited tiles report nothing


def test_concat_handles_all_empty_parts() -> None:
    assert og.concat([]).shape == (0, og.VERT_FLOATS)
    assert og.concat([og.empty(), og.empty()]).shape == (0, og.VERT_FLOATS)
    tri = og.ribbons(np.array([[0, 0, 0.0]]), np.array([[1, 0, 0.0]]), 0.1, (1, 0, 0, 1), (1, 0, 0, 1))
    joined = og.concat([og.empty(), tri, og.empty()])
    assert joined.shape == tri.shape
    assert np.array_equal(joined, tri)
