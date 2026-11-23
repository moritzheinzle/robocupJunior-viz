"""hardware/calibration.py (pure) and hardware/calib_set.py: synthetic boards with known intrinsics, failure modes."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from synth_boards import make_set

from rcj_sim.hardware.calib_set import CalibSet, SetMismatch
from rcj_sim.hardware.calibration import (
    Board,
    CalibCancelled,
    CalibError,
    calibrate,
    validate_result_json,
)

BOARD = Board(9, 6, 25.0)


@pytest.fixture(scope="module")
def fisheye_set(tmp_path_factory):
    d = tmp_path_factory.mktemp("fisheye")
    k, dist = make_set(d, 14, model="fisheye")
    return d, k, dist


@pytest.fixture(scope="module")
def pinhole_set(tmp_path_factory):
    d = tmp_path_factory.mktemp("pinhole")
    k = np.array([[420.0, 0, 326.0], [0, 420.0, 236.0], [0, 0, 1]])
    dist = np.array([-0.1, 0.03, 0.001, -0.0008])
    make_set(d, 16, model="pinhole", k=k, d=dist, dist=0.45, spread=0.0)
    return d, k, dist


def test_fisheye_recovers_known_intrinsics(fisheye_set) -> None:
    d, k, _ = fisheye_set
    r = calibrate(d, BOARD, "fisheye")
    assert r.model == "fisheye" and r.image_size == (640, 480)
    assert r.used == r.total == 14 and r.rejected == {}
    assert r.rms_px < 1.0
    assert r.K[0][0] == pytest.approx(k[0, 0], rel=0.03) and r.K[1][1] == pytest.approx(k[1, 1], rel=0.03)
    assert abs(r.K[0][2] - k[0, 2]) < 4.0 and abs(r.K[1][2] - k[1, 2]) < 4.0
    assert len(r.D) == 4 and 60.0 <= r.fov_deg <= 200.0


def test_pinhole_recovers_known_intrinsics(pinhole_set) -> None:
    d, k, dist = pinhole_set
    r = calibrate(d, BOARD, "pinhole")
    assert r.model == "pinhole" and r.rms_px < 0.6
    assert r.K[0][0] == pytest.approx(k[0, 0], rel=0.02) and r.K[1][1] == pytest.approx(k[1, 1], rel=0.02)
    assert abs(r.K[0][2] - k[0, 2]) < 3.0 and abs(r.K[1][2] - k[1, 2]) < 3.0
    assert r.D[0] == pytest.approx(dist[0], abs=0.03)
    # pinhole FOV from the height, as the legacy desktop UI pinhole path did
    assert r.fov_deg == pytest.approx(np.degrees(2 * np.arctan(240 / r.K[1][1])), abs=1e-2)


def test_result_json_roundtrip_and_lens_loader(fisheye_set, tmp_path: Path) -> None:
    import json

    from rcj_sim.render.fisheye_rig import FisheyeParams

    r = calibrate(fisheye_set[0], BOARD, "fisheye")
    data = r.to_json()
    assert validate_result_json(json.loads(json.dumps(data))) is not None
    assert data["model"] == "fisheye" and data["checkerboard"] == {"cols": 9, "rows": 6, "square_size_m": 0.025}
    f = tmp_path / "c.json"
    f.write_text(json.dumps(data))
    p = FisheyeParams()
    p.load_calibration_json(f)  # the old loader reads the new file unchanged
    assert p.fov_deg == pytest.approx(data["fov_deg"]) and p.k1 == pytest.approx(r.D[0])
    assert p.fx_norm == pytest.approx(r.K[0][0] / 640)


def test_too_few_views_fails_clearly(fisheye_set, tmp_path: Path) -> None:
    for i in (0, 1):
        shutil.copy(fisheye_set[0] / f"board_{i:03d}.png", tmp_path / f"board_{i:03d}.png")
    cv2.imwrite(str(tmp_path / "board_002.png"), np.full((480, 640), 128, np.uint8))  # no board in it
    with pytest.raises(CalibError, match=r"only 2 of 3 images show the 9x6 board"):
        calibrate(tmp_path, BOARD, "fisheye")
    with pytest.raises(CalibError, match="need at least 3"):
        calibrate(tmp_path, BOARD, "pinhole")


def test_wrong_board_size_is_rejected_per_image(fisheye_set) -> None:
    with pytest.raises(CalibError, match="only 0 of 14 images show the 12x9 board"):
        calibrate(fisheye_set[0], Board(12, 9, 25.0), "fisheye")


def test_mixed_sizes_are_rejected(fisheye_set, tmp_path: Path) -> None:
    for i in range(4):
        shutil.copy(fisheye_set[0] / f"board_{i:03d}.png", tmp_path / f"board_{i:03d}.png")
    small = cv2.resize(cv2.imread(str(fisheye_set[0] / "board_004.png")), (320, 240))
    cv2.imwrite(str(tmp_path / "board_004.png"), small)
    with pytest.raises(CalibError, match=r"mixed image sizes: board_000.png is 640x480 but board_004.png is 320x240"):
        calibrate(tmp_path, BOARD, "fisheye")


def test_degenerate_views_fail_instead_of_returning_numbers(fisheye_set, tmp_path: Path) -> None:
    for model in ("fisheye", "pinhole"):
        d = tmp_path / model
        d.mkdir()
        for i in range(4):  # the same pose four times constrains nothing: duplicates are not counted as views
            shutil.copy(fisheye_set[0] / "board_000.png", d / f"board_{i:03d}.png")
        with pytest.raises(CalibError, match="only 1 of 4 images .* need at least 3 usable views"):
            calibrate(d, BOARD, model)


def test_rms_limit_and_unknown_model(fisheye_set) -> None:
    with pytest.raises(CalibError, match="above the 0.1 px limit"):
        calibrate(fisheye_set[0], BOARD, "fisheye", max_rms_px=0.1)
    with pytest.raises(CalibError, match="unknown model"):
        calibrate(fisheye_set[0], BOARD, "equirect")
    with pytest.raises(CalibError, match="no images"):
        calibrate(fisheye_set[0] / "missing_dir_files", BOARD, files=[])


def test_progress_cancel_and_explicit_files(fisheye_set) -> None:
    seen: list[tuple[int, int]] = []
    files = sorted(fisheye_set[0].glob("board_*.png"))[:8]
    r = calibrate(None, BOARD, "fisheye", files=files, on_progress=lambda i, n: seen.append((i, n)))
    assert r.total == 8 and seen[-1] == (8, 8) and len(seen) == 8
    calls = {"n": 0}

    def cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    with pytest.raises(CalibCancelled):
        calibrate(fisheye_set[0], BOARD, "fisheye", should_cancel=cancel)


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda d: d.update(model="pinhole2"), "no valid model"),
        (lambda d: d.update(K=[[0.0, 0, 320], [0, 0.0, 240], [0, 0, 1]]), "focal length"),
        (lambda d: d.update(K=[[200.0, 0, 900], [0, 200.0, 240], [0, 0, 1]]), "principal point"),
        (lambda d: d.update(rms_px=float("nan")), "non-finite"),
        (lambda d: d.update(D=[0.1]), "invalid image size, distortion or FOV"),
        (lambda d: d.pop("K"), "malformed"),
    ],
)
def test_validate_result_json_rejects_bad_results(fisheye_set, mutate, msg: str) -> None:
    data = calibrate(fisheye_set[0], BOARD, "fisheye").to_json()
    mutate(data)
    with pytest.raises(CalibError, match=msg):
        validate_result_json(data)
    with pytest.raises(CalibError):
        validate_result_json([1, 2])


# -- the captured set ------------------------------------------------------------------------------------------------


def test_calib_set_add_clear_and_mismatch(tmp_path: Path) -> None:
    s = CalibSet(tmp_path, 0)
    assert s.info().count == 0 and s.files() == []
    frame = np.zeros((120, 160, 3), np.uint8)
    p1, n1 = s.add(frame, BOARD)
    p2, n2 = s.add(frame, BOARD)
    assert (p1.name, n1, p2.name, n2) == ("board_000.png", 1, "board_001.png", 2)
    info = s.info()
    assert info.count == 2 and info.board == BOARD and info.image_size == (160, 120)
    with pytest.raises(SetMismatch, match="160x120 but this frame is 320x240"):
        s.add(np.zeros((240, 320, 3), np.uint8), BOARD)
    with pytest.raises(SetMismatch, match="9x6 board at 25 mm"):
        s.add(frame, Board(7, 5, 25.0))
    with pytest.raises(SetMismatch):
        s.check(Board(9, 6, 30.0))
    p2.unlink()
    assert s.add(frame, BOARD)[0].name == "board_001.png" and s.info().count == 2
    assert CalibSet(tmp_path, 1).info().count == 0  # cameras never share a set
    assert s.clear() == 2 and s.info() == CalibSet(tmp_path, 0).info() and not (s.dir / "set.json").exists()
    # after clearing a new board and size can start
    assert s.add(np.zeros((240, 320, 3), np.uint8), Board(7, 5, 30.0))[1] == 1


# -- the old legacy desktop UI paths still work and use the same implementation -----------------------------------------------------


def test_legacy_fisheye_function_matches_new_calibrate(fisheye_set) -> None:
    from rcj_sim.render.fisheye_rig import FisheyeParams, calibrate_fisheye_from_checkerboards

    p = FisheyeParams()
    res = calibrate_fisheye_from_checkerboards(fisheye_set[0], 9, 6, 0.025, p)
    new = calibrate(fisheye_set[0], BOARD, "fisheye", max_rms_px=None)
    assert res["used"] == new.used and res["rms"] == pytest.approx(new.rms_px)
    assert p.fx_norm * 640 == pytest.approx(new.K[0][0]) and p.k1 == pytest.approx(new.D[0])
    assert p.fov_deg == pytest.approx(new.fov_deg)


def test_legacy_hub_pinhole_path(pinhole_set, tmp_path: Path) -> None:
    import json
    import time

    from rcj_sim.render.fisheye_rig import FisheyeParams
    from rcj_sim.hardware.pi_calib_hub import PiCalibState, calibrate_and_apply_pi

    root = tmp_path / "root"
    shutil.copytree(pinhole_set[0], root / "assets" / "checkerboards" / "cam0")
    state = PiCalibState(host="127.0.0.1", model_idx=1, cols=9, rows=6, square_mm=25.0)
    out = tmp_path / "out" / "calib.json"
    p = FisheyeParams()
    calibrate_and_apply_pi(state, p, out, root_dir=root)
    end = time.time() + 20
    while time.time() < end and not state.status_msg.startswith(("Applied", "Calib err")):
        time.sleep(0.05)
    assert state.status_msg.startswith("Applied"), state.status_msg
    data = json.loads(out.read_text())
    assert data["image_size"] == [640, 480] and abs(data["K"][0][0] - 420) < 10 and state.last_rms < 0.6
    assert p.fov_deg == pytest.approx(data["fov_deg"], abs=1e-3)


REAL_BOARDS = Path(__file__).resolve().parents[1] / "assets" / "checkerboards" / "cam0"


@pytest.mark.skipif(not REAL_BOARDS.is_dir(), reason="no real checkerboard photos in assets/checkerboards")
def test_real_checkerboard_photos_calibrate() -> None:
    """The tracked 2592x1944 photos (10x7 inner corners): a plausible camera, not a perfect one (real optics, JPEG-ish noise)."""
    from rcj_sim.hardware.calibration import list_images

    files = list_images(REAL_BOARDS)[::6]  # a dozen views keeps this quick
    assert len(files) >= 8
    r = calibrate(None, Board(10, 7, 25.0), "fisheye", files=files)
    assert r.image_size == (2592, 1944) and r.used >= 8
    assert 900 < r.K[0][0] < 1700 and abs(r.K[0][0] - r.K[1][1]) < 0.05 * r.K[0][0]
    assert abs(r.K[0][2] - 1296) < 250 and abs(r.K[1][2] - 972) < 250
    assert r.rms_px < 6.0 and 60.0 <= r.fov_deg <= 200.0
    with pytest.raises(CalibError, match="show the 8x6 board"):
        calibrate(None, Board(8, 6, 25.0), "fisheye", files=files[:4])
