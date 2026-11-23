"""The real lens calibration must be applicable, and a reboot that drops SSH is not a failure."""

from __future__ import annotations

from pathlib import Path

from rcj_sim.render.fisheye_rig import FisheyeParams
from rcj_sim.server.arena_apply import lens_from_params
from rcj_sim.server.robot_power import went_down_during_command

REAL_CALIB = Path(__file__).resolve().parents[1] / "assets" / "fisheye_calib.json"


def test_committed_real_calibration_fits_the_lens_settings() -> None:
    params = FisheyeParams()
    params.load_calibration_json(REAL_CALIB)
    lens = lens_from_params(params)
    assert 93.0 < lens.fov_deg < 94.0


def test_session_closed_by_robot_counts_as_going_down() -> None:
    assert went_down_during_command(255, "Connection to robobert closed by remote host.")


def test_login_and_network_failures_stay_failures() -> None:
    assert not went_down_during_command(255, "Connection closed by 10.0.0.5 port 22")
    assert not went_down_during_command(255, "ssh: connect to host robobert port 22: Connection refused")
    assert not went_down_during_command(1, "sudo: a password is required")
