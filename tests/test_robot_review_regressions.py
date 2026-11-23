"""Old settings files keep their other values; SSH errors never read as a running streamer."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from rcj_sim.hardware.streamer import StreamerOptions, refresh_streamer, start_streamer
from rcj_sim.server.settings import load_settings

SSH_ERROR = "Connection closed by 10.0.0.5 port 22"


def _ssh(stdout: str = "", returncode: int = 0, stderr: str = ""):
    def run(_target: str, _cmd: str, *, timeout: float = 0.0) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], returncode, stdout, stderr)

    return run


def test_old_invalid_connection_value_keeps_other_settings(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"robot": {"connection": {"host": "pi@robobert", "vision_dir": "~/my dir", "vision_port": 9001}, "calib_board": {"cols": 11}}}),
        encoding="utf-8",
    )
    s = load_settings(path)
    assert s.robot.connection.host == ""
    assert s.robot.connection.vision_dir == "~/rcj-vision"
    assert s.robot.connection.vision_port == 9001
    assert s.robot.calib_board.cols == 11
    assert path.exists() and not path.with_name("settings.json.bak").exists()


def test_start_ssh_error_with_a_port_number_is_not_running() -> None:
    r = start_streamer("pi", "", "~/rcj-vision", StreamerOptions(), ssh=_ssh(returncode=255, stderr=SSH_ERROR))
    assert r.ok is False and r.running is False and "port 22" in r.message


def test_start_reports_pids_from_pidof() -> None:
    assert start_streamer("pi", "", "~/rcj-vision", StreamerOptions(), ssh=_ssh("1234 5678\n")).running is True


def test_refresh_ssh_failure_is_unknown_not_stopped() -> None:
    r = refresh_streamer("pi", "", "~/rcj-vision", ssh=_ssh(returncode=255, stderr=SSH_ERROR))
    assert r.ok is False and r.running is None and "port 22" in r.message


def test_refresh_reads_pid_and_not_running() -> None:
    assert refresh_streamer("pi", "", "~/d", ssh=_ssh("42\n--- LOG ---\nstarted on port 8090\n")).running is True
    assert refresh_streamer("pi", "", "~/d", ssh=_ssh("__NOT_RUNNING__\n--- LOG ---\nport 8090\n")).running is False
