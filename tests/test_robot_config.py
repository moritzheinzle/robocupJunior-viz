"""Robot connection validation and the SSH streamer actions (fake transport: no real host is ever contacted)."""

from __future__ import annotations

import subprocess

import pytest

from rcj_sim.hardware.robot_config import (
    InvalidRobotConfig,
    remote_path,
    ssh_target,
    validate_host,
    validate_remote_dir,
)
from rcj_sim.hardware.streamer import (
    StreamerOptions,
    build_start_command,
    refresh_streamer,
    start_streamer,
    stop_streamer,
)
from rcj_sim.server.settings import AppSettings, SettingsError, SettingsStore

BAD_HOSTS = ["-oProxyCommand=x", "a b", "a;rm -rf /", "a$(id)", "a`id`", "a\nb", "a|b", "a&b", "host:22", "x" * 300, "-"]


def test_default_settings_have_no_host() -> None:
    s = AppSettings()
    assert s.robot.connection.host == ""  # nothing can connect until a host is configured explicitly


@pytest.mark.parametrize("host", ["robobert", "192.168.1.20", "pi-4.local", "127.0.0.1", "a_b", ""])
def test_valid_hosts(host: str) -> None:
    assert validate_host(host) == host


@pytest.mark.parametrize("host", BAD_HOSTS)
def test_invalid_hosts_rejected(host: str) -> None:
    with pytest.raises(InvalidRobotConfig):
        validate_host(host)
    store = SettingsStore(None)
    with pytest.raises(SettingsError):
        store.apply_patch({"robot": {"connection": {"host": host}}})
    assert store.get().robot.connection.host == ""


def test_ssh_target_and_dirs() -> None:
    assert ssh_target("pi", "mo") == "mo@pi"
    with pytest.raises(InvalidRobotConfig):
        ssh_target("")
    with pytest.raises(InvalidRobotConfig):
        ssh_target("pi", "-oBad")
    with pytest.raises(InvalidRobotConfig):
        validate_remote_dir("~/x; rm -rf /")
    store = SettingsStore(None)
    with pytest.raises(SettingsError):
        store.apply_patch({"robot": {"connection": {"vision_dir": "$(id)"}}})
    assert remote_path("~/rcj-vision") == '"$HOME"/rcj-vision'
    assert remote_path("/opt/x") == "/opt/x"


class FakeSsh:
    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "") -> None:
        self.calls: list[tuple[str, str, float]] = []
        self.res = subprocess.CompletedProcess([], returncode, stdout, stderr)

    def __call__(self, target: str, cmd: str, *, timeout: float = 0.0):
        self.calls.append((target, cmd, timeout))
        return self.res


def test_start_command_uses_only_given_target_and_quotes() -> None:
    ssh = FakeSsh("4242\n")
    res = start_streamer("127.0.0.1", "pi", "~/rcj-vision", StreamerOptions(mode="image", fps=20, use_v4l2=True), ssh=ssh)
    assert res.ok and res.running and "4242" in res.message
    ((target, cmd, _),) = ssh.calls
    assert target == "pi@127.0.0.1"
    assert 'cd "$HOME"/rcj-vision' in cmd and "--mode image" in cmd and "--fps 20" in cmd and "--v4l2" in cmd
    assert "127.0.0.1" not in cmd  # the host is never part of the remote command


def test_start_failure_and_validation_before_transport() -> None:
    ssh = FakeSsh("boom: no such file")
    assert start_streamer("pi", "", "~/x", StreamerOptions(), ssh=ssh).running is False
    with pytest.raises(InvalidRobotConfig):
        start_streamer("-bad", "", "~/x", StreamerOptions(), ssh=ssh)
    with pytest.raises(InvalidRobotConfig):
        start_streamer("", "", "~/x", StreamerOptions(), ssh=ssh)
    assert len(ssh.calls) == 1
    with pytest.raises(ValueError):
        build_start_command("~/x", StreamerOptions(mode="bogus"))


def test_stop_and_refresh() -> None:
    assert stop_streamer("pi", "", ssh=FakeSsh()).running is False
    assert stop_streamer("pi", "", ssh=FakeSsh(returncode=255, stderr="denied")).ok is False
    r = refresh_streamer("pi", "", "~/rcj-vision", ssh=FakeSsh("123\n--- LOG ---\nhello\n"))
    assert r.running is True and r.log == "hello"
    r = refresh_streamer("pi", "", "~/rcj-vision", ssh=FakeSsh("__NOT_RUNNING__\n--- LOG ---\n"))
    assert r.running is False
