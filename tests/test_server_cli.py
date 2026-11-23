from __future__ import annotations

from pathlib import Path

from rcj_sim.server.cli import build_parser
from rcj_sim.server.engine import InputState


def test_input_state_wasd_and_arrows() -> None:
    inp = InputState()
    for key, expected_fwd, expected_turn in (
        ("w", 1.0, 0.0),
        ("s", -1.0, 0.0),
        ("a", 0.0, 1.0),
        ("d", 0.0, -1.0),
        ("arrowup", 1.0, 0.0),
        ("arrowdown", -1.0, 0.0),
        ("arrowleft", 0.0, 1.0),
        ("arrowright", 0.0, -1.0),
    ):
        inp.set_key(key, True)
        snap = inp.snapshot()
        assert snap.keys_held is True
        assert snap.fwd == expected_fwd
        assert snap.turn == expected_turn
        inp.set_key(key, False)
        assert inp.snapshot().keys_held is False


def test_cli_env_defaults(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RCJ_HOST", "0.0.0.0")
    monkeypatch.setenv("RCJ_PORT", "9090")
    monkeypatch.setenv("RCJ_GL", "egl")
    monkeypatch.setenv("RCJ_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("RCJ_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("RCJ_LIVE_API", "1")
    monkeypatch.setenv("RCJ_NO_BROWSER", "true")

    args = build_parser().parse_args([])
    assert args.host == "0.0.0.0"
    assert args.port == 9090
    assert args.gl == "egl"
    assert args.state_dir == tmp_path / "state"
    assert args.runs_dir == tmp_path / "runs"
    assert args.live_api is True
    assert args.no_browser is True
