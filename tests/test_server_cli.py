from __future__ import annotations

from pathlib import Path

from rcj_sim.server.cli import build_parser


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
