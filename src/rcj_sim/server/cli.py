"""``rcj-sim-web`` entry point."""

from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

from .live_api_service import DEFAULT_LIVE_API_PORT
from .engine import DEFAULT_MAZE, ROOT_DIR, Engine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rcj-sim-web", description="RCJ Rescue Maze web server")
    p.add_argument("--maze", type=Path, default=None, help="Path to maze JSON (default: last loaded maze, else sample)")
    p.add_argument("--calib", type=Path, default=None, help="Optional OpenCV fisheye JSON")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000, help="0 picks a free port")
    p.add_argument("--gl", choices=("auto", "egl", "glfw"), default="auto", help="GL context backend")
    p.add_argument("--state-dir", type=Path, default=ROOT_DIR / ".rcj", help="Settings/state directory")
    p.add_argument("--runs-dir", type=Path, default=ROOT_DIR / "runs", help="Experiment runs directory")
    p.add_argument("--live-api", action="store_true", help="also serve the Live Run HTTP API (127.0.0.1 only, off by default)")
    p.add_argument("--live-api-port", type=int, default=DEFAULT_LIVE_API_PORT, help="port of the Live Run HTTP API (0 picks a free port)")
    p.add_argument("--token", default=None, help="(TODO, no-op) bearer token required for access")
    p.add_argument("--dev", action="store_true", help="enable dev endpoints (demo jobs)")
    return p


def last_maze(state_dir: Path) -> Path:
    """The maze persisted in ``arena.last_maze`` (if it still exists), else the default sample maze."""
    try:
        rel = json.loads((state_dir / "settings.json").read_text(encoding="utf-8"))["arena"]["last_maze"]
        p = Path(rel)
        p = p if p.is_absolute() else ROOT_DIR / p
        if p.is_file():
            return p
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return DEFAULT_MAZE


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    import uvicorn

    from .app import create_app

    engine = Engine(args.maze or last_maze(args.state_dir), args.calib, gl=args.gl)
    app = create_app(
        engine,
        manage_engine=True,
        state_dir=args.state_dir,
        runs_dir=args.runs_dir,
        live_api=args.live_api,
        live_api_port=args.live_api_port,
        token=args.token,
        dev=args.dev,
    )
    sock = socket.socket(socket.AF_INET6 if ":" in args.host else socket.AF_INET)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, args.port))
    port = sock.getsockname()[1]
    print(f"rcj-sim-web listening on http://{args.host}:{port}", flush=True)
    server = uvicorn.Server(uvicorn.Config(app, log_level="info"))
    server.run(sockets=[sock])


if __name__ == "__main__":
    main()
