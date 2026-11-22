"""``rcj-sim-web`` entry point."""

from __future__ import annotations

import argparse
import socket
from pathlib import Path

from .engine import DEFAULT_MAZE, ROOT_DIR, Engine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rcj-sim-web", description="RCJ Rescue Maze web server")
    p.add_argument("--maze", type=Path, default=DEFAULT_MAZE, help="Path to maze JSON")
    p.add_argument("--calib", type=Path, default=None, help="Optional OpenCV fisheye JSON")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000, help="0 picks a free port")
    p.add_argument("--gl", choices=("auto", "egl", "glfw"), default="auto", help="GL context backend")
    p.add_argument("--state-dir", type=Path, default=ROOT_DIR / ".rcj", help="Settings/state directory")
    p.add_argument("--runs-dir", type=Path, default=ROOT_DIR / "runs", help="Experiment runs directory")
    p.add_argument("--live-api", action="store_true", help="(TODO, no-op) expose the legacy live HTTP API")
    p.add_argument("--token", default=None, help="(TODO, no-op) bearer token required for access")
    p.add_argument("--dev", action="store_true", help="enable dev endpoints (demo jobs)")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    import uvicorn

    from .app import create_app

    engine = Engine(args.maze, args.calib, gl=args.gl)
    app = create_app(
        engine,
        manage_engine=True,
        state_dir=args.state_dir,
        runs_dir=args.runs_dir,
        live_api=args.live_api,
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
