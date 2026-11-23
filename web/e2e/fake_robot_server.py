"""E2E-only entry: the real web app on 127.0.0.1 wired to a fake CM5 and recording fake ssh/scp transports.

It is NOT part of the application: it is not an installed entry point, `create_app` is unchanged, and the script refuses to
start unless the e2e harness sets RCJ_E2E_FAKE_ROBOT=1. Nothing here can reach another machine:

* ssh/scp are in-process fakes that only record calls (a reboot or deploy command is never executed anywhere);
* the HTTP client the server uses for the robot refuses every host except 127.0.0.1;
* the fake CM5 listens on 127.0.0.1 only;
* a state dir that already holds a non-local robot host is refused.

The control endpoints (`POST /__fake/*`) exist only in this process, for the Playwright specs.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

LOCAL = {"127.0.0.1", "localhost"}


def die(msg: str) -> None:
    print(f"fake_robot_server: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(2)


if os.environ.get("RCJ_E2E_FAKE_ROBOT") != "1":
    die("refusing to start outside the e2e harness (RCJ_E2E_FAKE_ROBOT=1 not set)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--maze", type=Path, default=ROOT / "assets" / "sample_maze.json")
    p.add_argument("--no-browser", action="store_true", help="accepted for CLI parity; this fake server never opens a browser")
    args = p.parse_args()

    saved = args.state_dir / "settings.json"
    if saved.is_file():
        host = json.loads(saved.read_text(encoding="utf-8")).get("robot", {}).get("connection", {}).get("host", "")
        if host and host not in LOCAL:
            die(f"saved robot host {host!r} is not localhost")

    import uvicorn
    from fake_cm5 import FakeCM5, closed_port, make_board_jpeg
    from synth_boards import make_set

    import cv2

    from rcj_sim.hardware.cm5_transport import PersistentHttpClient
    from rcj_sim.server.app import create_app
    from rcj_sim.server.engine import Engine

    # -- calibration views: 12 photos of a 9x6 board through a known fisheye ---------------------------------------------
    views: list[bytes] = []
    with tempfile.TemporaryDirectory(prefix="rcj-e2e-views-") as d:
        make_set(Path(d), 12, model="fisheye")
        for f in sorted(Path(d).glob("board_*.png")):
            ok, buf = cv2.imencode(".jpg", cv2.imread(str(f)), [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert ok
            views.append(buf.tobytes())
    cm5 = FakeCM5(jpeg=views[0])
    assert cm5.httpd.server_address[0] == "127.0.0.1"

    # -- fake transports ---------------------------------------------------------------------------------------------------
    lock = threading.Lock()
    calls: list[dict] = []
    ctl = {"delay": 0.0, "fail_match": "", "block_match": "", "running": False}
    release = threading.Event()

    def local_target(target: str) -> None:
        host = target.rsplit("@", 1)[-1]
        if host not in LOCAL:
            die(f"a transport was asked for non-local host {host!r}")

    def do(kind: str, target: str, text: str, names: list[str], on_line, cancel) -> subprocess.CompletedProcess:
        local_target(target)
        with lock:
            calls.append({"kind": kind, "target": target, "text": text, "files": names})
        if on_line is not None:
            on_line(f"[fake {kind}] {text[:120]}")
        if ctl["delay"]:
            end = time.time() + ctl["delay"]
            while time.time() < end:
                if cancel is not None and cancel.is_set():
                    return subprocess.CompletedProcess([], -15, "", "")
                time.sleep(0.02)
        bm = ctl["block_match"]
        if bm and bm in text:
            while not release.is_set():
                if cancel is not None and cancel.is_set():
                    return subprocess.CompletedProcess([], -15, "", "")
                time.sleep(0.02)
        fm = ctl["fail_match"]
        if fm and fm in text:
            return subprocess.CompletedProcess([], 1, "", "fake failure: " + fm)
        out = ""
        if "nohup ./rcj_vision_stream" in text:
            ctl["running"] = True
            out = "4242\n"
        elif "killall rcj_vision_stream" in text:
            ctl["running"] = False
        elif "pidof rcj_vision_stream" in text:
            out = ("4242" if ctl["running"] else "__NOT_RUNNING__") + "\n--- LOG ---\nfake streamer log line 1\nfake streamer log line 2\n"
        return subprocess.CompletedProcess([], 0, out, "")

    def ssh(target, cmd, *, timeout=0.0, on_line=None, cancel=None):
        return do("ssh", target, cmd, [], on_line, cancel)

    def scp(target, paths, dest, *, timeout=0.0, on_line=None, cancel=None):
        return do("scp", target, dest, [Path(x).name for x in paths], on_line, cancel)

    class LocalHttp(PersistentHttpClient):
        def _ensure_conn(self, host, port, timeout):  # noqa: ANN001
            if host not in LOCAL:
                die(f"the http client was asked for non-local host {host!r}")
            return super()._ensure_conn(host, port, timeout)

    engine = Engine(args.maze, None, gl="auto")
    app = create_app(
        engine,
        manage_engine=True,
        state_dir=args.state_dir,
        runs_dir=args.runs_dir,
        robot_ssh=ssh,
        robot_scp=scp,
        robot_http=LocalHttp,
    )

    # -- control (POST only; the SPA fallback is GET only) ------------------------------------------------------------------
    offset = [0.0]
    app.state.power.gate.clock = lambda: time.monotonic() + offset[0]
    cycle = {"stop": threading.Event(), "i": 0}
    frozen: dict = {}

    def set_view(i: int) -> None:
        cm5.jpeg = views[i % len(views)]

    @app.post("/__fake/info", include_in_schema=False)
    def info() -> dict:
        with lock:
            return {
                "cm5_port": cm5.port,
                "closed_port": closed_port(),
                "ssh": list(calls),
                "cm5_posts": [{"path": a, "body": b} for a, b in cm5.posts],
                "cm5_counts": dict(cm5.counts),
                "views": len(views),
            }

    @app.post("/__fake/ssh", include_in_schema=False)
    def ssh_ctl(body: dict) -> dict:
        for k in ("delay", "fail_match", "block_match", "running"):
            if k in body:
                ctl[k] = body[k]
        if body.get("release"):
            release.set()
        elif "block_match" in body:
            release.clear()
        return {"ok": True}

    @app.post("/__fake/clock", include_in_schema=False)
    def clock(body: dict) -> dict:
        offset[0] += float(body.get("advance_s", 0))
        return {"offset": offset[0]}

    @app.post("/__fake/view", include_in_schema=False)
    def view(body: dict) -> dict:
        if body.get("blank"):  # a frame without the checkerboard
            from fake_cm5 import make_jpeg

            cm5.jpeg = make_jpeg()
        else:
            set_view(int(body.get("i", 0)))
        return {"ok": True}

    @app.post("/__fake/cycle", include_in_schema=False)
    def cycle_ctl(body: dict) -> dict:
        cycle["stop"].set()
        every = float(body.get("every_s", 0))
        if every <= 0:
            return {"ok": True, "on": False}
        stop = cycle["stop"] = threading.Event()

        def loop() -> None:
            while not stop.wait(every):
                cycle["i"] += 1
                set_view(cycle["i"])

        threading.Thread(target=loop, daemon=True, name="e2e-view-cycle").start()
        return {"ok": True, "on": True}

    @app.post("/__fake/frames", include_in_schema=False)
    def frames(body: dict) -> dict:
        cm5.frame_status = int(body.get("status", 200))
        return {"ok": True}

    @app.post("/__fake/cm5", include_in_schema=False)
    def cm5_ctl(body: dict) -> dict:
        if body.get("action") == "stop":
            cm5.stop()
        return {"ok": True}

    @app.post("/__fake/freeze", include_in_schema=False)
    def freeze(body: dict) -> dict:
        """Stop the server pushing status (the robot link keeps polling): the browser must notice by itself."""
        robot = app.state.robot
        if body.get("on"):
            frozen.setdefault("sink", robot.link._on_status)
            robot.link._on_status = None  # no sink: the link keeps polling but nothing is published
            robot._publish = lambda snap=None: None  # type: ignore[method-assign]
        elif "sink" in frozen:
            robot.link._on_status = frozen.pop("sink")
            robot.__dict__.pop("_publish", None)
        return {"ok": True}

    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", args.port))
    print(f"rcj-sim listening on http://127.0.0.1:{sock.getsockname()[1]}", flush=True)
    uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[sock])
    cm5.stop()


if __name__ == "__main__":
    main()
