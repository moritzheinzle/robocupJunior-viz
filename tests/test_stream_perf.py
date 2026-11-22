"""Stream throughput benchmark: arena.main at 2400x1300 plus both cams while auto-exploring (slow)."""

from __future__ import annotations

import os
import threading
import time

import pytest

from rcj_sim.server.engine import Engine
from rcj_sim.server.streams import FLAG_FORCED, unpack_header

MAIN, CAM_L, CAM_R = "arena.main", "arena.cam.left", "arena.cam.right"
W, H = 2400, 1300
DURATION_S = float(os.environ.get("RCJ_PERF_SECONDS", "8"))
MIN_FPS = float(os.environ.get("RCJ_PERF_MIN_FPS", "55"))


class _BenchClient:
    """Minimal hub client that acks every frame immediately and counts deliveries per sid."""

    input_seq = 0

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.ev = threading.Event()
        self.counts: dict[int, int] = {}
        self.forced: dict[int, int] = {}
        self.sids: dict[str, int] = {}
        self.stop = False
        self.t = threading.Thread(target=self._run, daemon=True)

    def notify(self) -> None:
        self.ev.set()

    def _run(self) -> None:
        hub = self.engine.hub
        while not self.stop:
            self.ev.wait(0.05)
            self.ev.clear()
            for msg in hub.take_ready(self):
                h = unpack_header(msg)
                self.counts[h.sid] = self.counts.get(h.sid, 0) + 1
                if h.flags & FLAG_FORCED:
                    self.forced[h.sid] = self.forced.get(h.sid, 0) + 1
                hub.ack(self, h.sid, h.frame_seq)


def run_bench(engine: Engine, seconds: float = DURATION_S) -> dict:
    hub = engine.hub
    c = _BenchClient(engine)
    c.t.start()
    engine.call(lambda a: a.robot.reset_to_spawn()).result(30)
    subs = {k: hub.subscribe(c, k, W, H, 2.0) for k in (MAIN, CAM_L, CAM_R)}
    c.sids = {k: s.sid for k, s in subs.items()}
    time.sleep(1.0)  # first forced frames + warm-up
    engine.input.set_auto_explore(True)
    time.sleep(1.0)
    a = engine.arena
    n0 = dict(c.counts)
    r0 = dict(a.render_counts)
    t0 = time.perf_counter()
    time.sleep(seconds)
    dt = time.perf_counter() - t0
    n1 = dict(c.counts)
    r1 = dict(a.render_counts)
    engine.input.set_auto_explore(False)
    c.stop = True
    hub.unsubscribe_client(c)
    c.t.join(2)
    return {
        "fps": {k: round((n1.get(c.sids[k], 0) - n0.get(c.sids[k], 0)) / dt, 1) for k in c.sids},
        "renders_per_s": {k: round((r1[k] - r0[k]) / dt, 1) for k in r1},
        "stage_ms": {
            "render_submit": {k: round(v, 2) for k, v in a.render_ms.items()},
            "resolve": {k: round(v, 2) for k, v in getattr(a, "resolve_ms", {}).items()},
            "readback": {k: round(v, 2) for k, v in a.readback_ms.items()},
            "encode": round(hub.encode_ms, 2),
        },
        "bytes_main": hub.encoded_bytes,
    }


@pytest.mark.slow
def test_arena_main_fps_at_2x(engine: Engine) -> None:
    res = run_bench(engine)
    print("\nSTREAM PERF", res)
    assert res["fps"][MAIN] >= MIN_FPS, res


@pytest.mark.slow
def test_forced_frame_latency(engine: Engine) -> None:
    """A keyframe request on an idle main view must arrive promptly."""
    hub = engine.hub
    c = _BenchClient(engine)
    c.t.start()
    try:
        sub = hub.subscribe(c, MAIN, W, H, 2.0)
        time.sleep(1.0)
        lat = []
        for _ in range(5):
            n = c.counts.get(sub.sid, 0)
            t0 = time.perf_counter()
            hub.keyframe(c, sub.sid)
            while c.counts.get(sub.sid, 0) == n and time.perf_counter() - t0 < 2:
                time.sleep(0.001)
            lat.append((time.perf_counter() - t0) * 1000)
            time.sleep(0.2)
        print("\nFORCED LATENCY ms", [round(x) for x in lat])
        assert max(lat) < 150, lat
    finally:
        c.stop = True
        hub.unsubscribe_client(c)
