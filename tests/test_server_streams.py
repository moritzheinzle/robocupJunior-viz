"""Stream protocol, render-on-demand and /ws tests (FastAPI TestClient websocket)."""

from __future__ import annotations

import json
import queue
import threading
import time
from contextlib import contextmanager

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.streams import (
    CREDITS,
    FLAG_FORCED,
    HEADER_SIZE,
    FrameHeader,
    pack_header,
    split_frame_message,
    unpack_header,
)

MAIN = "arena.main"


def test_header_round_trip() -> None:
    h = FrameHeader(
        sid=513, frame_seq=0xDEADBEEF, ack_input_seq=77, codec=1, flags=0b1011, width=2400, height=1300,
        meta_len=12, payload_len=123456, server_time_ms=1.7e12 + 0.25,
    )
    raw = pack_header(h)
    assert len(raw) == HEADER_SIZE == 32
    assert raw[0] == 1 and raw[1] == 1
    assert unpack_header(raw) == h
    # exact little-endian offsets from the spec
    assert int.from_bytes(raw[2:4], "little") == 513
    assert int.from_bytes(raw[4:8], "little") == 0xDEADBEEF
    assert int.from_bytes(raw[14:16], "little") == 2400
    assert int.from_bytes(raw[20:24], "little") == 123456
    with pytest.raises(ValueError):
        unpack_header(raw[:31])


class WsProbe:
    """Reads a TestClient websocket on a thread so tests can wait with timeouts."""

    def __init__(self, ws) -> None:
        self.ws = ws
        self.q: queue.Queue = queue.Queue()
        self.texts: list[dict] = []
        self._t = threading.Thread(target=self._read, daemon=True)
        self._t.start()

    def _read(self) -> None:
        try:
            while True:
                m = self.ws.receive()
                if m["type"] == "websocket.close":
                    return
                if m.get("bytes") is not None:
                    self.q.put(("bin", split_frame_message(m["bytes"])))
                elif m.get("text") is not None:
                    self.q.put(("txt", json.loads(m["text"])))
        except Exception:  # noqa: BLE001
            return

    def send(self, **msg) -> None:
        self.ws.send_text(json.dumps(msg))

    def next(self, timeout: float = 5.0, kind: str | None = None):
        deadline = time.time() + timeout
        while True:
            left = deadline - time.time()
            if left <= 0:
                return None
            try:
                k, v = self.q.get(timeout=left)
            except queue.Empty:
                return None
            if k == "txt":
                self.texts.append(v)
            if kind is None or k == kind:
                return v

    def text(self, t: str, timeout: float = 5.0) -> dict:
        end = time.time() + timeout
        while time.time() < end:
            v = self.next(end - time.time(), "txt")
            if v is not None and v.get("t") == t:
                return v
        raise AssertionError(f"no {t!r} message")

    def frame(self, timeout: float = 5.0):
        return self.next(timeout, "bin")

    def drain(self, quiet: float = 0.4) -> int:
        n = 0
        while self.frame(quiet) is not None:
            n += 1
        return n


@contextmanager
def ws_session(engine: Engine):
    with TestClient(create_app(engine)) as client, client.websocket_connect("/ws") as ws:
        yield WsProbe(ws)


def _pose(app):
    r = app.robot
    return (r.x, r.z, r.yaw_rad)


@pytest.fixture(autouse=True)
def _clean(engine: Engine):
    engine.input.release_all()
    yield
    engine.input.release_all()


def decode(payload: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    return img


def test_hello_ping_and_errors(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="hello", caps={})
        hello = p.text("hello")
        assert hello["version"] == 1 and MAIN in hello["streams"]
        p.send(t="ping", id=5)
        assert p.text("pong")["id"] == 5
        p.send(t="stream.sub", key="nope", w=64, h=64)
        assert p.text("error")["code"] == "bad_message"
        p.send(t="bogus")
        assert p.text("error")
        p.send(t="ping", id=6)  # socket still alive
        assert p.text("pong")["id"] == 6


def test_sub_first_frame_forced_jpeg_of_requested_size(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="stream.sub", key=MAIN, w=800, h=450, dpr=1)
        ok = p.text("stream.ok")
        assert ok["key"] == MAIN
        t0 = time.time()
        hdr, meta, payload = p.frame(1.0)
        assert time.time() - t0 < 1.0
        assert hdr.sid == ok["sid"] and hdr.codec == 1
        assert hdr.flags & FLAG_FORCED
        assert (hdr.width, hdr.height) == (800, 450)
        img = decode(payload)
        assert img.shape == (450, 800, 3)
        assert hdr.payload_len == len(payload)


def test_cam_streams_native_size(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="stream.sub", key="arena.cam.left", w=100, h=100)
        p.send(t="stream.sub", key="arena.cam.right", w=100, h=100)
        seen = {}
        for _ in range(2):
            hdr, _m, payload = p.frame(5.0)
            seen[hdr.sid] = (hdr, decode(payload))
        assert len(seen) == 2
        for hdr, img in seen.values():
            assert (hdr.width, hdr.height) == (640, 480) and img.shape == (480, 640, 3)
            assert hdr.flags & FLAG_FORCED


def test_no_renders_without_subscribers(engine: Engine) -> None:
    arena = engine.arena
    time.sleep(0.3)
    before = arena.total_renders
    engine.input.set_key("w", True)  # scene changes, but nobody listens
    time.sleep(0.5)
    engine.input.set_key("w", False)
    time.sleep(0.3)
    assert arena.total_renders == before
    with ws_session(engine) as p:  # a subscriber that unsubscribes stops renders too
        p.send(t="stream.sub", key=MAIN, w=320, h=200)
        sid = p.text("stream.ok")["sid"]
        assert p.frame(5.0) is not None
        p.send(t="stream.unsub", sid=sid)
        time.sleep(0.3)
        p.drain(0.3)
        mid = arena.total_renders
        engine.input.set_key("a", True)
        time.sleep(0.4)
        engine.input.set_key("a", False)
        assert arena.total_renders == mid


def test_idle_scene_renders_once_until_forced(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="stream.sub", key=MAIN, w=320, h=200)
        sid = p.text("stream.ok")["sid"]
        first = p.frame(5.0)
        p.send(t="stream.ack", sid=sid, seq=first[0].frame_seq)
        time.sleep(0.5)
        n = engine.arena.render_counts[MAIN]
        assert p.drain(0.5) == 0  # static scene: no re-render
        assert engine.arena.render_counts[MAIN] == n
        p.send(t="stream.keyframe", sid=sid)  # forced even though the signature is unchanged
        hdr, _, _ = p.frame(3.0)
        assert hdr.flags & FLAG_FORCED
        assert engine.arena.render_counts[MAIN] == n + 1


def test_credits_exhausted_stops_rendering_and_resumes_on_ack(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="stream.sub", key=MAIN, w=320, h=200)
        sid = p.text("stream.ok")["sid"]
        assert p.frame(5.0) is not None  # first frame, never acked
        engine.input.set_key("a", True)  # keep the scene changing (turning in place)
        for _ in range(CREDITS - 1):  # spend the remaining credits, never acked
            assert p.frame(5.0) is not None
        time.sleep(0.3)
        assert p.drain(0.3) == 0  # no credit: nothing is sent
        n = engine.arena.render_counts[MAIN]
        time.sleep(0.5)
        assert engine.arena.render_counts[MAIN] == n  # and nothing is rendered
        p.send(t="stream.ack", sid=sid, seq=1)
        assert p.frame(5.0) is not None  # resumes
        assert engine.arena.render_counts[MAIN] > n
        engine.input.set_key("a", False)


def test_resize_gives_new_frame_at_new_size(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="stream.sub", key=MAIN, w=320, h=200)
        sid = p.text("stream.ok")["sid"]
        hdr, _, _ = p.frame(5.0)
        assert (hdr.width, hdr.height) == (320, 200)
        p.send(t="stream.ack", sid=sid, seq=hdr.frame_seq)
        p.send(t="stream.resize", sid=sid, w=512, h=288, dpr=2)
        hdr2, _, payload = p.frame(3.0)
        assert (hdr2.width, hdr2.height) == (512, 288)
        assert hdr2.flags & FLAG_FORCED and hdr2.frame_seq > hdr.frame_seq
        assert decode(payload).shape == (288, 512, 3)


def test_key_input_moves_robot_and_frames_follow(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="stream.sub", key=MAIN, w=320, h=200)
        sid = p.text("stream.ok")["sid"]
        hdr, _, _ = p.frame(5.0)
        p.send(t="stream.ack", sid=sid, seq=hdr.frame_seq)
        p.drain(0.3)
        x0, z0, _ = engine.call(_pose).result(timeout=10)
        p.send(t="input.key", k="w", down=True)
        got = 0
        deadline = time.time() + 6
        while got < 3 and time.time() < deadline:
            f = p.frame(1.0)
            if f is not None:
                got += 1
                p.send(t="stream.ack", sid=sid, seq=f[0].frame_seq)
        p.send(t="input.key", k="w", down=False)
        x1, z1, _ = engine.call(_pose).result(timeout=10)
        assert got >= 3
        assert (x1 - x0) ** 2 + (z1 - z0) ** 2 > 1e-6


def test_disconnect_releases_keys(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="input.key", k="w", down=True)
        deadline = time.time() + 3
        while "w" not in engine.input.held() and time.time() < deadline:
            time.sleep(0.02)
        assert "w" in engine.input.held()
    deadline = time.time() + 3
    while engine.input.held() and time.time() < deadline:
        time.sleep(0.02)
    assert not engine.input.held()


def test_input_blur_releases_keys(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="input.key", k="a", down=True)
        p.send(t="input.key", k="w", down=True)
        p.send(t="input.blur")
        p.send(t="ping", id=1)
        p.text("pong")
        assert not engine.input.held()


def test_state_topic_on_change_only(engine: Engine) -> None:
    time.sleep(1.3)  # let the fps window of earlier tests decay to 0
    with ws_session(engine) as p:
        p.send(t="sub", topic="arena.state")
        first = p.text("topic")
        assert first["name"] == "arena.state"
        d = first["data"]
        assert set(d["tof"]) == {
            "front_left", "front_right", "left_front", "left_rear", "right_front", "right_rear", "back"
        }
        assert {"pose", "nav", "coverage", "victims", "fps"} <= set(d)
        while p.next(0.5) is not None:  # let republished copies of the initial value settle
            pass
        n0 = sum(1 for t in p.texts if t.get("t") == "topic")
        while p.next(0.5) is not None:
            pass
        n1 = sum(1 for t in p.texts if t.get("t") == "topic")
        assert n1 == n0, [t["data"] for t in p.texts if t.get("t") == "topic"]  # idle: nothing is sent
        p.send(t="input.key", k="w", down=True)
        deadline = time.time() + 3
        moved = None
        while time.time() < deadline:
            m = p.next(0.5, "txt")
            if m and m.get("t") == "topic" and m["data"]["pose"] != d["pose"]:
                moved = m
                break
        p.send(t="input.key", k="w", down=False)
        assert moved is not None


def test_orbit_pan_zoom_change_view(engine: Engine) -> None:
    def orb(app):
        return (app.orbit.yaw, app.orbit.distance, tuple(app.orbit.target))

    with ws_session(engine) as p:
        y0, d0, t0 = engine.call(orb).result(10)
        p.send(t="input.orbit", dx=20, dy=0)
        p.send(t="input.zoom", dy=2)
        p.send(t="input.pan", dx=30, dy=10)
        time.sleep(0.4)
        y1, d1, t1 = engine.call(orb).result(10)
        assert y1 != y0 and d1 < d0 and t1 != t0


def test_input_auto_and_reset(engine: Engine) -> None:
    def auto(app):
        return bool(app.robot.auto_explore)

    with ws_session(engine) as p:
        p.send(t="input.auto", auto=True, seq=1)
        p.send(t="ping", id=1)
        p.text("pong")
        deadline = time.time() + 5
        while not engine.call(auto).result(timeout=10) and time.time() < deadline:
            time.sleep(0.05)
        assert engine.call(auto).result(timeout=10)
        p.send(t="input.auto")  # toggle off
        deadline = time.time() + 5
        while engine.call(auto).result(timeout=10) and time.time() < deadline:
            time.sleep(0.05)
        assert not engine.call(auto).result(timeout=10)
        p.send(t="input.key", k="w", down=True)
        time.sleep(0.5)
        p.send(t="input.key", k="w", down=False)
        p.send(t="input.reset")
        spawn = engine.call(lambda a: a.maze.tile_center_xz(a.maze.spawn.col, a.maze.spawn.row)).result(timeout=10)
        deadline = time.time() + 5
        while time.time() < deadline:
            x, z, _ = engine.call(_pose).result(timeout=10)
            if abs(x - spawn[0]) < 1e-6 and abs(z - spawn[1]) < 1e-6:
                break
            time.sleep(0.05)
        assert abs(x - spawn[0]) < 1e-6 and abs(z - spawn[1]) < 1e-6
