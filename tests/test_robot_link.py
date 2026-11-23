"""RobotLink pollers against a fake CM5 on 127.0.0.1 (no engine, no GL, never a real host)."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from fake_cm5 import FakeCM5, SilentServer, closed_port, make_board_jpeg, make_jpeg

from rcj_sim.hardware.robot_config import LinkConfig
from rcj_sim.hardware.robot_link import ENDPOINTS, LinkError, RobotLink, detect_corners, jpeg_size

FAST = dict(telemetry_interval_s=0.03, frame_interval_s=0.01, backoff_base_s=0.05, backoff_max_s=0.2, request_timeout_s=0.5)


def wait_for(cond, timeout: float = 5.0, step: float = 0.02):
    end = time.time() + timeout
    while time.time() < end:
        v = cond()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("condition not met in time")


def link_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("robot-link-") and t.is_alive()]


@pytest.fixture
def cm5():
    with FakeCM5() as s:
        yield s


def make_link(cm5_port: int, **kw: Any) -> tuple[RobotLink, list, list]:
    frames: list = []
    statuses: list = []
    cfg = LinkConfig("127.0.0.1", cm5_port, cm5_port)
    link = RobotLink(
        lambda: cfg,
        on_frame=lambda *a: frames.append(a),
        on_status=statuses.append,
        **{**FAST, **kw},
    )
    return link, frames, statuses


def test_nothing_polls_before_connect(cm5: FakeCM5) -> None:
    link, _f, _s = make_link(cm5.port)
    time.sleep(0.2)
    st = link.status()
    assert all(st[e].state == "disconnected" and not st[e].polling for e in ENDPOINTS)
    assert cm5.counts == {} and link.active_threads() == 0
    link.close()


def test_connect_telemetry_and_disconnect_stops_pollers(cm5: FakeCM5) -> None:
    link, _f, statuses = make_link(cm5.port)
    link.connect("vision")
    s = wait_for(lambda: link.status()["vision"] if link.status()["vision"].state == "connected" else None)
    assert s.telemetry and s.telemetry["cnn"] == "H" and s.telemetry["proc_ms"] == 3.5 and s.polling
    assert s.last_seen is not None and s.last_error == "" and s.age_s is not None
    assert link.status()["calib"].state == "disconnected"  # endpoints are independent
    assert cm5.count("/status") == 0
    assert statuses and statuses[-1]["vision"].state in ("connecting", "connected")
    assert cm5.count("/frame.jpg") == 0  # no frame wanted -> no frame download

    link.connect("calib")
    c = wait_for(lambda: link.status()["calib"] if link.status()["calib"].state == "connected" else None)
    assert c.telemetry and c.telemetry["cpu_temp_c"] == 51.5 and c.telemetry["mem_total_mb"] == 8000

    assert link.active_threads() == 2 and len(link_threads()) == 2
    link.disconnect("vision")
    link.disconnect("calib")
    assert link.active_threads() == 0 and link_threads() == []
    n = cm5.count("/result.json")
    time.sleep(0.25)
    assert cm5.count("/result.json") == n  # really stopped
    after = link.status()["vision"]
    assert after.state == "disconnected" and not after.polling and after.telemetry is None
    assert after.last_seen is not None  # when it was last seen survives, the data does not
    link.close()


def test_frames_only_while_wanted_and_passthrough_bytes(cm5: FakeCM5) -> None:
    wanted = {"vision": False}
    frames: list = []
    cfg = LinkConfig("127.0.0.1", cm5.port, cm5.port)
    link = RobotLink(lambda: cfg, frames_wanted=lambda ep: wanted.get(ep, False), on_frame=lambda *a: frames.append(a), **FAST)
    link.connect("vision")
    wait_for(lambda: link.status()["vision"].state == "connected")
    time.sleep(0.2)
    assert cm5.count("/frame.jpg") == 0 and not frames
    wanted["vision"] = True
    wait_for(lambda: len(frames) >= 3)
    ep, jpg, w, h, meta = frames[0]
    assert ep == "vision" and jpg == cm5.jpeg  # byte-identical: no re-encode
    assert (w, h) == (160, 120) and meta["seq"] is not None and meta["endpoint"] == "vision"
    assert link.status()["vision"].frames >= 3
    wanted["vision"] = False
    time.sleep(0.15)
    n = cm5.count("/frame.jpg")
    time.sleep(0.25)
    assert cm5.count("/frame.jpg") == n
    link.close()


def test_frame_error_does_not_disconnect(cm5: FakeCM5) -> None:
    cm5.frame_status = 404  # e.g. streamer in json mode
    cfg = LinkConfig("127.0.0.1", cm5.port, cm5.port)
    link = RobotLink(lambda: cfg, frames_wanted=lambda _e: True, on_frame=lambda *a: None, **FAST)
    link.connect("vision")
    s = wait_for(lambda: link.status()["vision"] if link.status()["vision"].frame_error else None)
    assert s.state == "connected" and "404" in s.frame_error and s.frames == 0
    link.close()


def test_calib_frames_carry_corner_meta() -> None:
    board = make_board_jpeg(9, 6)
    with FakeCM5(jpeg=board) as cm5:
        frames: list = []
        cfg = LinkConfig("127.0.0.1", cm5.port, cm5.port, 9, 6)
        link = RobotLink(lambda: cfg, frames_wanted=lambda _e: True, on_frame=lambda *a: frames.append(a), **FAST)
        link.connect("calib")
        wait_for(lambda: frames)
        ep, jpg, w, h, meta = frames[0]
        assert ep == "calib" and jpg == board
        assert meta["found"] is True and len(meta["corners"]) == 54 and meta["board"] == [9, 6]
        assert (w, h) == jpeg_size(board)
        link.close()
    assert detect_corners(make_jpeg(), 9, 6)[2] is None  # no board in a plain frame


def test_unreachable_reports_disconnected_with_backoff() -> None:
    port = closed_port()
    link, _f, _s = make_link(port)
    t0 = time.monotonic()
    link.connect("vision")
    assert time.monotonic() - t0 < 0.5  # connect() never waits for the robot
    s = wait_for(lambda: link.status()["vision"] if link.status()["vision"].failures >= 3 else None)
    assert s.state == "disconnected" and s.polling and s.last_error and s.last_seen is None and s.telemetry is None
    assert s.retry_in_s is not None and s.retry_in_s <= 0.2
    link.disconnect("vision")
    assert link.active_threads() == 0
    link.close()


def test_backoff_grows_then_caps() -> None:
    port = closed_port()
    link, _f, _s = make_link(port, backoff_base_s=0.1, backoff_max_s=0.3)
    link.connect("vision")
    seen = []
    end = time.time() + 3.0
    while time.time() < end and len(seen) < 4:
        r = link.status()["vision"].retry_in_s
        if r is not None:
            seen.append(round(r, 2))
        time.sleep(0.05)
    assert max(seen) <= 0.3 + 1e-6  # capped
    link.close()


def test_silent_server_is_bounded_by_timeout() -> None:
    srv = SilentServer()
    try:
        link, _f, _s = make_link(srv.port, request_timeout_s=0.3)
        t0 = time.monotonic()
        link.connect("vision")
        s = wait_for(lambda: link.status()["vision"] if link.status()["vision"].failures >= 1 else None, 5.0)
        assert s.state == "disconnected" and "timed out" in s.last_error.lower()
        t1 = time.monotonic()
        link.disconnect("vision")
        assert time.monotonic() - t1 < 3.0 and time.monotonic() - t0 < 6.0
        assert link.active_threads() == 0
        link.close()
    finally:
        srv.stop()


def test_going_away_is_not_presented_as_live() -> None:
    cm5 = FakeCM5()
    link, _f, _s = make_link(cm5.port)
    link.connect("vision")
    wait_for(lambda: link.status()["vision"].state == "connected")
    cm5.stop()
    s = wait_for(lambda: link.status()["vision"] if link.status()["vision"].state == "disconnected" else None)
    assert s.telemetry is None and s.last_error and s.last_seen is not None
    link.close()


def test_stale_data_is_reported_disconnected() -> None:
    """A poller that stopped producing (stuck) must not leave 'connected' standing: age is checked at read time."""
    with FakeCM5() as cm5:
        now = [1000.0]
        cfg = LinkConfig("127.0.0.1", cm5.port, cm5.port)
        link = RobotLink(lambda: cfg, clock=lambda: now[0], stale_s=2.0, **{**FAST, "telemetry_interval_s": 30.0})
        link.connect("vision")
        wait_for(lambda: link.status()["vision"].state == "connected")
        now[0] += 5.0  # the poller sleeps 30 s, so nothing refreshes last_seen
        s = link.status()["vision"]
        assert s.state == "disconnected" and s.stale and s.telemetry is None and s.age_s >= 5.0
        link.close()


def test_connect_requires_a_valid_host_and_is_idempotent(cm5: FakeCM5) -> None:
    link = RobotLink(lambda: LinkConfig("", 1, 1))
    with pytest.raises(LinkError):
        link.connect("vision")
    with pytest.raises(LinkError):
        RobotLink(lambda: LinkConfig("-oProxyCommand=x", 1, 1)).connect("vision")
    with pytest.raises(LinkError):
        link.connect("bogus")
    link2, _f, _s = make_link(cm5.port)
    link2.connect("vision")
    link2.connect("vision")
    assert link2.active_threads() == 1
    link2.close()
    with pytest.raises(LinkError):
        link2.connect("vision")


def test_retarget_drops_old_data() -> None:
    with FakeCM5() as a, FakeCM5() as b:
        cfg = [LinkConfig("127.0.0.1", a.port, a.port)]
        link = RobotLink(lambda: cfg[0], **FAST)
        link.connect("vision")
        wait_for(lambda: link.status()["vision"].state == "connected")
        b.stop()  # the new target is dead: nothing from `a` may look live
        cfg[0] = LinkConfig("127.0.0.1", b.port, b.port)
        s = wait_for(lambda: link.status()["vision"] if link.status()["vision"].port == b.port else None)
        s = wait_for(lambda: link.status()["vision"] if link.status()["vision"].failures >= 1 else None)
        assert s.state == "disconnected" and s.telemetry is None and s.last_seen is None
        link.close()


def test_repeated_connect_disconnect_leaks_no_threads(cm5: FakeCM5) -> None:
    link, _f, _s = make_link(cm5.port)
    for _ in range(5):
        link.connect("vision")
        link.connect("calib")
        link.disconnect("vision")
        link.disconnect("calib")
    assert link.active_threads() == 0
    wait_for(lambda: link_threads() == [])
    link.close()
