"""Vision camera sources (#81, parity gap G2): CM5, external left/right/dual (Live API) and the sim dual cameras.

The CM5 is a fake on 127.0.0.1 (``tests/fake_cm5.py``); nothing here contacts another host."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fake_cm5 import FakeCM5, closed_port, make_jpeg
from fastapi.testclient import TestClient
from test_server_robot import FakeSsh, configure, robot_threads, wait_for
from test_server_streams import WsProbe, decode
from test_server_vision import first_tab, frame_meta, sub_out

import rcj_sim.server.vision_streams as vs_mod
from rcj_sim.core.live_api import LiveRunState
from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.vision_streams import Cm5Source, ExternalSource
from rcj_sim.vision.graph import VisionGraph
from rcj_sim.vision.preview_service import evaluate_preview_dual, source_status


@pytest.fixture
def client(engine: Engine, tmp_path):
    engine.live_state = None
    with TestClient(create_app(engine, state_dir=tmp_path / "state", robot_ssh=FakeSsh())) as c:
        yield c
    assert robot_threads() == []
    engine.live_state = None


def sources(c: TestClient) -> dict[str, dict]:
    return {s["key"]: s for s in c.get("/api/vision/sources").json()["sources"]}


def set_source(c: TestClient, kind: str) -> dict:
    tab = first_tab(c)
    r = c.patch(f"/api/vision/tabs/{tab['id']}", json={"source": {"kind": kind}})
    assert r.status_code == 200, r.text
    return r.json()


def bgr(w: int = 80, h: int = 60, shade: int = 100) -> np.ndarray:
    img = np.full((h, w, 3), shade, np.uint8)
    cv2.rectangle(img, (10, 10), (w - 10, h - 10), (255, 255, 255), -1)
    return img


class FakeLink:
    """Stands in for ``robot.link.status()[ep]``."""

    def __init__(self, **kw) -> None:
        self.s = SimpleNamespace(host="127.0.0.1", polling=True, state="connected", last_frame_at=1.0, last_error="", frame_error="")
        self.s.__dict__.update(kw)

    def __call__(self):
        return self.s


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def wait_decoded(src: Cm5Source, timeout: float = 5.0):
    return wait_for(lambda: src.signature({}, None), timeout)


# -- registry -----------------------------------------------------------------------------------------------------


def test_sources_are_listed_with_state_reason_and_next_step(client: TestClient) -> None:
    by = sources(client)
    assert {"sim.left", "sim.right", "sim.dual", "studio", "dataset", "cm5", "cm5.stream", "external.left",
            "external.right", "external.dual"} <= set(by)
    assert by["sim.dual"]["available"] and by["sim.dual"]["state"] == "live"
    ext = by["external.dual"]
    assert not ext["available"] and ext["state"] == "unavailable" and "--live-api" in ext["next_step"]
    cm5 = by["cm5"]
    assert cm5["state"] == "unavailable" and "host" in cm5["reason"] and "Robot" in cm5["next_step"]


def test_selecting_a_source_never_connects_or_starts_the_live_api(client: TestClient, engine: Engine) -> None:
    with FakeCM5() as cm5:
        configure(client, cm5.port, cm5.port)
        for kind in ("cm5", "cm5.stream", "external.left", "external.right", "external.dual", "sim.dual"):
            d = set_source(client, kind)
            assert d["source"]["kind"] == kind
        # even with a Vision subscriber on a CM5 source
        set_source(client, "cm5")
        p, ws = sub_out(client, first_tab(client))
        try:
            time.sleep(0.6)
            s = client.get("/api/robot/status").json()
            assert not s["vision"]["polling"] and not s["calib"]["polling"]
            assert cm5.counts == {} and robot_threads() == []
            assert engine.live_state is None
            st = sources(client)["cm5"]
            assert st["state"] == "unavailable" and "not connected" in st["reason"] and "Robot" in st["next_step"]
            assert client.get(f"/api/vision/tabs/{first_tab(client)['id']}").json()["source_status"]
        finally:
            ws.__exit__(None, None, None)
        set_source(client, "sim.left")


def test_tab_modes_roundtrip_legacy_source_codes(client: TestClient) -> None:
    from rcj_sim.server.vision_tabs import KIND_TO_MODE, MODE_TO_KIND

    for mode, kind in MODE_TO_KIND.items():
        assert KIND_TO_MODE[kind] == mode or mode == 1
    assert MODE_TO_KIND[1] == "sim.dual" and MODE_TO_KIND[5] == "external.right" and MODE_TO_KIND[6] == "external.dual"


# -- CM5 over the fake robot ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "endpoint"), [("cm5", "calib"), ("cm5.stream", "vision")])
def test_cm5_live_late_subscriber_and_unchanged_bytes(client: TestClient, engine: Engine, kind: str, endpoint: str) -> None:
    jpeg = make_jpeg(160, 120, 140)
    with FakeCM5(jpeg=jpeg) as cm5:
        ports = (cm5.port, closed_port()) if endpoint == "vision" else (closed_port(), cm5.port)
        configure(client, *ports)
        set_source(client, kind)
        assert client.post("/api/robot/link/connect", json={"endpoint": endpoint}).status_code == 200
        wait_for(lambda: client.get("/api/robot/status").json()[endpoint]["state"] == "connected")
        time.sleep(0.5)
        # connected, but nobody subscribed anywhere: telemetry only, not one frame is downloaded
        assert cm5.counts.get("/frame.jpg", 0) == 0
        st = sources(client)[kind]
        assert st["state"] == "unavailable" and "no frame" in st["reason"]

        # the Robot page subscribes: frames flow and are forwarded unchanged on robot.<endpoint>
        with client.websocket_connect("/ws") as sock:
            probe = WsProbe(sock)
            probe.send(t="stream.sub", key=f"robot.{endpoint}", w=640, h=480)
            hdr, _meta, payload = probe.frame(6.0)
            assert payload == jpeg and hdr.codec == 1
            wait_for(lambda: sources(client)[kind]["state"] == "live")
            held_decodes = engine.vision.sources.get(kind).decodes
            assert held_decodes == 0  # held, but not decoded: no Vision subscriber yet

            # a late Vision subscriber gets the frame that is already held
            p, ws = sub_out(client, first_tab(client))
            try:
                _h, m, img = frame_meta(p, pred=lambda m: m["role"] == "out")
                assert m["source"] == kind and (m["src_w"], m["src_h"]) == (160, 120)
                assert decode(img).ndim == 3
            finally:
                ws.__exit__(None, None, None)
        set_source(client, "sim.left")


def test_cm5_vision_subscriber_alone_makes_the_poller_fetch_frames(client: TestClient) -> None:
    with FakeCM5() as cm5:
        configure(client, closed_port(), cm5.port)
        set_source(client, "cm5")
        client.post("/api/robot/link/connect", json={"endpoint": "calib"})
        wait_for(lambda: client.get("/api/robot/status").json()["calib"]["state"] == "connected")
        time.sleep(0.4)
        assert cm5.counts.get("/frame.jpg", 0) == 0
        p, ws = sub_out(client, first_tab(client))
        try:
            frame_meta(p, pred=lambda m: m["role"] == "out" and m["source"] == "cm5")
            assert cm5.counts.get("/frame.jpg", 0) > 0
        finally:
            ws.__exit__(None, None, None)
        # unsubscribed again: the fetching stops
        time.sleep(0.5)
        n = cm5.counts.get("/frame.jpg", 0)
        time.sleep(0.6)
        assert cm5.counts.get("/frame.jpg", 0) <= n + 1
        set_source(client, "sim.left")


def test_cm5_stale_is_reported_and_never_evaluated_as_live(client: TestClient, engine: Engine) -> None:
    with FakeCM5() as cm5:
        configure(client, closed_port(), cm5.port)
        set_source(client, "cm5")
        client.post("/api/robot/link/connect", json={"endpoint": "calib"})
        p, ws = sub_out(client, first_tab(client))
        try:
            frame_meta(p, pred=lambda m: m["role"] == "out" and m["source"] == "cm5")
            src = engine.vision.sources.get("cm5")
            assert isinstance(src, Cm5Source) and sources(client)["cm5"]["state"] == "live"
            cm5.frame_status = 404  # the robot stops delivering frames (telemetry still answers)
            time.sleep(0.6)
            real = src._clock
            src._clock = lambda: real() + 10.0  # every held frame is now older than 3 s
            try:
                info = sources(client)["cm5"]
                assert info["state"] == "stale" and not info["available"] and info["age_s"] > 3.0
                assert "No new frame" in info["reason"] and "Robot" in info["next_step"]
                assert client.get(f"/api/vision/tabs/{first_tab(client)['id']}").json()["source_status"]
                before = engine.vision.evals
                p.send(t="stream.keyframe", key=first_tab(client)["stream_out"])  # even a forced frame
                p.drain(0.8)
                assert engine.vision.evals == before
            finally:
                src._clock = real
        finally:
            ws.__exit__(None, None, None)
        set_source(client, "sim.left")


def test_disconnect_drops_the_held_frame(client: TestClient, engine: Engine) -> None:
    with FakeCM5() as cm5:
        configure(client, closed_port(), cm5.port)
        set_source(client, "cm5")
        client.post("/api/robot/link/connect", json={"endpoint": "calib"})
        p, ws = sub_out(client, first_tab(client))
        try:
            frame_meta(p, pred=lambda m: m["source"] == "cm5")
        finally:
            ws.__exit__(None, None, None)
        client.post("/api/robot/link/disconnect", json={"endpoint": "calib"})
        st = sources(client)["cm5"]
        assert st["state"] == "unavailable" and "not connected" in st["reason"]
        assert engine.vision.sources.get("cm5").signature({}, None) is None
        set_source(client, "sim.left")


# -- Cm5Source unit rules (fake link, fake clock: no sockets) ------------------------------------------------------


def test_cm5_source_states_and_late_decode() -> None:
    clock, link, woke = Clock(), FakeLink(), threading.Event()
    demand, conf = {"on": False}, {"host": False}
    src = Cm5Source("cm5", "CM5", "calib", "Calibration server", link, lambda _k: demand["on"], woke.set, clock,
                    configured=lambda: conf["host"])
    try:
        assert source_status(src).state == "unavailable" and "host" in source_status(src).reason
        conf["host"], link.s.polling = True, False
        assert "not connected" in source_status(src).reason
        link.s.polling, link.s.last_frame_at = True, None
        assert source_status(src).state == "unavailable" and "no frame" in source_status(src).reason
        link.s.state, link.s.last_error = "disconnected", "ConnectionRefusedError"
        assert "not answering" in source_status(src).reason

        link.s.state, link.s.last_frame_at = "connected", 1.0
        jpg = make_jpeg(64, 48)
        src.on_frame("vision", jpg, 64, 48, {})  # another endpoint: ignored
        src.on_frame("calib", jpg, 64, 48, {})
        time.sleep(0.2)
        assert src.decodes == 0  # nobody subscribed: held, never decoded
        assert source_status(src).state == "live"
        # a late subscriber: the held frame is decoded on the private thread and the engine is woken
        demand["on"] = True
        assert src.signature({}, None) is None
        assert woke.wait(5.0)
        sig = src.signature({}, None)
        fr = src.grab({}, None)
        assert sig is not None and fr is not None and fr.bgr.shape == (48, 64, 3) and fr.sig == sig
        assert src.signature({}, None) == sig  # unchanged frame: same signature, no re-decode
        n = src.decodes
        time.sleep(0.1)
        assert src.decodes == n
        # a new frame changes the signature
        src.on_frame("calib", make_jpeg(64, 48, 30), 64, 48, {})
        assert wait_for(lambda: src.signature({}, None) not in (None, sig))
        # stale after 3 s without a frame
        clock.t += 3.5
        st = source_status(src)
        assert st.state == "stale" and st.age_s and st.age_s > 3.4 and src.signature({}, None) is None
        assert src.unavailable() == st.text
        # a closed link drops everything
        link.s.polling = False
        assert source_status(src).state == "unavailable" and src.grab({}, None) is None
    finally:
        src.close()


# -- external sources -------------------------------------------------------------------------------------------


def put(state: LiveRunState, side: str, img: np.ndarray, t: float) -> None:
    with state.lock:
        setattr(state, f"{side}_cam_bgr", img)
        setattr(state, f"{side}_cam_seq", getattr(state, f"{side}_cam_seq") + 1)
        setattr(state, f"{side}_cam_t", t)


def test_external_source_rules() -> None:
    clock, box = Clock(), {"s": None}
    left, right, dual = (ExternalSource(lambda: box["s"], s, clock) for s in ("left", "right", "dual"))
    for src in (left, right, dual):
        st = source_status(src)
        assert st.state == "unavailable" and "--live-api" in st.next_step and src.signature({}, None) is None
    state = box["s"] = LiveRunState()
    assert "No left" in source_status(left).reason and "/api/run/cam/left" in source_status(left).next_step
    img_l, img_r = bgr(80, 60, 50), bgr(64, 48, 150)
    put(state, "left", img_l, clock())
    assert source_status(left).state == "live"
    assert source_status(right).state == "unavailable"
    assert source_status(dual).state == "unavailable" and "right" in source_status(dual).reason
    put(state, "right", img_r, clock())
    assert source_status(dual).state == "live"
    fl, fr, fd = left.grab({}, None), right.grab({}, None), dual.grab({}, None)
    assert fl.bgr is img_l and fr.bgr is img_r  # shared, not copied
    assert fd.bgr is img_l and fd.right is img_r and fd.label == "External left | right"
    sig = dual.signature({}, None)
    assert sig == dual.signature({}, None)
    put(state, "right", img_r, clock())
    assert dual.signature({}, None) != sig and left.signature({}, None) == left.signature({}, None)
    # stale: the right camera stops while the left one keeps sending
    clock.t += 4.0
    put(state, "left", img_l, clock())
    assert source_status(left).state == "live"
    st = source_status(dual)
    assert st.state == "stale" and "right" in st.reason and "left" not in st.reason.split("sent")[0] and st.age_s > 3.0
    assert source_status(right).state == "stale"


def test_dual_evaluation_layout_and_roi_shift() -> None:
    from rcj_sim.vision.presets import build_default_smiley_graph

    g: VisionGraph = build_default_smiley_graph()
    left, right = bgr(80, 60), bgr(40, 30)  # the right camera is scaled to the left height
    res = evaluate_preview_dual(g, left, right)
    assert res.src.shape == (60, 160, 3) and res.right.shape[:2] == (60, 160)
    assert all(0 <= r["x0"] <= r["x1"] <= 160 for r in res.rois)


@pytest.fixture
def live(client: TestClient, engine: Engine):
    """A Live API state attached to the engine (no HTTP server needed: the sources only read the state)."""
    engine.live_state = LiveRunState()
    yield engine.live_state
    engine.live_state = None


def test_external_dual_frames_flow_and_evaluate_off_the_engine_thread(client: TestClient, engine: Engine, live: LiveRunState, monkeypatch) -> None:
    threads: list[str] = []
    real = vs_mod.evaluate_preview

    def spy(*a, **k):
        threads.append(threading.current_thread().name)
        return real(*a, **k)

    monkeypatch.setattr(vs_mod, "evaluate_preview", spy)
    import rcj_sim.vision.preview_service as ps

    monkeypatch.setattr(ps, "evaluate_preview", spy)  # evaluate_preview_dual calls it through the module
    set_source(client, "external.dual")
    assert sources(client)["external.dual"]["state"] == "unavailable"
    put(live, "left", bgr(80, 60, 50), time.monotonic())
    put(live, "right", bgr(80, 60, 150), time.monotonic())
    wait_for(lambda: sources(client)["external.dual"]["state"] == "live")
    p, ws = sub_out(client, first_tab(client))
    try:
        hdr, m, _img = frame_meta(p, pred=lambda m: m["role"] == "out")
        assert m["source"] == "external.dual" and (m["src_w"], m["src_h"]) == (160, 60)
        assert (hdr.width, hdr.height) == (160, 60)
        assert threads and all(t.startswith("vision") for t in threads) and "engine" not in threads
        # no new frame: no new evaluation
        p.drain(0.5)
        n = engine.vision.evals
        time.sleep(0.8)
        assert engine.vision.evals == n
        # a new frame: exactly one more
        put(live, "left", bgr(80, 60, 70), time.monotonic())
        engine.wake()
        wait_for(lambda: engine.vision.evals > n)
        time.sleep(0.5)
        assert engine.vision.evals == n + 1
    finally:
        ws.__exit__(None, None, None)
    set_source(client, "sim.left")


@pytest.mark.parametrize("side", ["left", "right"])
def test_external_single_side_shows_that_camera(client: TestClient, live: LiveRunState, side: str) -> None:
    set_source(client, f"external.{side}")
    put(live, side, bgr(96, 72), time.monotonic())
    p, ws = sub_out(client, first_tab(client))
    try:
        _h, m, _i = frame_meta(p, pred=lambda m: m["role"] == "out")
        assert m["source"] == f"external.{side}" and (m["src_w"], m["src_h"]) == (96, 72)
    finally:
        ws.__exit__(None, None, None)
    set_source(client, "sim.left")


def test_external_stale_frame_is_not_evaluated(client: TestClient, engine: Engine, live: LiveRunState) -> None:
    set_source(client, "external.left")
    put(live, "left", bgr(), time.monotonic() - 10.0)  # arrived 10 s ago
    info = sources(client)["external.left"]
    assert info["state"] == "stale" and not info["available"] and info["age_s"] > 3.0
    before = engine.vision.evals
    p, ws = sub_out(client, first_tab(client))
    try:
        p.drain(1.0)
        assert engine.vision.evals == before
    finally:
        ws.__exit__(None, None, None)
    set_source(client, "sim.left")


# -- sim dual -----------------------------------------------------------------------------------------------------


def test_sim_dual_shows_both_cameras_side_by_side(client: TestClient) -> None:
    set_source(client, "sim.dual")
    tab = first_tab(client)
    p, ws = sub_out(client, tab)
    try:
        p.send(t="stream.sub", key=tab["stream_src"], w=640, h=480)
        hdr, m, _img = frame_meta(p, pred=lambda m: m["role"] == "out")
        assert m["source"] == "sim.dual" and (m["src_w"], m["src_h"]) == (1280, 480) and hdr.width == 1280
        _h, ms, _i = frame_meta(p, pred=lambda m: m["role"] == "src")
        assert ms["w"] == 1280 and ms["boxes"] == []
    finally:
        ws.__exit__(None, None, None)
    set_source(client, "sim.left")
