"""Arena API (chunk A1): settings sections, commands, lights, lens, replay, state/map/maze, detection meta."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rcj_sim.core.sim_tick import CamDetection, DetectionResult, detection_wall_ok, signal_step
from rcj_sim.render.shaders import MAX_OVERHEAD_LIGHTS
from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine
from rcj_sim.server.paths import PathNotAllowed, resolve_allowed
from rcj_sim.server.settings import AppSettings, SettingsStore
from test_server_streams import WsProbe, decode, ws_session  # noqa: F401  (decode used by detection test)


def wait_for(pred: Callable[[], bool], timeout: float = 5.0, step: float = 0.02) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return False


@pytest.fixture
def client(engine: Engine, tmp_path: Path):
    """A TestClient on a fresh app (fresh default settings, applied to the shared engine)."""
    engine.input.release_all()
    with TestClient(create_app(engine, state_dir=tmp_path / "state")) as c:
        c.engine = engine  # type: ignore[attr-defined]
        c.state_dir = tmp_path / "state"  # type: ignore[attr-defined]
        c.post("/api/arena/robot/reset")
        c.post("/api/arena/robot/clear-map")
        yield c
    engine.input.release_all()


def live(engine: Engine, fn):
    return engine.call(fn).result(10)


# -- settings DTOs ---------------------------------------------------------------------------------------------


def test_dto_ranges_in_schema_and_validation(client: TestClient) -> None:
    schema = AppSettings.model_json_schema()
    defs = schema["$defs"]
    kp = defs["PidSettings"]["properties"]["kp"]
    assert kp["minimum"] == 0.5 and kp["maximum"] == 10.0 and kp["step"] == 0.05
    assert defs["DriveSettings"]["properties"]["manual_speed"]["unit"] == "m/s"
    assert defs["LightingSettings"]["properties"]["lights"]["maxItems"] == MAX_OVERHEAD_LIGHTS
    labels = defs["SceneSettings"]["properties"]["wall"]["enum_labels"]
    assert labels["white_plywood"] == "White-Painted 4K Plywood" and len(labels) == 4

    for bad in (
        {"arena": {"pid": {"kp": 99}}},
        {"arena": {"drive": {"manual_speed": 0.01}}},
        {"arena": {"signal": {"min_frames": 0}}},
        {"arena": {"lighting": {"exposure": 9}}},
        {"arena": {"lens": {"fov_deg": 10}}},
        {"arena": {"scene": {"wall": "nope"}}},
        {"arena": {"pid": {"unknown": 1}}},
        {"arena": {"sim_speed": 0.5}},
    ):
        assert client.patch("/api/settings", json=bad).status_code == 422, bad
    r = client.patch("/api/settings", json={"arena": {"pid": {"kp": 5.5}}})
    assert r.status_code == 200 and r.json()["arena"]["pid"]["kp"] == 5.5


def test_settings_applied_to_live_app(client: TestClient, engine: Engine) -> None:
    patch = {
        "arena": {
            "drive": {"manual_speed": 0.3, "target_speed": 0.25},
            "pid": {"kp": 6.0, "ki": 0.5, "kd": 1.0, "tof_noise_mm": 7.0, "steering_bias": 0.1, "motor_wobble": 0.2,
                    "wall_offset_cm": 2.0},
            "signal": {"enable": False, "min_frames": 3, "frame_window": 7, "blink_duration": 2.5},
            "lighting": {"exposure": 1.9, "shadow_softness": 2.5, "bounce_intensity": 0.9, "surface_noise": 0.4,
                         "led_left_brightness": 2.0, "led_right_brightness": 0.5, "led_falloff": 1.7,
                         "led_cone_deg": 120, "show_fixtures": False},
            "lens": {"fov_deg": 150, "k1": -0.1, "k2": 0.02, "k3": -0.01, "k4": 0.005, "cx_norm": 0.45,
                     "cy_norm": 0.55, "circular_mask": True},
            "scene": {"wall": "plaster", "alu": "black_anodized", "floor": "scuffed_white"},
            "sim_speed": 4,
            "show_debug_rays": False,
        }
    }
    assert client.patch("/api/settings", json=patch).status_code == 200

    def snapshot(app):
        r = app.robot
        return dict(
            pid=(r.pid.manual_speed, r.pid.target_speed, r.pid.kp, r.pid.ki, r.pid.kd, r.pid.sensor_noise_mm,
                 r.pid.steering_bias, r.pid.wobble_amp, r.pid.wall_offset_cm),
            sig=(r.victim_signal.cfg.enabled, r.victim_signal.cfg.min_same_frames, r.victim_signal.cfg.window_frames,
                 r.victim_signal.cfg.blink_duration_s),
            light=(app.lighting.exposure, app.lighting.shadow_softness, app.lighting.bounce_intensity,
                   app.lighting.surface_noise, app.lighting.led_left_brightness, app.lighting.led_right_brightness,
                   app.lighting.led_falloff, app.lighting.led_cone_deg, app.lighting.show_light_fixtures),
            lens=(app.fisheye.fov_deg, app.fisheye.k1, app.fisheye.k4, app.fisheye.cx_norm, app.fisheye.circular_mask),
            presets=(engine.arena.view.wall_preset_idx, engine.arena.view.alu_preset_idx,
                     engine.arena.view.floor_preset_idx),
            wall_mat=app.wall_item.material is app.get_wall_mat(3),
            speed=engine.sim_speed, rays=engine.arena.view.show_debug_rays,
        )

    assert wait_for(lambda: live(engine, snapshot)["speed"] == 4)
    s = live(engine, snapshot)
    assert s["pid"] == (0.3, 0.25, 6.0, 0.5, 1.0, 7.0, 0.1, 0.2, 2.0)
    assert s["sig"] == (False, 3, 7, 2.5)
    assert s["light"] == (1.9, 2.5, 0.9, 0.4, 2.0, 0.5, 1.7, 120, False)
    assert s["lens"] == (150, -0.1, 0.005, 0.45, True)
    assert s["presets"] == (3, 3, 2) and s["wall_mat"] and s["rays"] is False
    # back to defaults via null
    client.patch("/api/settings", json={"arena": {"pid": None, "lighting": None, "lens": None, "scene": None,
                                                  "drive": None, "signal": None, "sim_speed": None,
                                                  "show_debug_rays": None}})
    assert wait_for(lambda: live(engine, snapshot)["pid"][2] == 4.2)
    s = live(engine, snapshot)
    assert s["light"][0] == 1.15 and s["lens"][0] == 160 and s["presets"] == (0, 0, 0) and s["sig"][0] is True


def test_settings_persist(client: TestClient) -> None:
    client.patch("/api/settings", json={"arena": {"lighting": {"exposure": 2.0}, "scene": {"floor": "glossy_white"}}})
    path = client.state_dir / "settings.json"  # type: ignore[attr-defined]
    assert wait_for(path.exists, 3.0)
    assert wait_for(lambda: json.loads(path.read_text())["arena"]["lighting"]["exposure"] == 2.0, 3.0)
    reloaded = SettingsStore(path).get()
    assert reloaded.arena.lighting.exposure == 2.0 and reloaded.arena.scene.floor == "glossy_white"


def test_lighting_patch_over_ws_triggers_rerender(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="stream.sub", key="arena.main", w=320, h=200)
        assert p.frame(5.0) is not None
        time.sleep(0.4)
        p.drain(0.4)
        before = engine.arena.render_counts["arena.main"]
        p.send(t="patch", path="arena.lighting.exposure", value=2.3)
        assert p.frame(5.0) is not None  # a new frame without any forced request
        assert engine.arena.render_counts["arena.main"] > before
        p.drain(0.3)
        p.send(t="patch", path="arena.lighting.lights", value=[{"intensity": 5.0}])
        assert p.frame(5.0) is not None


# -- lights ----------------------------------------------------------------------------------------------------


def test_lights_add_remove(client: TestClient, engine: Engine) -> None:
    r = client.post("/api/arena/lights")
    assert r.status_code == 200 and len(r.json()["lights"]) == 2
    assert r.json()["lights"][1]["intensity"] == 2.4
    assert wait_for(lambda: live(engine, lambda a: len(a.lighting.overhead_lights)) == 2)
    r = client.post("/api/arena/lights", json={"intensity": 1.0, "kelvin": 3000, "offset_x": 0.2})
    assert r.json()["lights"][2]["kelvin"] == 3000
    while len(client.get("/api/settings").json()["arena"]["lighting"]["lights"]) < MAX_OVERHEAD_LIGHTS:
        assert client.post("/api/arena/lights").status_code == 200
    assert client.post("/api/arena/lights").status_code == 409
    assert client.post("/api/arena/lights", json={"intensity": 99}).status_code in (409, 422)
    r = client.delete("/api/arena/lights/1")
    assert r.status_code == 200 and len(r.json()["lights"]) == MAX_OVERHEAD_LIGHTS - 1
    assert wait_for(lambda: live(engine, lambda a: len(a.lighting.overhead_lights)) == MAX_OVERHEAD_LIGHTS - 1)
    assert client.delete("/api/arena/lights/99").status_code == 404
    while len(client.get("/api/settings").json()["arena"]["lighting"]["lights"]) > 1:
        assert client.delete("/api/arena/lights/0").status_code == 200
    assert client.delete("/api/arena/lights/0").status_code == 409
    # merge-patch on the array works too (replaces it)
    r = client.patch("/api/settings", json={"arena": {"lighting": {"lights": [{"enabled": False}, {"height": 2.0}]}}})
    assert [x["enabled"] for x in r.json()["arena"]["lighting"]["lights"]] == [False, True]
    assert client.patch("/api/settings", json={"arena": {"lighting": {"lights": []}}}).status_code == 422


# -- lens ------------------------------------------------------------------------------------------------------


def test_lens_load_save_reset(client: TestClient, engine: Engine) -> None:
    d: Path = client.state_dir  # type: ignore[attr-defined]
    d.mkdir(parents=True, exist_ok=True)
    calib = {"fov_deg": 170.0, "image_size": [640, 480], "K": [[300.0, 0, 330.0], [0, 300.0, 230.0], [0, 0, 1]],
             "D": [-0.05, 0.01, -0.002, 0.0005]}
    (d / "calib.json").write_text(json.dumps(calib))
    r = client.post("/api/arena/lens/load", json={"path": str(d / "calib.json")})
    assert r.status_code == 200
    lens = r.json()["lens"]
    assert lens["fov_deg"] == 170.0 and lens["k1"] == -0.05 and abs(lens["cx_norm"] - 330 / 640) < 1e-6
    assert client.get("/api/settings").json()["arena"]["lens"]["fov_deg"] == 170.0  # persisted in settings
    assert wait_for(lambda: live(engine, lambda a: a.fisheye.fov_deg) == 170.0)  # applied on the engine

    r = client.post("/api/arena/lens/save", json={"path": str(d / "out" / "saved.json")})
    assert r.status_code == 200
    saved = json.loads((d / "out" / "saved.json").read_text())
    assert saved["fov_deg"] == 170.0 and saved["D"][0] == -0.05

    r = client.post("/api/arena/lens/reset")
    assert r.status_code == 200 and r.json()["lens"]["fov_deg"] == 160.0
    assert wait_for(lambda: live(engine, lambda a: a.fisheye.fov_deg) == 160.0)

    assert client.post("/api/arena/lens/load", json={"path": str(d / "missing.json")}).status_code == 404
    (d / "bad.json").write_text("{nope")
    assert client.post("/api/arena/lens/load", json={"path": str(d / "bad.json")}).status_code == 422
    (d / "wild.json").write_text(json.dumps({"fov_deg": 999}))
    assert client.post("/api/arena/lens/load", json={"path": str(d / "wild.json")}).status_code == 422


def test_lens_paths_are_allowlisted(client: TestClient, tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    assert client.post("/api/arena/lens/load", json={"path": str(outside)}).status_code == 403
    assert client.post("/api/arena/lens/save", json={"path": str(outside)}).status_code == 403
    assert client.post("/api/arena/lens/load", json={"path": "/etc/passwd"}).status_code == 403
    assert client.post("/api/arena/lens/load", json={"path": "../../../etc/passwd"}).status_code == 403
    # repo-relative paths under assets/ resolve (the file just does not exist)
    assert client.post("/api/arena/lens/load", json={"path": "assets/does_not_exist.json"}).status_code == 404
    assert client.post("/api/arena/lens/load", json={"path": ""}).status_code == 422


def test_resolve_allowed_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret").mkdir()
    (root / "link").symlink_to(tmp_path / "secret")
    assert resolve_allowed("a.json", [root]) == (root / "a.json").resolve()
    with pytest.raises(PathNotAllowed):
        resolve_allowed("link/x.json", [root])
    with pytest.raises(PathNotAllowed):
        resolve_allowed("a.json", [])


# -- robot / camera commands -----------------------------------------------------------------------------------


def test_robot_commands(client: TestClient, engine: Engine) -> None:
    r = client.post("/api/arena/robot/auto", json={"on": True})
    assert r.json()["on"] is True and live(engine, lambda a: a.robot.auto_explore)
    assert client.post("/api/arena/robot/auto").json()["on"] is False  # empty body toggles
    assert client.post("/api/arena/robot/auto", json={"on": False}).json()["on"] is False

    assert client.post("/api/arena/robot/pose", json={"x": 0.75, "z": 0.45, "yaw": 1.0}).status_code == 200
    x, z, yaw = live(engine, lambda a: (a.robot.x, a.robot.z, a.robot.yaw_rad))
    assert (x, z) == (0.75, 0.45) and abs(yaw - 1.0) < 1e-9
    assert client.post("/api/arena/robot/pose", json={"x": "a"}).status_code == 422

    assert client.post("/api/arena/robot/reset").status_code == 200
    sx, sz = live(engine, lambda a: a.maze.tile_center_xz(a.maze.spawn.col, a.maze.spawn.row))
    assert live(engine, lambda a: (a.robot.x, a.robot.z)) == (sx, sz)

    client.post("/api/arena/robot/auto", json={"on": True})
    assert wait_for(lambda: live(engine, lambda a: len(a.robot.visited_tiles)) > 0, 8.0)
    assert client.post("/api/arena/robot/clear-map").status_code == 200
    assert live(engine, lambda a: len(a.robot.visited_tiles) + len(a.robot.mapped_victims)) <= 1
    client.post("/api/arena/robot/auto", json={"on": False})


def test_robot_blink_trigger(client: TestClient, engine: Engine) -> None:
    assert client.post("/api/arena/robot/blink", json={"label": "bogus"}).status_code == 422
    assert client.post("/api/arena/robot/blink").status_code == 200
    sig = live(engine, lambda a: (a.robot.victim_signal.signaling, a.robot.victim_signal.signal_label))
    assert sig == (True, "happy")
    state = client.get("/api/arena/state").json()
    assert state["victims"]["signaling"] is True and state["victims"]["reported"] >= 1 and state["victims"]["timer_s"] > 0
    client.patch("/api/settings", json={"arena": {"signal": {"enable": False}}})
    assert wait_for(lambda: not live(engine, lambda a: a.robot.victim_signal.signaling))
    assert client.post("/api/arena/robot/blink").status_code == 409


def test_blink_runs_out_and_stops_animating(client: TestClient, engine: Engine) -> None:
    client.patch("/api/settings", json={"arena": {"signal": {"blink_duration": 1.0}}})
    assert wait_for(lambda: live(engine, lambda a: a.robot.victim_signal.cfg.blink_duration_s) == 1.0)
    client.post("/api/arena/robot/blink")
    assert wait_for(lambda: not live(engine, lambda a: a.robot.victim_signal.signaling), 6.0)


def test_camera_and_sim_speed(client: TestClient, engine: Engine) -> None:
    assert client.post("/api/arena/camera/follow", json={"on": True}).json()["on"] is True
    assert wait_for(lambda: engine.arena.view.follow_robot is True)
    assert client.post("/api/arena/camera/follow").json()["on"] is False  # toggle
    client.post("/api/arena/camera/follow", json={"on": True})
    live(engine, lambda a: setattr(a.orbit, "distance", 9.0))
    assert client.post("/api/arena/camera/center").status_code == 200
    assert client.get("/api/settings").json()["arena"]["follow_robot"] is False
    cols, tile, dist = live(engine, lambda a: (a.maze.cols, a.maze.settings.tile_size_m, a.orbit.distance))
    assert dist < 9.0
    tx = live(engine, lambda a: float(a.orbit.target[0]))
    assert abs(tx - cols * tile * 0.5) < 1e-4

    assert client.post("/api/arena/sim-speed", json={"speed": 6}).json()["speed"] == 6
    assert wait_for(lambda: engine.sim_speed == 6)
    assert client.post("/api/arena/sim-speed", json={"speed": 0}).status_code == 422
    assert client.post("/api/arena/sim-speed", json={"speed": 99}).status_code == 422
    client.post("/api/arena/sim-speed", json={"speed": 1})


# -- replay ----------------------------------------------------------------------------------------------------


def _frames(n: int = 5) -> list[dict]:
    return [{"sim_time_s": i * 0.15, "x": 0.15 + 0.05 * i, "y": 0.0, "z": 0.15, "yaw_rad": 0.0} for i in range(n)]


def test_replay_controls(client: TestClient, engine: Engine) -> None:
    st = client.get("/api/arena/replay").json()
    assert st["loaded"] is False and st["length"] == 0
    for ep in ("play", "pause"):
        assert client.post(f"/api/arena/replay/{ep}").status_code == 409
    assert client.post("/api/arena/replay/seek", json={"idx": 1}).status_code == 409
    assert client.post("/api/arena/replay", json={"frames": []}).status_code == 422

    st = client.post("/api/arena/replay", json={"frames": _frames()}).json()
    assert st["loaded"] and st["length"] == 5 and st["idx"] == 0 and not st["playing"]
    st = client.post("/api/arena/replay/seek", json={"idx": 3}).json()
    assert st["idx"] == 3 and abs(st["time_s"] - 0.45) < 1e-9
    assert abs(live(engine, lambda a: a.robot.x) - 0.30) < 1e-9
    assert client.post("/api/arena/replay/seek", json={"idx": 99}).json()["idx"] == 4
    st = client.post("/api/arena/replay/play").json()
    assert st["playing"] and st["idx"] == 0  # restarts from the beginning when at the end
    assert wait_for(lambda: not client.get("/api/arena/replay").json()["playing"], 8.0)  # runs to the end and stops
    assert client.get("/api/arena/replay").json()["idx"] == 4
    client.post("/api/arena/replay/play")
    assert client.post("/api/arena/replay/pause").json()["playing"] is False
    state = client.get("/api/arena/state").json()
    assert state["sim"]["replay_len"] == 5
    assert client.delete("/api/arena/replay").json()["loaded"] is False


# -- state / map / maze ----------------------------------------------------------------------------------------


def test_state_map_maze_snapshots(client: TestClient, engine: Engine) -> None:
    s = client.get("/api/arena/state").json()
    assert set(s["tof"]) == {"front_left", "front_right", "left_front", "left_rear", "right_front", "right_rear", "back"}
    assert {"x", "y", "z", "yaw_deg"} <= set(s["pose"]) and "state" in s["nav"] and "auto" in s["nav"]
    assert s["coverage"]["total"] > 0 and {"visited", "pct"} <= set(s["coverage"])
    assert {"mapped", "signaling", "reported", "timer_s", "label"} <= set(s["victims"])
    assert {"speed", "replay_idx", "replay_len", "replay_playing"} <= set(s["sim"])

    m = client.get("/api/arena/map").json()
    assert m["cols"] > 0 and m["rows"] > 0 and m["floors"] >= 1 and m["tile_size_m"] == 0.3
    assert m["visited"] == [] and m["walls"] == [] and m["victims"] == [] and len(m["start"]) == 3

    maze = client.get("/api/arena/maze")
    assert maze.status_code == 200
    doc = maze.json()
    assert doc["format_version"] and doc["environment"]["floors"] and doc["environment"]["start_tile"]


def test_maze_doc_round_trips(client: TestClient, tmp_path: Path) -> None:
    from rcj_sim.core.maze_schema import load_maze

    p = tmp_path / "m.rcjmaze.json"
    p.write_text(json.dumps(client.get("/api/arena/maze").json()))
    maze = load_maze(p)
    assert maze.cols > 0 and len(maze.victims) > 0


def test_map_topic_only_on_change(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="sub", topic="arena.map")
        first = _topic(p, "arena.map")
        assert first is not None and first["visited"] == []
        assert _topic(p, "arena.map", 0.6) is None  # nothing changed -> nothing published
        p.send(t="input.auto", auto=True)
        got = None
        end = time.time() + 12
        while time.time() < end and not (got and got["visited"]):
            got = _topic(p, "arena.map", 1.0) or got
        p.send(t="input.auto", auto=False)
        assert got is not None and got["visited"]
        assert got["maze_rev"] == first["maze_rev"]
        # ToF-mapped walls show up as bit masks
        end = time.time() + 12
        while time.time() < end and not got["walls"]:
            p.send(t="input.auto", auto=True)
            got = _topic(p, "arena.map", 1.0) or got
        p.send(t="input.auto", auto=False)
        assert got["walls"] and all(1 <= w[3] <= 15 and len(w) == 4 for w in got["walls"])
        p.send(t="input.reset")


def test_state_topic_has_drive_fields(engine: Engine) -> None:
    with ws_session(engine) as p:
        p.send(t="sub", topic="arena.state")
        st = _topic(p, "arena.state")
        assert st is not None and st["sim"]["speed"] == engine.sim_speed and st["victims"]["timer_s"] >= 0


def _topic(p: WsProbe, name: str, timeout: float = 5.0) -> dict | None:
    end = time.time() + timeout
    while time.time() < end:
        m = p.next(max(0.01, end - time.time()), "txt")
        if m and m.get("t") == "topic" and m.get("name") == name:
            return m["data"]
    return None


# -- detection meta on cam frames ------------------------------------------------------------------------------


def test_cam_frame_carries_detection_meta(client: TestClient, engine: Engine) -> None:
    # sample_maze: happy smiley on the north wall of tile (1, 0); facing it with the left camera (yaw 90 deg)
    assert client.post("/api/arena/robot/pose", json={"x": 0.45, "z": 0.15, "yaw": math.radians(90)}).status_code == 200
    with ws_session(engine) as p:
        p.send(t="stream.sub", key="arena.cam.left", w=640, h=480)
        p.send(t="stream.sub", key="arena.cam.right", w=640, h=480)
        got = {}
        end = time.time() + 15
        while time.time() < end and "left" not in got:
            fr = p.frame(1.0)
            if fr is None:
                continue
            hdr, meta, _payload = fr
            if hdr.flags & 0b100 and meta:  # b2: has_meta
                m = json.loads(meta)
                got[m["cam"]] = m
        assert "left" in got, "no detection meta arrived on the left cam"
        m = got["left"]
        assert m["kind"] == "detection" and m["w"] == 640 and m["h"] == 480 and m["ms"] >= 0
        assert len(m["boxes"]) >= 1
        b = m["boxes"][0]
        assert 0 <= b["x0"] < b["x1"] <= 640 and 0 <= b["y0"] < b["y1"] <= 480


def test_detection_rate_limited_to_65ms(client: TestClient, engine: Engine) -> None:
    det = engine.detection
    with ws_session(engine) as p:
        p.send(t="stream.sub", key="arena.cam.left", w=640, h=480)
        p.frame(5.0)
        client.post("/api/arena/robot/auto", json={"on": True})
        r0, t0 = det.runs, time.time()
        time.sleep(2.0)
        runs, dt = det.runs - r0, time.time() - t0
        client.post("/api/arena/robot/auto", json={"on": False})
        from rcj_sim.core.sim_tick import DETECTION_PERIOD_S

        assert runs >= 1
        assert runs <= dt / DETECTION_PERIOD_S + 2, f"{runs} detections in {dt:.2f}s"


def test_no_detection_when_idle_and_unobserved(client: TestClient, engine: Engine) -> None:
    time.sleep(0.3)
    r0 = engine.detection.runs
    time.sleep(0.6)
    assert engine.detection.runs == r0


# -- left/right wall check (APP_AUDIT item 10) -----------------------------------------------------------------


class _Robot:
    def __init__(self, left: bool, right: bool) -> None:
        self.left, self.right = left, right
        self.x, self.y, self.z = 0.45, 0.0, 0.15
        self.recorded: list[tuple] = []
        self.victim_signal = SimpleNamespace(
            cfg=SimpleNamespace(enabled=True), updates=[], update=lambda *a, **k: self.victim_signal.updates.append((a, k))
        )

    def has_left_wall(self) -> bool:
        return self.left

    def has_right_wall(self) -> bool:
        return self.right

    def record_mapped_victim(self, cam, label, sub_label="", conf=1.0, **_geometry):
        self.recorded.append((cam, label, conf))


def _app(robot: _Robot) -> SimpleNamespace:
    maze = SimpleNamespace(settings=SimpleNamespace(tile_size_m=0.3, wall_height_m=0.15), cols=4, rows=4)
    return SimpleNamespace(robot=robot, maze=maze)


def _result(cam: str, det=("happy", 0.9)) -> DetectionResult:
    return DetectionResult(CamDetection("left"), CamDetection("right"), det, cam, "")


def test_detection_wall_ok_uses_matching_side() -> None:
    r = _Robot(left=True, right=False)
    assert detection_wall_ok(r, "left") is True and detection_wall_ok(r, "right") is False
    r = _Robot(left=False, right=True)
    assert detection_wall_ok(r, "left") is False and detection_wall_ok(r, "right") is True


def test_left_camera_victim_needs_left_wall_not_right() -> None:
    # left wall only: a left-camera detection must count (the old code checked the right wall and dropped it)
    r = _Robot(left=True, right=False)
    signal_step(_app(r), _result("left"), 0.1)
    assert r.recorded == [("left", "happy", 0.9)]
    (args, kwargs), = r.victim_signal.updates
    assert kwargs["wall_ok"] is True and args[2] == ("happy", 0.9)
    # right wall only: the same left detection is rejected
    r = _Robot(left=False, right=True)
    signal_step(_app(r), _result("left"), 0.1)
    assert r.recorded == [] and r.victim_signal.updates[0][1]["wall_ok"] is False
    # and mirrored for the right camera
    r = _Robot(left=False, right=True)
    signal_step(_app(r), _result("right"), 0.1)
    assert r.recorded == [("right", "happy", 0.9)]
    r = _Robot(left=True, right=False)
    signal_step(_app(r), _result("right"), 0.1)
    assert r.recorded == []


def test_signal_step_disabled_is_noop() -> None:
    r = _Robot(left=True, right=True)
    r.victim_signal.cfg.enabled = False
    signal_step(_app(r), _result("left"), 0.1)
    assert r.recorded == [] and r.victim_signal.updates == []
