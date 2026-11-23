"""Robot calibration API (chunk G3): capture/clear against a fake CM5 on 127.0.0.1, the calibration run job (success,
failure, cancel), apply to ``arena.lens`` with a re-render. No SSH is possible (the ssh transport is a recording fake)
and no host other than 127.0.0.1 is ever configured."""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fake_cm5 import FakeCM5, make_board_jpeg
from fastapi.testclient import TestClient
from synth_boards import make_set

from rcj_sim.hardware.calibration import Board, calibrate
from rcj_sim.server.app import create_app
from rcj_sim.server.engine import Engine


class FakeSsh:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __call__(self, target: str, cmd: str, *, timeout: float = 0.0):
        self.calls.append((target, cmd))
        return subprocess.CompletedProcess([], 0, "", "")


def wait_for(cond, timeout: float = 10.0, step: float = 0.03):
    end = time.time() + timeout
    while time.time() < end:
        v = cond()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("condition not met in time")


def wait_job(c: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    return wait_for(lambda: (j := c.get(f"/api/jobs/{job_id}").json())["state"] in ("succeeded", "failed", "cancelled") and j, timeout)


def jpeg_of(path: Path) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.imread(str(path)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def views(tmp_path_factory) -> list[bytes]:
    """12 JPEGs of a 9x6 board seen through a known fisheye (fx=fy=200, c=(326, 236))."""
    d = tmp_path_factory.mktemp("views")
    make_set(d, 12, model="fisheye")
    return [jpeg_of(p) for p in sorted(d.glob("board_*.png"))]


@pytest.fixture
def cm5():
    with FakeCM5(jpeg=make_board_jpeg(9, 6)) as f:
        yield f


@pytest.fixture
def ssh() -> FakeSsh:
    return FakeSsh()


@pytest.fixture
def client(engine: Engine, ssh: FakeSsh, cm5: FakeCM5, tmp_path: Path):
    app = create_app(engine, state_dir=tmp_path / "state", runs_dir=tmp_path / "runs", robot_ssh=ssh)
    with TestClient(app) as c:
        c.cm5, c.ssh, c.tmp, c.app = cm5, ssh, tmp_path, app  # type: ignore[attr-defined]
        c.runs = app.state.runs  # type: ignore[attr-defined]
        yield c
    assert ssh.calls == []  # nothing here ever uses SSH


def configure(c: TestClient) -> None:
    r = c.patch("/api/settings", json={"robot": {"connection": {"host": "127.0.0.1", "calib_port": c.cm5.port}}})
    assert r.status_code == 200, r.text


def capture_all(c: TestClient, jpegs: list[bytes]) -> None:
    for j in jpegs:
        c.cm5.jpeg = j
        r = c.post("/api/robot/calib/capture")
        assert r.status_code == 200, r.text


# -- capture / clear -----------------------------------------------------------------------------------------------


def test_fresh_server_has_empty_set_and_never_contacts_the_robot(client: TestClient, cm5: FakeCM5) -> None:
    s = client.get("/api/robot/calib/status").json()
    assert s["count"] == 0 and s["camera"] == 0 and s["board_matches"] is True and s["run_active"] is False
    assert s["configured_board"] == {"cols": 9, "rows": 6, "square_mm": 25.0} and s["model"] == "fisheye"
    assert client.post("/api/robot/calib/capture").status_code == 409  # no host configured
    assert client.post("/api/robot/calib/run").status_code == 409  # fewer than 3 images
    assert cm5.counts == {}


def test_capture_stores_lossless_png_and_clear_removes_it(client: TestClient, cm5: FakeCM5) -> None:
    configure(client)
    r = client.post("/api/robot/calib/capture")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["file"] == "board_000.png" and body["count"] == 1 and body["found"] is True and body["image_size"] == [480, 360]
    d = client.tmp / "state" / "calib_boards" / "cam0"
    assert (d / "board_000.png").is_file() and json.loads((d / "set.json").read_text())["image_size"] == [480, 360]
    assert cm5.count("/frame.yuv") == 1 and cm5.count("/frame.jpg") == 1  # lossless first, JPEG fallback
    assert client.post("/api/robot/calib/capture").json()["file"] == "board_001.png"
    s = client.get("/api/robot/calib/status").json()
    assert s["count"] == 2 and s["board"] == {"cols": 9, "rows": 6, "square_mm": 25.0} and s["image_size"] == [480, 360]
    r = client.post("/api/robot/calib/clear")
    assert r.status_code == 200 and r.json() == {"removed": 2, "count": 0}
    assert client.get("/api/robot/calib/status").json()["count"] == 0 and not (d / "set.json").exists()


def test_capture_prefers_the_lossless_yuv_frame(client: TestClient, cm5: FakeCM5) -> None:
    configure(client)
    img = cv2.imdecode(np.frombuffer(make_board_jpeg(9, 6), np.uint8), cv2.IMREAD_COLOR)
    i420 = cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420)
    cm5.yuv = (img.shape[1], img.shape[0], i420.tobytes())
    cm5.jpeg = b"not used"
    r = client.post("/api/robot/calib/capture")
    assert r.status_code == 200, r.text
    assert cm5.count("/frame.yuv") == 1 and cm5.count("/frame.jpg") == 0


def test_capture_needs_a_detected_board_unless_forced(client: TestClient, cm5: FakeCM5) -> None:
    configure(client)
    from fake_cm5 import make_jpeg

    cm5.jpeg = make_jpeg()
    r = client.post("/api/robot/calib/capture")
    assert r.status_code == 409 and "not detected" in r.json()["detail"]
    assert client.get("/api/robot/calib/status").json()["count"] == 0
    r = client.post("/api/robot/calib/capture", json={"force": True})
    assert r.status_code == 200 and r.json()["found"] is False and r.json()["count"] == 1


def test_capture_robot_unreachable_or_without_frame_is_502(client: TestClient, cm5: FakeCM5) -> None:
    configure(client)
    cm5.frame_status = 503
    assert client.post("/api/robot/calib/capture").status_code == 502
    cm5.frame_status = 200
    from fake_cm5 import closed_port

    assert client.patch("/api/settings", json={"robot": {"connection": {"calib_port": closed_port()}}}).status_code == 200
    assert client.post("/api/robot/calib/capture").status_code == 502
    assert client.get("/api/robot/calib/status").json()["count"] == 0


def test_set_never_mixes_boards_or_resolutions(client: TestClient, cm5: FakeCM5) -> None:
    configure(client)
    assert client.post("/api/robot/calib/capture").status_code == 200
    # another resolution from the robot
    cm5.jpeg = make_board_jpeg(9, 6, sq=50)
    r = client.post("/api/robot/calib/capture")
    assert r.status_code == 409 and "clear the set before changing the resolution" in r.json()["detail"]
    # another board configured
    cm5.jpeg = make_board_jpeg(9, 6)
    assert client.patch("/api/settings", json={"robot": {"calib_board": {"cols": 8}}}).status_code == 200
    r = client.post("/api/robot/calib/capture")
    assert r.status_code == 409 and "9x6 board" in r.json()["detail"]
    assert client.get("/api/robot/calib/status").json()["board_matches"] is False
    assert client.post("/api/robot/calib/run").status_code == 409
    before = cm5.count("/frame.jpg") + cm5.count("/frame.yuv")
    client.post("/api/robot/calib/capture")
    assert cm5.count("/frame.jpg") + cm5.count("/frame.yuv") == before  # refused before touching the robot
    assert client.post("/api/robot/calib/clear").json()["removed"] == 1
    assert client.post("/api/robot/calib/capture").status_code == 409  # 8x6 not in the picture
    assert client.get("/api/robot/calib/status").json()["board_matches"] is True


def test_cameras_have_separate_sets(client: TestClient) -> None:
    configure(client)
    assert client.post("/api/robot/calib/capture").status_code == 200
    assert client.patch("/api/settings", json={"robot": {"calib": {"camera": 1}}}).status_code == 200
    assert client.get("/api/robot/calib/status").json()["count"] == 0
    assert client.post("/api/robot/calib/capture").json()["file"] == "board_000.png"
    assert (client.tmp / "state" / "calib_boards" / "cam0" / "board_000.png").is_file()
    assert (client.tmp / "state" / "calib_boards" / "cam1" / "board_000.png").is_file()


# -- the run job -----------------------------------------------------------------------------------------------------


def test_run_succeeds_with_run_record_metrics_and_artifact(client: TestClient, views: list[bytes]) -> None:
    configure(client)
    capture_all(client, views)
    r = client.post("/api/robot/calib/run")
    assert r.status_code == 200, r.text
    info = r.json()
    assert info["kind"] == "calib" and info["executor"] == "thread" and info["run_id"]
    job = wait_job(client, info["id"])
    assert job["state"] == "succeeded", job
    run = client.get(f"/api/runs/{job['run_id']}").json()
    assert run["kind"] == "calib" and run["status"] == "succeeded"
    s = run["summary"]
    assert s["model"] == "fisheye" and s["used"] == 12 and s["total"] == 12 and s["rms_px"] < 1.5
    assert s["fx"] == pytest.approx(200, rel=0.05) and abs(s["cx"] - 326) < 6 and abs(s["cy"] - 236) < 6
    # the run records exactly which images it used
    imgs = run["inputs"]["images"]
    d = client.tmp / "state" / "calib_boards" / "cam0"
    assert [i["name"] for i in imgs] == [f"board_{i:03d}.png" for i in range(12)]
    assert imgs[0]["sha256"] == hashlib.sha256((d / "board_000.png").read_bytes()).hexdigest()
    assert run["inputs"]["board"] == {"cols": 9, "rows": 6, "square_mm": 25.0} and run["inputs"]["image_size"] == [640, 480]
    art = client.get(f"/api/runs/{job['run_id']}/artifacts/calibration.json").json()
    assert art["model"] == "fisheye" and art["image_size"] == [640, 480] and art["used_frames"] == 12
    metrics = client.get(f"/api/runs/{job['run_id']}/metrics").json()
    assert metrics is not None
    assert client.get("/api/robot/calib/status").json()["run_active"] is False


def test_run_failure_is_a_failed_job_and_run(client: TestClient, cm5: FakeCM5) -> None:
    configure(client)
    from fake_cm5 import make_jpeg

    cm5.jpeg = make_jpeg()
    for _ in range(3):
        assert client.post("/api/robot/calib/capture", json={"force": True}).status_code == 200
    job = wait_job(client, client.post("/api/robot/calib/run").json()["id"])
    assert job["state"] == "failed" and "only 0 of 3 images show the 9x6 board" in job["error"]
    run = client.get(f"/api/runs/{job['run_id']}").json()
    assert run["status"] == "failed" and "artifacts" not in run["summary"]
    assert client.get(f"/api/runs/{job['run_id']}/artifacts/calibration.json").status_code == 404
    assert client.get("/api/robot/calib/status").json()["run_active"] is False  # the set is usable again
    assert client.post("/api/robot/calib/clear").status_code == 200


def test_run_cancel_and_set_is_locked_while_running(client: TestClient, views: list[bytes], monkeypatch: pytest.MonkeyPatch) -> None:
    configure(client)
    capture_all(client, views[:4])
    entered = threading.Event()

    def slow(image_dir, board, model, *, files, on_progress, should_cancel, **_kw):
        from rcj_sim.hardware.calibration import CalibCancelled

        entered.set()
        while not should_cancel():
            time.sleep(0.01)
        raise CalibCancelled()

    monkeypatch.setattr("rcj_sim.server.robot_calib.calibrate", slow)
    info = client.post("/api/robot/calib/run").json()
    assert entered.wait(5)
    assert client.get("/api/robot/calib/status").json()["run_active"] is True
    assert client.post("/api/robot/calib/run").status_code == 409  # one run at a time
    assert client.post("/api/robot/calib/clear").status_code == 409
    assert client.post("/api/robot/calib/capture").status_code == 409
    assert client.post(f"/api/jobs/{info['id']}/cancel").status_code == 200
    job = wait_job(client, info["id"])
    assert job["state"] == "cancelled"
    assert client.get(f"/api/runs/{job['run_id']}").json()["status"] == "cancelled"
    assert client.get("/api/robot/calib/status").json()["count"] == 4
    assert client.post("/api/robot/calib/capture").status_code == 200  # unlocked again


# -- apply -----------------------------------------------------------------------------------------------------------


def run_calibration(c: TestClient, views: list[bytes]) -> str:
    capture_all(c, views)
    job = wait_job(c, c.post("/api/robot/calib/run").json()["id"])
    assert job["state"] == "succeeded", job
    c.post("/api/robot/calib/clear")
    return job["run_id"]


def lens_of(engine: Engine) -> tuple:
    f = engine.call(lambda a: a.fisheye).result(5)
    return (f.fov_deg, f.k1, f.k2, f.k3, f.k4, f.cx_norm, f.cy_norm, f.fx_norm, f.fy_norm, f.aspect_ratio, f.circular_mask)


def test_apply_updates_arena_lens_and_rerenders(client: TestClient, engine: Engine, views: list[bytes], tmp_path: Path) -> None:
    configure(client)
    run_id = run_calibration(client, views)
    lens_file = tmp_path / "my_lens.json"
    lens_file.write_text('{"keep": "me"}')
    before = client.get("/api/settings").json()["arena"]["lens"]
    renders = engine.arena.rig_renders
    r = client.post("/api/robot/calib/apply", json={"run_id": run_id})
    assert r.status_code == 200, r.text
    out = r.json()
    art = json.loads((client.tmp / "runs" / run_id / "artifacts" / "calibration.json").read_text())
    lens = out["lens"]
    assert out["run_id"] == run_id and out["rerendered"] is True and out["lens_file_written"] is False
    assert out["rms_px"] == pytest.approx(art["rms_px"]) and out["fov_deg"] == pytest.approx(art["fov_deg"])
    assert lens["k1"] == pytest.approx(art["D"][0]) and lens["fov_deg"] == pytest.approx(art["fov_deg"])
    assert lens["fx_norm"] == pytest.approx(art["K"][0][0] / 640) and lens["cx_norm"] == pytest.approx(art["K"][0][2] / 640)
    assert lens != before
    # persisted setting == live engine lens
    assert client.get("/api/settings").json()["arena"]["lens"] == lens
    live = lens_of(engine)
    assert live[0] == pytest.approx(lens["fov_deg"]) and live[1] == pytest.approx(lens["k1"]) and live[7] == pytest.approx(lens["fx_norm"])
    # the arena cameras re-render with the new lens
    engine.call(lambda a: engine.arena.ensure_rig(a)).result(30)
    assert engine.arena.rig_renders > renders
    assert lens_file.read_text() == '{"keep": "me"}'  # no lens file is ever written by apply


def test_apply_uses_the_run_it_names_not_the_latest(client: TestClient, engine: Engine, views: list[bytes]) -> None:
    configure(client)
    first = run_calibration(client, views)
    second = run_calibration(client, views[:8])  # a newer, different result
    assert first != second
    a1 = json.loads((client.tmp / "runs" / first / "artifacts" / "calibration.json").read_text())
    a2 = json.loads((client.tmp / "runs" / second / "artifacts" / "calibration.json").read_text())
    assert a1["K"] != a2["K"]
    assert client.post("/api/robot/calib/apply", json={"run_id": first}).status_code == 200
    assert lens_of(engine)[7] == pytest.approx(a1["K"][0][0] / 640)


def make_calib_run(c: TestClient, data, status: str = "succeeded", kind: str = "calib") -> str:
    h = c.runs.create(kind, "manual")
    if data is not None:
        h.add_artifact(json.dumps(data).encode(), "calibration.json")
    if status != "running":
        h.finish(status, {})
    return h.id


def test_apply_rejects_bad_references_and_leaves_the_lens_alone(
    client: TestClient, engine: Engine, views: list[bytes], tmp_path: Path
) -> None:
    configure(client)
    good = json.loads(
        (client.tmp / "runs" / run_calibration(client, views) / "artifacts" / "calibration.json").read_text()
    )
    start = client.get("/api/settings").json()["arena"]["lens"]
    live0 = lens_of(engine)

    def apply(rid: str):
        return client.post("/api/robot/calib/apply", json={"run_id": rid})

    assert apply("nope").status_code == 404
    assert apply(make_calib_run(client, good, kind="train")).status_code == 409
    assert apply(make_calib_run(client, good, status="failed")).status_code == 409
    assert apply(make_calib_run(client, good, status="cancelled")).status_code == 409
    assert apply(make_calib_run(client, good, status="running")).status_code == 409
    assert apply(make_calib_run(client, None)).status_code == 422  # no artifact
    r = apply(make_calib_run(client, {**good, "model": "pinhole"}))
    assert r.status_code == 422 and "only takes fisheye" in r.json()["detail"]
    assert apply(make_calib_run(client, {**good, "K": [[0, 0, 0], [0, 0, 0], [0, 0, 1]]})).status_code == 422
    assert apply(make_calib_run(client, {**good, "D": [1.0, 2.0]})).status_code == 422
    assert apply(make_calib_run(client, {**good, "fov_deg": 40.0})).status_code == 422  # outside the lens range
    r = apply(make_calib_run(client, {**good, "D": [0.9, 0, 0, 0]}))
    assert r.status_code == 422 and "outside the supported lens range" in r.json()["detail"]
    assert client.get("/api/settings").json()["arena"]["lens"] == start and lens_of(engine) == live0


def test_apply_keeps_circular_mask(client: TestClient, engine: Engine, views: list[bytes]) -> None:
    configure(client)
    assert client.patch("/api/settings", json={"arena": {"lens": {"circular_mask": True}}}).status_code == 200
    rid = run_calibration(client, views)
    assert client.post("/api/robot/calib/apply", json={"run_id": rid}).json()["lens"]["circular_mask"] is True


# -- pushing the settings to the calibration server ------------------------------------------------------------------


def test_settings_push_only_while_the_calib_link_is_connected(client: TestClient, cm5: FakeCM5) -> None:
    configure(client)
    assert client.patch("/api/settings", json={"robot": {"calib": {"fps": 20}}}).status_code == 200
    time.sleep(0.3)
    assert cm5.posts == []  # not connected: a settings change contacts nobody
    assert client.post("/api/robot/link/connect", json={"endpoint": "calib"}).status_code == 200
    wait_for(lambda: client.get("/api/robot/status").json()["calib"]["state"] == "connected")
    assert client.patch("/api/settings", json={"robot": {"calib": {"fps": 25, "model": "pinhole", "resolution": "1296x972"}}}).status_code == 200
    wait_for(lambda: cm5.posts)
    path, body = cm5.posts[-1]
    assert path == "/config"
    assert body == {
        "camera": 0, "width": 1296, "height": 972, "fps": 25, "format": "yuv420", "cols": 9, "rows": 6,
        "square_mm": 25.0, "model": "pinhole", "detect_overlay": True,
    }
    assert client.post("/api/robot/link/disconnect", json={"endpoint": "calib"}).status_code == 200


def test_explicit_push_reports_unreachable_honestly(client: TestClient, cm5: FakeCM5) -> None:
    assert client.post("/api/robot/calib/push").status_code == 409  # no host
    configure(client)
    assert client.post("/api/robot/calib/push").json() == {"ok": True, "message": "Calibration server configured."}
    assert cm5.posts[-1][0] == "/config"
    from fake_cm5 import closed_port

    client.patch("/api/settings", json={"robot": {"connection": {"calib_port": closed_port()}}})
    r = client.post("/api/robot/calib/push").json()
    assert r["ok"] is False and "Config sync failed" in r["message"]


# -- offline folder calibration (#84) ------------------------------------------------------------------------------


def test_folder_calibration_of_the_real_photos_needs_no_robot_and_never_applies(client: TestClient) -> None:
    folders = client.get("/api/robot/calib/folders").json()
    assert {"path": "assets/checkerboards/cam0", "count": 72} in folders
    lens_before = client.get("/api/settings").json()["arena"]["lens"]
    body = {"folder": "assets/checkerboards/cam0", "cols": 9, "rows": 6, "square_mm": 25, "model": "fisheye"}
    r = client.post("/api/robot/calib/run", json=body)
    assert r.status_code == 200, r.text
    job = wait_job(client, r.json()["id"], timeout=300)
    assert job["state"] == "succeeded", job
    run = client.runs.get(job["run_id"])
    inputs = run.inputs
    assert inputs["source"] == "folder" and inputs["folder"] == "assets/checkerboards/cam0" and inputs["model"] == "fisheye"
    assert inputs["board"] == {"cols": 9, "rows": 6, "square_mm": 25.0} and len(inputs["images"]) == 72
    assert all(len(i["sha256"]) == 64 for i in inputs["images"])
    assert client.get("/api/settings").json()["arena"]["lens"] == lens_before  # never auto-applied
    assert "applied_at" not in (run.summary or {})
    assert client.cm5.counts == {}  # no host configured, the robot was never contacted


def test_folder_calibration_rejects_traversal_and_foreign_folders(client: TestClient) -> None:
    for folder in ["../../..", "/etc", "assets/checkerboards/../..", "src"]:
        r = client.post("/api/robot/calib/run", json={"folder": folder})
        assert r.status_code == 422, (folder, r.text)
    assert client.post("/api/robot/calib/run", json={"folder": "assets/checkerboards/nope"}).status_code == 404


def test_folder_calibration_rejects_symlink_escape(client: TestClient) -> None:
    outside = client.tmp / "outside"  # type: ignore[attr-defined]
    outside.mkdir()
    for i in range(3):
        cv2.imwrite(str(outside / f"x{i}.png"), np.zeros((20, 20, 3), np.uint8))
    root = client.tmp / "state" / "calib_boards"  # type: ignore[attr-defined]
    root.mkdir(parents=True, exist_ok=True)
    (root / "evil").symlink_to(outside, target_is_directory=True)
    assert client.post("/api/robot/calib/run", json={"folder": str(root / "evil")}).status_code == 422
    assert all("evil" not in f["path"] for f in client.get("/api/robot/calib/folders").json())
