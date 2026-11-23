"""Robot calibration (chunk G3): capture/clear of the hub-side image set, the calibration run job, apply to the arena lens.

Data flow
---------
``capture``   GET one frame from the Pi calibration server over HTTP (``/frame.yuv`` lossless when ``robot.calib.format``
              is yuv420, else/fallback ``/frame.jpg``), detect the configured board in it and store it as PNG in the
              hub-side set ``<state-dir>/calib_boards/cam<N>/`` (:mod:`hardware.calib_set`). No SSH. The Pi's own
              ``/capture``, ``/clear`` and ``/calibrate`` are not used: they keep JPEG-derived copies on the robot, which
              would diverge from the set the hub calibrates from.
``run``       a ``thread`` job (kind ``calib``, run kind ``calib``) that calibrates exactly the files of the set at the
              time of the request (their sha256 are recorded in the run inputs) with the configured model and board;
              capture and clear answer 409 while it runs. Result: ``calibration.json`` artifact + summary + metrics.
              The job is local CPU work: it needs no SSH and does not take the SSH lock.
``apply``     takes a succeeded ``calib`` run id, re-validates its ``calibration.json``, rejects non-fisheye results
              (the arena lens is a Kannala-Brandt model), writes ``arena.lens`` (settings, persisted) and updates the live
              lens on the engine thread (``engine.call``) with the camera caches invalidated so the arena re-renders.
              It never writes a lens JSON file: ``POST /api/arena/lens/save`` stays the explicit way to do that.
``push``      ``POST /config`` of the ``robot.calib`` + board settings to a running calibration server (also done
              automatically on a settings change while the calib link is polling).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import zlib
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import ValidationError

from ..hardware.calib_set import CalibSet, SetMismatch
from ..hardware.calibration import (
    IMAGE_EXTS,
    MIN_VIEWS,
    Board,
    CalibCancelled,
    CalibError,
    board_found,
    calibrate,
    validate_result_json,
)
from ..hardware.cm5_transport import resolve_ssh_host
from ..hardware.deploy import parse_resolution
from ..hardware.robot_config import validate_host
from .engine import Engine
from .jobs import JobCancelled, JobContext, JobInfo, JobSpec, RunSpec
from .paths import PathNotAllowed, resolve_allowed
from .robot_service import RobotService
from .runs import RunStore
from .schemas.arena import apply_dto
from .schemas.robot import (
    CalibApplyResult,
    CalibBoardInfo,
    CalibCaptureResult,
    CalibClearResult,
    CalibFolder,
    CalibPushResult,
    CalibRunRequest,
    CalibSetStatus,
)
from .settings import AppSettings, SettingsError

log = logging.getLogger(__name__)

RESULT_FILE = "calibration.json"
FRAME_TIMEOUT_S = 3.0
PUSH_TIMEOUT_S = 2.0
CALL_TIMEOUT_S = 15.0


class CalibRejected(Exception):
    """A request problem: ``status`` is the HTTP code (404 unknown run, 409 wrong state, 422 invalid/incompatible result,
    502 the robot did not deliver a frame, 503 engine not running)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _board_info(b: Board) -> CalibBoardInfo:
    return CalibBoardInfo(cols=b.cols, rows=b.rows, square_mm=b.square_mm)


def decode_frame(client: Any, host: str, port: int, prefer_yuv: bool) -> np.ndarray:
    """One BGR frame from the calibration server. Lossless I420 first when streaming yuv420, JPEG otherwise/as fallback."""
    if prefer_yuv:
        try:
            raw, hdr = client.get_bytes(host, port, "/frame.yuv", timeout=FRAME_TIMEOUT_S)
            w, h = int(hdr.get("x-width", "0")), int(hdr.get("x-height", "0"))
            yuv = np.frombuffer(zlib.decompress(raw), dtype=np.uint8).reshape((h * 3 // 2, w))
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        except Exception:  # noqa: BLE001 - e.g. a mjpeg-only server (404) or a truncated frame: use the JPEG
            pass
    jpg, _ = client.get_bytes(host, port, "/frame.jpg", timeout=FRAME_TIMEOUT_S)
    bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("the robot sent a frame that is not an image")
    return bgr


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CalibService:
    def __init__(self, robot: RobotService, engine: Engine, runs: RunStore) -> None:
        self.robot, self.engine, self.runs = robot, engine, runs
        self._lock = threading.Lock()  # capture / clear / run start
        self._running_job: str | None = None
        engine.jobs.finish_listeners.append(self._on_finish)
        robot.settings.add_listener(self._on_settings)

    # -- settings helpers ------------------------------------------------------------------------------------------

    def _board(self, s: AppSettings | None = None) -> Board:
        b = (s or self.robot.settings.get()).robot.calib_board
        return Board(b.cols, b.rows, b.square_mm)

    def _set(self, s: AppSettings | None = None) -> CalibSet:
        return CalibSet(self.robot.calib_root, (s or self.robot.settings.get()).robot.calib.camera)

    def status(self) -> CalibSetStatus:
        s = self.robot.settings.get()
        board = self._board(s)
        info = self._set(s).info()
        return CalibSetStatus(
            camera=info.camera,
            count=info.count,
            min_views=MIN_VIEWS,
            board=None if info.board is None else _board_info(info.board),
            image_size=None if info.image_size is None else list(info.image_size),
            configured_board=_board_info(board),
            board_matches=not info.count or info.board == board,
            model=s.robot.calib.model,
            run_active=self._running_job is not None,
        )

    # -- capture / clear -------------------------------------------------------------------------------------------

    def capture(self, force: bool) -> CalibCaptureResult:
        s = self.robot.settings.get()
        conn = s.robot.connection
        host = validate_host(conn.host, allow_empty=False)  # InvalidRobotConfig -> 409
        board = self._board(s)
        with self._lock:
            self._not_running()
            cset = self._set(s)
            try:
                cset.check(board)  # refuse before touching the robot when the set is for another board
            except SetMismatch as exc:
                raise CalibRejected(409, str(exc)) from None
            client = self.robot.http_factory()
            try:
                bgr = decode_frame(client, resolve_ssh_host(host), conn.calib_port, s.robot.calib.format == "yuv420")
            except Exception as exc:  # noqa: BLE001
                raise CalibRejected(502, f"could not get a frame from the calibration server: {type(exc).__name__}: {exc}") from None
            finally:
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
            found = board_found(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), board)
            if not found and not force:
                raise CalibRejected(409, f"the {board.cols}x{board.rows} checkerboard was not detected in the frame (force=true stores it anyway)")
            try:
                path, count = cset.add(bgr, board)
            except SetMismatch as exc:
                raise CalibRejected(409, str(exc)) from None
            except OSError as exc:
                raise CalibRejected(500, f"could not store the frame: {exc}") from None
        return CalibCaptureResult(file=path.name, count=count, found=found, image_size=[int(bgr.shape[1]), int(bgr.shape[0])])

    def clear(self) -> CalibClearResult:
        with self._lock:
            self._not_running()
            removed = self._set().clear()
        return CalibClearResult(removed=removed, count=0)

    def _not_running(self) -> None:
        if self._running_job is not None:
            raise CalibRejected(409, "a calibration run is using the captured images; wait for it or cancel it")

    # -- push ------------------------------------------------------------------------------------------------------

    @staticmethod
    def config_payload(s: AppSettings) -> dict[str, Any]:
        c, b = s.robot.calib, s.robot.calib_board
        w, h = parse_resolution(c.resolution)
        return {
            "camera": c.camera,
            "width": w,
            "height": h,
            "fps": max(1, min(60, c.fps)),
            "format": c.format,
            "cols": b.cols,
            "rows": b.rows,
            "square_mm": b.square_mm,
            "model": c.model,
            "detect_overlay": c.detect_overlay,
        }

    def push(self) -> CalibPushResult:
        """``POST /config`` to the calibration server (the settings are the single source; nothing in the body)."""
        s = self.robot.settings.get()
        host = validate_host(s.robot.connection.host, allow_empty=False)
        client = self.robot.http_factory()
        try:
            client.post_json(resolve_ssh_host(host), s.robot.connection.calib_port, "/config", self.config_payload(s), timeout=PUSH_TIMEOUT_S)
            return CalibPushResult(ok=True, message="Calibration server configured.")
        except Exception as exc:  # noqa: BLE001
            return CalibPushResult(ok=False, message=f"Config sync failed: {type(exc).__name__}: {exc}")
        finally:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass

    def _on_settings(self, new: AppSettings, old: AppSettings, paths: list[str]) -> None:
        """Settings listener (runs under the store lock): push in the background, only to a calib link the user connected."""
        if not any(p.startswith(("robot.calib.", "robot.calib_board.")) for p in paths):
            return
        if not new.robot.connection.host or not self.robot.link.status()["calib"].polling:
            return

        def work() -> None:
            res = self.push()
            if not res.ok:
                log.warning("%s", res.message)

        try:
            self.engine.jobs.io_pool().submit(work)
        except RuntimeError:  # shutting down
            pass

    # -- the run -----------------------------------------------------------------------------------------------------

    # -- offline folders (no robot, no set) --------------------------------------------------------------------------

    def _folder_roots(self) -> list[Path]:
        return [self.engine.root_dir / "assets" / "checkerboards", self.robot.calib_root]

    def _folder_images(self, d: Path) -> list[Path]:
        """Images directly inside ``d`` whose symlink-resolved path stays inside an allowed root."""
        roots = [r.resolve() for r in self._folder_roots()]
        out = []
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS and p.is_file() and any(p.resolve().is_relative_to(r) for r in roots):
                out.append(p.resolve())
        return out

    def folders(self) -> list[CalibFolder]:
        """Selectable image folders: the allowed roots and their direct subfolders that hold images."""
        out: list[CalibFolder] = []
        base = self.engine.root_dir.resolve()
        for root in self._folder_roots():
            if not root.is_dir():
                continue
            for d in [root, *sorted(c for c in root.iterdir() if c.is_dir())]:
                try:
                    n = len(self._folder_images(d))
                except OSError:
                    continue
                if n:
                    r = d.resolve()
                    out.append(CalibFolder(path=str(r.relative_to(base)) if r.is_relative_to(base) else str(r), count=n))
        return out

    def start_folder_run(self, req: CalibRunRequest) -> JobInfo:
        s = self.robot.settings.get()
        model = req.model or s.robot.calib.model
        try:
            b = s.robot.calib_board
            board = Board(req.cols or b.cols, req.rows or b.rows, req.square_mm or b.square_mm)
            d = resolve_allowed(req.folder or "", self._folder_roots(), base=self.engine.root_dir)
        except PathNotAllowed as exc:
            raise CalibRejected(422, str(exc)) from None
        except CalibError as exc:
            raise CalibRejected(422, str(exc)) from None
        if not d.is_dir():
            raise CalibRejected(404, f"no folder {req.folder!r}")
        files = self._folder_images(d)
        if len(files) < MIN_VIEWS:
            raise CalibRejected(409, f"need at least {MIN_VIEWS} images, the folder has {len(files)}")
        with self._lock:
            self._not_running()
            images = [{"name": p.name, "sha256": sha256_file(p)} for p in files]
            rel = d.relative_to(self.engine.root_dir.resolve()) if d.is_relative_to(self.engine.root_dir.resolve()) else d
            inputs = {"source": "folder", "folder": str(rel), "images": images, "board": board.as_dict(), "model": model}
            spec = JobSpec(
                kind="calib",
                title=f"Calibrate {model} from {rel} ({len(files)} images)",
                params={"model": model, "folder": str(rel)},
                resources=set(),
                executor="thread",
                run=RunSpec(
                    kind="calib",
                    name=f"Calibrate {model} (folder)",
                    config={"model": model, "folder": str(rel), "board": board.as_dict()},
                    inputs=inputs,
                ),
            )
            self._running_job = "pending"
            try:
                return self.engine.jobs.submit(spec, self._make_job(files, board, model))
            except BaseException:
                self._running_job = None
                raise

    def start_run(self) -> JobInfo:
        s = self.robot.settings.get()
        board, model, camera = self._board(s), s.robot.calib.model, s.robot.calib.camera
        with self._lock:
            self._not_running()
            cset = self._set(s)
            try:
                info = cset.check(board)
            except SetMismatch as exc:
                raise CalibRejected(409, str(exc)) from None
            files = cset.files()
            if len(files) < MIN_VIEWS:
                raise CalibRejected(409, f"need at least {MIN_VIEWS} captured images, the set has {len(files)}")
            images = [{"name": p.name, "sha256": sha256_file(p)} for p in files]
            inputs = {
                "images": images,
                "board": board.as_dict(),
                "image_size": None if info.image_size is None else list(info.image_size),
                "camera": camera,
                "model": model,
            }
            spec = JobSpec(
                kind="calib",
                title=f"Calibrate {model} ({len(files)} images)",
                params={"model": model, "camera": camera},
                resources=set(),
                executor="thread",
                run=RunSpec(
                    kind="calib",
                    name=f"Calibrate {model}",
                    config={"model": model, "camera": camera, "board": board.as_dict()},
                    inputs=inputs,
                ),
            )
            self._running_job = "pending"  # set before submit: a fast job may finish before submit returns
            try:
                return self.engine.jobs.submit(spec, self._make_job(files, board, model))
            except BaseException:
                self._running_job = None
                raise

    def _on_finish(self, info: JobInfo, _spec: JobSpec, _result: Any) -> None:
        if info.kind == "calib":  # one run at a time
            self._running_job = None

    def _make_job(self, files: list[Path], board: Board, model: str):  # noqa: ANN202
        def job(ctx: JobContext) -> dict[str, Any]:
            ctx.log(f"calibrating {len(files)} images, {model}, board {board.cols}x{board.rows} @ {board.square_mm:g} mm")

            def progress(i: int, n: int) -> None:
                ctx.progress(0.9 * i / n, f"image {i}/{n}")

            try:
                res = calibrate(None, board, model, files=files, on_progress=progress, should_cancel=ctx.cancelled.is_set)
            except CalibCancelled:
                raise JobCancelled() from None
            except CalibError as exc:
                ctx.log(str(exc), "error")
                raise
            for name, why in res.rejected.items():
                ctx.log(f"skipped {name}: {why}", "warning")
            ctx.metric(rms_px=res.rms_px, fov_deg=res.fov_deg, used=res.used, total=res.total)
            if ctx.run is not None:
                ctx.run.add_artifact(json.dumps(res.to_json(), indent=2).encode("utf-8"), RESULT_FILE)
            ctx.log(f"done: RMS {res.rms_px:.3f} px, FOV {res.fov_deg:.1f} deg, {res.used}/{res.total} images used")
            return {**res.summary(), "artifact": RESULT_FILE, "rejected": res.rejected}

        return job

    # -- apply -------------------------------------------------------------------------------------------------------

    def apply(self, run_id: str) -> CalibApplyResult:
        from ..render.fisheye_rig import FisheyeParams
        from .arena_apply import lens_from_params

        try:
            rec = self.runs.get(run_id)
        except KeyError:
            raise CalibRejected(404, f"no run {run_id!r}") from None
        if rec.kind != "calib":
            raise CalibRejected(409, f"run {run_id} is a {rec.kind!r} run, not a calibration")
        if rec.status != "succeeded":
            raise CalibRejected(409, f"calibration run {run_id} is {rec.status}; only a succeeded run can be applied")
        path = self.runs.run_dir(run_id) / "artifacts" / RESULT_FILE
        try:
            data = validate_result_json(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:  # CalibError is a ValueError
            raise CalibRejected(422, f"run {run_id} has no usable calibration result: {exc}") from None
        if data["model"] != "fisheye":
            raise CalibRejected(
                422,
                f"run {run_id} is a {data['model']} calibration; the arena lens is a fisheye (Kannala-Brandt) model and only takes fisheye results",
            )
        params = FisheyeParams(**self.robot.settings.get().arena.lens.model_dump())  # keeps circular_mask
        try:
            params.load_calibration_json(path)
            lens = lens_from_params(params)
            self.robot.settings.validate_patch({"arena": {"lens": lens.model_dump()}})
        except SettingsError as exc:
            raise CalibRejected(422, f"calibration is outside the supported lens range: {exc}") from None
        except ValidationError as exc:
            what = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(include_url=False, include_context=False))
            raise CalibRejected(422, f"calibration is outside the supported lens range: {what}") from None
        except (OSError, ValueError, KeyError) as exc:
            raise CalibRejected(422, f"calibration cannot be loaded as a lens: {exc}") from None

        def on_engine(app: Any) -> None:
            apply_dto(lens, app.fisheye)
            app.resources.last_sim_sig = None  # scene signature changes: shadow/rig/streams re-render
            app.resources.last_vp_sig = None

        try:
            self.engine.call(on_engine).result(CALL_TIMEOUT_S)
        except FutureTimeout:
            raise CalibRejected(503, "engine did not answer in time") from None
        except RuntimeError as exc:
            raise CalibRejected(503, str(exc)) from None
        self.robot.settings.apply_patch({"arena": {"lens": lens.model_dump()}})  # persists; the engine re-applies the same values
        try:
            self.runs.update(run_id, summary={"applied_at": time.time()})
        except Exception:  # noqa: BLE001 - lineage only
            log.exception("could not mark run %s as applied", run_id)
        return CalibApplyResult(
            run_id=run_id, rms_px=float(data["rms_px"]), fov_deg=float(data["fov_deg"]), lens=lens, rerendered=True
        )
