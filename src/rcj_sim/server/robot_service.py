"""Server glue for the Robot section: owns the :class:`RobotLink`, the SSH streamer actions and the topic/stream wiring.

Everything here runs off the engine thread: pollers are their own threads, SSH actions run in FastAPI's threadpool.
The engine is only touched through its thread-safe ``hub`` (push frames) and ``topics`` (publish status).
The host always comes from ``robot.connection`` in the settings, never from a request.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..hardware.cm5_transport import PersistentHttpClient, resolve_ssh_host
from ..hardware.robot_config import InvalidRobotConfig, LinkConfig, validate_host
from ..hardware.robot_link import EndpointSnapshot, RobotLink
from ..hardware.cm5_transport import scp_stream
from ..hardware.streamer import (
    RES_PRESETS,
    SshTransport,
    StreamerOptions,
    StreamerResult as HwResult,
    refresh_streamer,
    ssh_batch,
    start_streamer,
    stop_streamer,
)
from .schemas.robot import (
    CalibLink,
    CalibTelemetry,
    RobotFrameMeta,
    RobotStatus,
    StreamerResult,
    StreamerStatus,
    VisionLink,
    VisionTelemetry,
)
from .settings import AppSettings, SettingsStore
from .streams import StreamSpec

TOPIC_TELEMETRY = "robot.telemetry"
STREAM_VISION = "robot.vision"
STREAM_CALIB = "robot.calib"
# Push streams: the JPEG is the robot's own, so the quality tiers are unused.
ROBOT_SPECS = [StreamSpec(STREAM_VISION, qualities=(100,)), StreamSpec(STREAM_CALIB, qualities=(100,))]
MODE_PUSH_TIMEOUT_S = 2.0


class RobotBusy(RuntimeError):
    """Another SSH action is still running."""


class RobotService:
    def __init__(
        self,
        engine: Any,
        settings: SettingsStore,
        *,
        ssh: SshTransport | None = None,
        scp: Callable[..., Any] | None = None,
        http_factory: Callable[[], Any] | None = None,
        calib_root: Path | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self.http_factory: Callable[[], Any] = http_factory or PersistentHttpClient
        self._calib_root = calib_root
        self._ssh: SshTransport = ssh or ssh_batch
        self._scp: Callable[..., Any] = scp or scp_stream
        self._injected_ssh = ssh is not None
        self._cfg = self._link_config(settings.get())
        self._lock = threading.Lock()
        self._ssh_lock = threading.Lock()
        self._streamer = StreamerStatus()
        # In-process consumers of the frames (the Vision CM5 sources): they get each JPEG after it was pushed unchanged
        # to ``robot.<endpoint>``, and their demand (a Vision subscriber) counts as wanting frames. Neither connects.
        self._frame_listeners: list[Callable[[str, bytes, int, int, dict[str, Any]], None]] = []
        self._frame_demand: list[Callable[[str], bool]] = []
        self.link = RobotLink(
            lambda: self._cfg,
            frames_wanted=self._frames_wanted,
            on_frame=self._on_frame,
            on_status=self._publish,
        )
        settings.add_listener(self._on_settings)
        engine.topics.set_provider(TOPIC_TELEMETRY, lambda _name: self.status().model_dump(mode="json"))

    @property
    def configured(self) -> bool:
        """A robot host is saved in the settings (nothing is contacted until an endpoint is connected)."""
        return bool(self._cfg.host)

    @property
    def calib_root(self) -> Path:
        """Where captured calibration images live (``<state-dir>/calib_boards``; a temp dir without a state dir)."""
        if self._calib_root is None:
            self._calib_root = Path(tempfile.mkdtemp(prefix="rcj-calib-"))
        return self._calib_root

    # -- lifecycle ---------------------------------------------------------------------------

    def close(self) -> None:
        self.link.close()

    # -- settings ----------------------------------------------------------------------------

    @staticmethod
    def _link_config(s: AppSettings) -> LinkConfig:
        c, b = s.robot.connection, s.robot.calib_board
        return LinkConfig(c.host, c.vision_port, c.calib_port, b.cols, b.rows)

    def _on_settings(self, new: AppSettings, _old: AppSettings, paths: list[str]) -> None:
        if any(p.startswith("robot.") for p in paths):
            self._cfg = self._link_config(new)
            self._publish(None)

    # -- status ------------------------------------------------------------------------------

    def status(self, snap: dict[str, EndpointSnapshot] | None = None) -> RobotStatus:
        snap = snap if snap is not None else self.link.status()
        host = self._cfg.host
        with self._lock:
            streamer = self._streamer.model_copy(update={"busy": self._ssh_lock.locked()})
        return RobotStatus(
            configured=bool(host),
            host=host,
            server_time_ms=time.time() * 1000.0,
            vision=VisionLink(**_link_fields(snap["vision"]), telemetry=_tele(VisionTelemetry, snap["vision"])),
            calib=CalibLink(**_link_fields(snap["calib"]), telemetry=_tele(CalibTelemetry, snap["calib"])),
            streamer=streamer,
        )

    def _publish(self, snap: dict[str, EndpointSnapshot] | None) -> None:
        try:
            self._engine.topics.publish(TOPIC_TELEMETRY, self.status(snap).model_dump(mode="json"))
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).exception("publishing robot status failed")

    def add_frame_listener(self, fn: Callable[[str, bytes, int, int, dict[str, Any]], None]) -> None:
        self._frame_listeners.append(fn)

    def add_frame_demand(self, fn: Callable[[str], bool]) -> None:
        self._frame_demand.append(fn)

    def _frames_wanted(self, endpoint: str) -> bool:
        if self._engine.hub.wants_push(f"robot.{endpoint}"):
            return True
        return any(d(endpoint) for d in self._frame_demand)

    def _on_frame(self, endpoint: str, jpeg: bytes, w: int, h: int, meta: dict[str, Any]) -> None:
        payload = RobotFrameMeta(**meta).model_dump_json().encode()
        self._engine.hub.push_jpeg(f"robot.{endpoint}", jpeg, w, h, payload)
        for fn in self._frame_listeners:
            try:
                fn(endpoint, jpeg, w, h, meta)
            except Exception:  # noqa: BLE001 - a consumer must never break the poller
                logging.getLogger(__name__).exception("frame listener failed")

    # -- SSH busy lock (shared by streamer actions and the deploy job) -----------------------------

    @property
    def ssh_transport(self) -> SshTransport:
        """The (possibly injected) batch-mode ssh used for short actions."""
        return self._ssh

    @property
    def settings(self) -> SettingsStore:
        return self._settings

    def deploy_transports(self) -> tuple[Callable[..., Any], Callable[..., Any]]:
        """``(ssh, scp)`` for deploy jobs: the injected fakes, else the streaming/cancellable real transports."""
        from ..hardware.cm5_transport import ssh_stream

        return (self._ssh if self._injected_ssh else ssh_stream), self._scp

    def acquire_ssh(self) -> None:
        """Take the SSH lock for a long action (released with :meth:`release_ssh`, possibly from another thread)."""
        if not self._ssh_lock.acquire(blocking=False):
            raise RobotBusy("another SSH action (streamer or deploy) is still running")
        self._publish(None)

    def release_ssh(self) -> None:
        try:
            self._ssh_lock.release()
        except RuntimeError:
            pass
        self._publish(None)

    # -- SSH streamer actions ----------------------------------------------------------------

    def _guarded(self, fn: Callable[[str, str, Any], HwResult]) -> StreamerResult:
        conn = self._settings.get().robot.connection
        if not conn.host:
            raise InvalidRobotConfig("no robot host configured (set robot.connection.host)")
        if not self._ssh_lock.acquire(blocking=False):
            raise RobotBusy("another streamer action is still running")
        self._publish(None)
        try:
            res = fn(conn.host, conn.ssh_user, conn)
        except subprocess.TimeoutExpired:
            res = HwResult(False, None, "SSH action timed out.")
        except OSError as exc:  # ssh binary missing etc.
            res = HwResult(False, None, f"SSH failed: {exc}")
        finally:
            self._ssh_lock.release()
        with self._lock:
            prev = self._streamer
            self._streamer = StreamerStatus(
                running=res.running if res.running is not None else prev.running,
                message=res.message,
                log=res.log or prev.log,
                updated_ms=time.time() * 1000.0,
            )
        self._publish(None)
        return StreamerResult(ok=res.ok, running=res.running, message=res.message, output=res.output, log=res.log)

    def start_streamer(self) -> StreamerResult:
        s = self._settings.get().robot.streamer

        def run(host: str, user: str, conn: Any) -> HwResult:
            w, h = RES_PRESETS[s.resolution]
            opts = StreamerOptions(conn.vision_port, s.cam_idx, w, h, s.fps, s.mode, s.use_v4l2)
            return start_streamer(host, user, conn.vision_dir, opts, ssh=self._ssh)

        return self._guarded(run)

    def stop_streamer(self) -> StreamerResult:
        return self._guarded(lambda host, user, _c: stop_streamer(host, user, ssh=self._ssh))

    def refresh_streamer(self) -> StreamerResult:
        return self._guarded(lambda host, user, c: refresh_streamer(host, user, c.vision_dir, ssh=self._ssh))

    def set_mode(self, mode: str) -> StreamerResult:
        """Persist ``robot.streamer.mode`` and, when the vision link is up, switch the running streamer over HTTP."""
        self._settings.apply_patch({"robot": {"streamer": {"mode": mode}}})
        conn = self._settings.get().robot.connection
        if not conn.host:
            return StreamerResult(ok=True, message=f"Mode saved ({mode}); no robot host configured.")
        if self.link.status()["vision"].state != "connected":
            return StreamerResult(ok=True, message=f"Mode saved ({mode}); applies when the streamer starts.")
        host = resolve_ssh_host(validate_host(conn.host, allow_empty=False))
        client = self.http_factory()
        try:
            body, _ = client.get_bytes(host, conn.vision_port, f"/config?mode={mode}", timeout=MODE_PUSH_TIMEOUT_S)
            return StreamerResult(ok=True, message=f"Mode -> {mode}", output=body.decode("utf-8", "replace").strip())
        except Exception as exc:  # noqa: BLE001
            return StreamerResult(ok=False, message=f"Mode saved, switching the running streamer failed: {exc}")
        finally:
            client.close()


def _link_fields(s: EndpointSnapshot) -> dict[str, Any]:
    return {
        "state": s.state,
        "polling": s.polling,
        "host": s.host,
        "port": s.port,
        "last_error": s.last_error,
        "last_seen_ms": None if s.last_seen is None else s.last_seen * 1000.0,
        "age_s": s.age_s,
        "stale": s.stale,
        "failures": s.failures,
        "retry_in_s": s.retry_in_s,
        "frames": s.frames,
        "last_frame_ms": None if s.last_frame_at is None else s.last_frame_at * 1000.0,
        "frame_error": s.frame_error,
    }


def _tele(model: Any, s: EndpointSnapshot) -> Any:
    return None if s.telemetry is None else model(**s.telemetry)
