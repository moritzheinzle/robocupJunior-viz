"""Persistent app settings: one pydantic model tree stored as ``<state-dir>/settings.json`` (plan section 1.3).

* One sub-model per section, all registered in :class:`AppSettings` (add a field there for a new section).
* Load never fails: missing fields get defaults, unknown fields are ignored, a corrupt or too-old file is backed up
  as ``settings.json.bak`` and replaced by defaults (with a warning).
* Writes are atomic (tmp + ``os.replace``) and debounced by 500 ms on a background thread; :meth:`close` flushes.
* :meth:`SettingsStore.apply_patch` implements RFC 7396 merge-patch with validation; every change publishes
  ``{kind: "settings.changed", paths: [...]}`` on the ``events`` topic and calls the registered listeners.
* :meth:`SettingsStore.queue_patch` is the coalescing path for live slider drags (latest value per path wins).
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..hardware.robot_config import (
    InvalidRobotConfig,
    validate_host,
    validate_remote_dir,
    validate_ssh_user,
)

from .schemas.arena import (
    DriveSettings,
    LensSettings,
    LightingSettings,
    PidSettings,
    SceneSettings,
    SignalSettings,
)
from .schemas.data import DataSettings
from .schemas.eval import EvalSettings
from .schemas.train import TrainSettings
from .topics import TopicBus

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEBOUNCE_S = 0.5
COALESCE_S = 0.05
# schema_version -> function upgrading a raw dict to the next version. Files older than SCHEMA_VERSION without a
# complete migration chain fall back to defaults.
MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}


class SettingsError(ValueError):
    """A patch that does not validate (mapped to HTTP 422)."""

    def __init__(self, message: str, errors: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.errors = errors or []


class _Section(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)


class RobotConnection(_Section):
    """The single CM5 host for the whole Robot section. Empty ``host`` = not configured: nothing connects.

    Validated: a hostname, SSH alias or IPv4 address (never a leading ``-``, whitespace or shell metacharacters),
    a plain user name and plain remote directories (see ``hardware/robot_config.py``).
    """

    host: str = ""
    ssh_user: str = ""  # empty: whatever ~/.ssh/config says for ``host``
    vision_port: int = Field(8090, ge=1, le=65535)
    calib_port: int = Field(8766, ge=1, le=65535)
    vision_dir: str = "~/rcj-vision"
    calib_dir: str = "~/rcj-calib"
    models_dir: str = "~/rcj-calib/models"

    @field_validator("host")
    @classmethod
    def _host(cls, v: str) -> str:
        try:
            return validate_host(v)
        except InvalidRobotConfig as exc:
            raise ValueError(str(exc)) from None

    @field_validator("ssh_user")
    @classmethod
    def _user(cls, v: str) -> str:
        try:
            return validate_ssh_user(v)
        except InvalidRobotConfig as exc:
            raise ValueError(str(exc)) from None

    @field_validator("vision_dir", "calib_dir", "models_dir")
    @classmethod
    def _dir(cls, v: str) -> str:
        try:
            return validate_remote_dir(v)
        except InvalidRobotConfig as exc:
            raise ValueError(str(exc)) from None


class RobotStreamer(_Section):
    """Options of the on-robot ``rcj_vision_stream`` process (applied by ``POST /api/robot/streamer/start``)."""

    mode: Literal["json", "image", "both"] = "both"
    cam_idx: int = Field(0, ge=0, le=3)
    resolution: Literal["640x480", "1296x972", "320x240"] = "640x480"
    fps: int = Field(30, ge=5, le=60, json_schema_extra={"unit": "fps"})
    use_v4l2: bool = False


class CalibBoard(_Section):
    """The single checkerboard shared by the Pi calibration capture and arena lens calibration."""

    cols: int = Field(9, ge=2, le=64)
    rows: int = Field(6, ge=2, le=64)
    square_mm: float = Field(25.0, gt=0, le=1000)


class RobotCalib(_Section):
    """Camera/stream options of the Pi calibration server and the model a calibration run fits.

    Defaults are what ``deploy_and_start_on_pi`` always started the server with. They are used when the calibration
    server is (re)started by the deploy job and pushed to a running one (``POST /config``) while the calib link is up.
    """

    camera: int = Field(0, ge=0, le=3)
    resolution: Literal["640x480", "1296x972", "2592x1944"] = "640x480"
    fps: int = Field(15, ge=1, le=60, json_schema_extra={"unit": "fps"})
    format: Literal["yuv420", "mjpeg"] = "yuv420"
    model: Literal["fisheye", "pinhole"] = "fisheye"
    detect_overlay: bool = True


class RobotSettings(_Section):
    connection: RobotConnection = Field(default_factory=RobotConnection)
    streamer: RobotStreamer = Field(default_factory=RobotStreamer)
    calib_board: CalibBoard = Field(default_factory=CalibBoard)
    calib: RobotCalib = Field(default_factory=RobotCalib)


class ArenaSettings(_Section):
    """Arena view toggles + the DTO sections applied to the live ``AppContext`` (see ``apply_arena_settings``)."""

    show_debug_rays: bool = True
    show_3d_map: bool = True
    follow_robot: bool = False
    last_maze: str | None = None
    sim_speed: float = Field(1.0, ge=1.0, le=20.0, json_schema_extra={"step": 1, "unit": "x"})
    max_fps: int = Field(120, ge=15, le=240, json_schema_extra={"step": 5, "unit": "fps"})
    scene: SceneSettings = Field(default_factory=SceneSettings)
    drive: DriveSettings = Field(default_factory=DriveSettings)
    pid: PidSettings = Field(default_factory=PidSettings)
    signal: SignalSettings = Field(default_factory=SignalSettings)
    lighting: LightingSettings = Field(default_factory=LightingSettings)
    lens: LensSettings = Field(default_factory=LensSettings)


class AppSettings(_Section):
    schema_version: int = SCHEMA_VERSION
    robot: RobotSettings = Field(default_factory=RobotSettings)
    arena: ArenaSettings = Field(default_factory=ArenaSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    train: TrainSettings = Field(default_factory=TrainSettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)
    # Later chunks register their sections here (data, train, eval, evolve, vision, ...).


Listener = Callable[[AppSettings, AppSettings, list[str]], None]


def merge_patch(target: Any, patch: Any) -> Any:
    """RFC 7396: objects merge recursively, ``null`` removes a key, anything else replaces."""
    if not isinstance(patch, dict):
        return copy.deepcopy(patch)
    out = dict(target) if isinstance(target, dict) else {}
    for k, v in patch.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = merge_patch(out.get(k), v)
    return out


def changed_paths(old: Any, new: Any, prefix: str = "") -> list[str]:
    """Dotted leaf paths whose value differs between two JSON trees."""
    if isinstance(old, dict) and isinstance(new, dict):
        out: list[str] = []
        for k in sorted(set(old) | set(new)):
            out += changed_paths(old.get(k), new.get(k), f"{prefix}{k}.")
        return out
    return [] if old == new else [prefix.rstrip(".")]


def _check_known(patch: dict[str, Any], schema: dict[str, Any], prefix: str = "") -> None:
    for k, v in patch.items():
        if k not in schema:
            raise SettingsError(f"unknown settings key {prefix}{k!r}")
        if isinstance(v, dict) and isinstance(schema[k], dict):
            _check_known(v, schema[k], f"{prefix}{k}.")


def path_to_patch(path: str, value: Any) -> dict[str, Any]:
    parts = [p for p in path.split(".") if p]
    if not parts:
        raise SettingsError("empty settings path")
    out: Any = value
    for p in reversed(parts):
        out = {p: out}
    return out


_CONNECTION_CHECKS = {
    "host": validate_host,
    "ssh_user": validate_ssh_user,
    "vision_dir": validate_remote_dir,
    "calib_dir": validate_remote_dir,
    "models_dir": validate_remote_dir,
}


def _drop_invalid_connection_values(raw: dict[str, Any]) -> None:
    """Files saved before these fields were validated must not lose every other setting over one old value."""
    robot = raw.get("robot")
    conn = robot.get("connection") if isinstance(robot, dict) else None
    if not isinstance(conn, dict):
        return
    for field, check in _CONNECTION_CHECKS.items():
        value = conn.get(field)
        if not isinstance(value, str):
            continue
        try:
            check(value)
        except InvalidRobotConfig as exc:
            log.warning("ignoring saved robot.connection.%s=%r: %s", field, value, exc)
            del conn[field]


def load_settings(path: Path | None) -> AppSettings:
    """Read ``path``; never raises. See the module docstring for the fallback rules."""
    if path is None or not path.exists():
        return AppSettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("top level is not an object")
        ver = raw.get("schema_version", SCHEMA_VERSION)
        if not isinstance(ver, int) or isinstance(ver, bool):
            raise ValueError(f"bad schema_version {ver!r}")
        while ver < SCHEMA_VERSION:
            if ver not in MIGRATIONS:
                raise ValueError(f"unsupported old schema_version {ver} (current {SCHEMA_VERSION})")
            raw = MIGRATIONS[ver](raw)
            ver += 1
            raw["schema_version"] = ver
        if ver > SCHEMA_VERSION:
            log.warning("%s has newer schema_version %s than supported %s; loading best effort", path, ver, SCHEMA_VERSION)
            raw["schema_version"] = SCHEMA_VERSION
        _drop_invalid_connection_values(raw)
        return AppSettings.model_validate(raw)
    except (OSError, ValueError, ValidationError) as exc:  # JSONDecodeError is a ValueError
        bak = path.with_name(path.name + ".bak")
        try:
            os.replace(path, bak)
            where = f"backed up to {bak}"
        except OSError:
            where = "could not back it up"
        log.warning("settings file %s is unusable (%s); %s, using defaults", path, exc, where)
        return AppSettings()


class SettingsStore:
    def __init__(self, path: Path | None, topics: TopicBus | None = None, *, debounce_s: float = DEBOUNCE_S) -> None:
        self.path = path
        self.topics = topics
        self.debounce_s = debounce_s
        self._lock = threading.RLock()
        self._cond = threading.Condition(threading.Lock())
        self._settings = load_settings(path)
        self._listeners: list[Listener] = []
        self._pending: dict[str, Any] = {}  # queued live patches (dotted path -> value)
        self._pending_since = 0.0
        self._dirty_at: float | None = None  # monotonic time of the last unsaved change
        self._thread: threading.Thread | None = None
        self._closed = False
        self.writes = 0

    # -- reading -----------------------------------------------------------------------------

    def get(self) -> AppSettings:
        with self._lock:
            return self._settings.model_copy(deep=True)

    def add_listener(self, fn: Listener) -> None:
        """``fn(new, old, paths)`` runs under the store lock right after a change: keep it non-blocking."""
        with self._lock:
            self._listeners.append(fn)

    # -- patching ----------------------------------------------------------------------------

    def validate_patch(self, patch: dict[str, Any]) -> AppSettings:
        """Dry run: the settings a patch would produce, or :class:`SettingsError`."""
        if not isinstance(patch, dict):
            raise SettingsError("patch must be a JSON object")
        with self._lock:
            cur = self._settings.model_dump(mode="json")
        _check_known(patch, cur)
        merged = merge_patch(cur, patch)
        merged["schema_version"] = SCHEMA_VERSION
        try:
            return AppSettings.model_validate(merged)
        except ValidationError as exc:
            errs = json.loads(exc.json(include_url=False, include_context=False))
            msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in errs)
            raise SettingsError(msg, errs) from None

    def apply_patch(self, patch: dict[str, Any]) -> AppSettings:
        """RFC 7396 merge-patch. Raises :class:`SettingsError` (nothing changes) when the result is invalid."""
        with self._lock:
            new = self.validate_patch(patch)
            old = self._settings
            paths = changed_paths(old.model_dump(mode="json"), new.model_dump(mode="json"))
            if not paths:
                return new.model_copy(deep=True)
            self._settings = new
            self._mark_dirty()
            if self.topics is not None:
                self.topics.publish("events", {"kind": "settings.changed", "paths": paths}, retain=False, coalesce=False)
            for fn in list(self._listeners):
                try:
                    fn(new, old, paths)
                except Exception:
                    log.exception("settings listener failed")
            return new.model_copy(deep=True)

    def queue_patch(self, path: str, value: Any) -> None:
        """Live-drag path: validated now, applied by the worker thread, latest value per path wins."""
        self.validate_patch(path_to_patch(path, value))
        with self._cond:
            if not self._pending:
                self._pending_since = time.monotonic()
            self._pending[path] = value
            self._cond.notify_all()
        self._ensure_thread()

    def drain(self) -> None:
        """Apply queued live patches now (invalid ones are dropped with a warning)."""
        with self._cond:
            pending, self._pending = self._pending, {}
        if not pending:
            return
        patch: dict[str, Any] = {}
        for path, value in pending.items():
            patch = merge_patch(patch, path_to_patch(path, value))
        try:
            self.apply_patch(patch)
        except SettingsError as exc:
            log.warning("dropping queued settings patch %s: %s", pending, exc)

    # -- persistence -------------------------------------------------------------------------

    def _mark_dirty(self) -> None:
        if self.path is None:
            return
        with self._cond:
            self._dirty_at = time.monotonic()
            self._cond.notify_all()
        self._ensure_thread()

    def _ensure_thread(self) -> None:
        with self._cond:
            if self._thread is None and not self._closed:
                self._thread = threading.Thread(target=self._run, name="settings-io", daemon=True)
                self._thread.start()

    def _run(self) -> None:
        while True:
            with self._cond:
                if self._closed:
                    return
                now = time.monotonic()
                deadlines = []
                if self._pending:
                    deadlines.append(self._pending_since + COALESCE_S)
                if self._dirty_at is not None:
                    deadlines.append(self._dirty_at + self.debounce_s)
                if not deadlines:
                    self._cond.wait()
                    continue
                wait = min(deadlines) - now
                if wait > 0:
                    self._cond.wait(wait)
                    continue
                do_drain = bool(self._pending) and now >= self._pending_since + COALESCE_S
                do_write = self._dirty_at is not None and now >= self._dirty_at + self.debounce_s
            if do_drain:
                self.drain()
            if do_write:
                self.flush()

    def flush(self) -> None:
        """Write now if there are unsaved changes (atomic)."""
        if self.path is None:
            return
        with self._lock:
            with self._cond:
                if self._dirty_at is None:
                    return
                self._dirty_at = None
            data = self._settings.model_dump_json(indent=2)
            tmp = self.path.with_name(self.path.name + ".tmp")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(data + "\n", encoding="utf-8")
                os.replace(tmp, self.path)
                self.writes += 1
            except OSError:
                log.exception("could not write settings to %s", self.path)
                with self._cond:
                    self._dirty_at = time.monotonic()

    def close(self) -> None:
        """Apply queued patches and flush; stops the worker thread."""
        self.drain()
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            t = self._thread
        if t is not None:
            t.join(2.0)
        self.flush()
