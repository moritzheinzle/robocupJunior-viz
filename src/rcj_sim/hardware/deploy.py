"""Robot deploy as ordered steps: ONNX model, vision C++ pipeline (copy + compile) and the calibration server.

This unifies what the legacy desktop UI app did in four separate places (``deploy_onnx_to_cm5``, ``deploy_vision_cpp_to_cm5`` via
``deploy_and_compile_cm5_vision``, ``deploy_and_start_on_pi`` + ``deploy.sh``) into one plan of :class:`Step` objects
that take a :class:`DeployConnection` (target + remote dirs) and an injectable ssh/scp transport. No threads and no UI
state: the caller runs :func:`run_deploy` on a worker thread and passes ``on_line`` (streamed output) and ``cancel``.

Transports match :mod:`streamer` (``ssh(target, cmd, *, timeout)``, ``scp(target, paths, dest, *, timeout)`` returning
``CompletedProcess``) and may additionally accept ``on_line`` / ``cancel`` keywords for live output and cancellation;
a transport without them still works (its output is logged after the call and cancel is only checked between steps).

Remote paths in commands go through :func:`robot_config.remote_path` (``~`` expands through ``$HOME``); scp
destinations through :func:`robot_config.scp_dest`.
"""

from __future__ import annotations

import hashlib
import inspect
import shlex
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .cm5_transport import scp_stream, ssh_stream
from .robot_config import remote_path, scp_dest, validate_remote_dir

TARGETS = ("model", "vision", "calib_server")
Target = Literal["model", "vision", "calib_server"]

COMPILE_TIMEOUT_S = 120.0
LOG_TAIL_CHARS = 400

Line = Callable[[str], None]


class DeployCancelled(Exception):
    """The cancel event was set while a step ran."""


class StepError(RuntimeError):
    """A step failed; the message names what went wrong (exit code, tail of the output)."""


@dataclass(frozen=True)
class DeployConnection:
    """What the steps need to know about the robot. The host/user only ever reach the transports via ``target``."""

    target: str  # ``user@host`` or host (validated by robot_config.ssh_target)
    vision_dir: str
    calib_dir: str
    models_dir: str
    calib_port: int = 8766
    board_cols: int = 9
    board_rows: int = 6
    square_mm: float = 25.0
    # ``robot.calib`` settings; the defaults are what ``pi_calib_hub.deploy_and_start_on_pi`` always started the server with
    calib_camera: int = 0
    calib_width: int = 640
    calib_height: int = 480
    calib_fps: int = 15
    calib_format: str = "yuv420"
    calib_model: str = "fisheye"


@dataclass(frozen=True)
class ModelSource:
    """An ONNX file (+ optional labels sidecar) to ship as ``<name>.onnx`` / ``<name>.labels.json``."""

    onnx: Path
    labels: Path | None
    name: str
    sha256: str


@dataclass(frozen=True)
class VisionModel:
    """A model referenced by the graph: local file and its destination relative to ``vision_dir``."""

    local: Path
    rel_dst: str


@dataclass
class StepResult:
    id: str
    target: str
    label: str
    command: str  # what runs on the robot (ssh command / scp destination), never the host
    status: Literal["pending", "running", "ok", "failed", "cancelled", "skipped"] = "pending"
    message: str = ""
    started: float | None = None
    duration_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Step:
    id: str
    target: str
    label: str
    command: str
    run: Callable[[DeployIO], None] = field(repr=False)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _accepts(fn: Callable[..., Any], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class DeployIO:
    """One step's view of the robot: ``ssh`` and ``scp`` with streamed output, cancel and error mapping."""

    def __init__(self, target: str, ssh: Callable[..., Any], scp: Callable[..., Any], on_line: Line, cancel: threading.Event) -> None:
        self._target, self._ssh, self._scp = target, ssh, scp
        self.on_line, self.cancel = on_line, cancel

    def log(self, line: str) -> None:
        self.on_line(line)

    def ssh(self, remote_cmd: str, *, timeout: float = 15.0) -> None:
        self.log(f"$ ssh {remote_cmd}")
        self._invoke(self._ssh, (self._target, remote_cmd), timeout, "ssh")

    def scp(self, local: list[Path], dest: str, *, timeout: float = 30.0) -> None:
        self.log(f"$ scp {' '.join(p.name for p in local)} -> {dest}")
        self._invoke(self._scp, (self._target, list(local), dest), timeout, "scp")

    def _invoke(self, fn: Callable[..., Any], args: tuple[Any, ...], timeout: float, what: str) -> None:
        if self.cancel.is_set():
            raise DeployCancelled()
        kw: dict[str, Any] = {"timeout": timeout}
        streams = _accepts(fn, "on_line") and _accepts(fn, "cancel")
        if streams:
            kw.update(on_line=self.on_line, cancel=self.cancel)
        try:
            res = fn(*args, **kw)
        except subprocess.TimeoutExpired:
            raise StepError(f"{what} timed out after {timeout:.0f}s") from None
        except OSError as exc:
            raise StepError(f"{what} could not run: {exc}") from None
        out = ((res.stdout or "") + (("\n" + res.stderr) if res.stderr else "")).strip()
        if not streams:
            for line in out.splitlines():
                self.on_line(line[:2000])
        if self.cancel.is_set():
            raise DeployCancelled()
        if res.returncode != 0:
            tail = out[-LOG_TAIL_CHARS:]
            raise StepError(f"{what} exit {res.returncode}" + (f": {tail}" if tail else ""))


# -- step builders ------------------------------------------------------------------------------------------------


def _model_steps(c: DeployConnection, m: ModelSource, work: Path) -> list[Step]:
    rdir = remote_path(c.models_dir)
    staged: list[Path] = []

    def stage(io: DeployIO) -> None:
        # Copy first so what is hashed is what is sent, and run artifacts get their robot-side names.
        dst = work / f"{m.name}.onnx"
        shutil.copy2(m.onnx, dst)
        if sha256_file(dst) != m.sha256:
            raise StepError("model file changed since the deploy was requested")
        staged.append(dst)
        if m.labels is not None:
            lbl = work / f"{m.name}.labels.json"
            shutil.copy2(m.labels, lbl)
            staged.append(lbl)
        io.log(f"staged {dst.name} (sha256 {m.sha256[:12]})")

    mkdir = f"mkdir -p {rdir}"
    dest = scp_dest(c.models_dir) + "/"
    return [
        Step("model.stage", "model", "Stage model files", "(local)", stage),
        Step("model.mkdir", "model", "Create models directory", mkdir, lambda io: io.ssh(mkdir, timeout=15)),
        Step("model.copy", "model", "Copy model", f"scp -> {dest}", lambda io: io.scp(staged, dest, timeout=30)),
    ]


def _vision_steps(c: DeployConnection, graph: Any, models: list[VisionModel], cm5_src: Path, work: Path) -> list[Step]:
    rdir = remote_path(c.vision_dir)
    dest_root = scp_dest(c.vision_dir)
    files: list[Path] = []

    def export(io: DeployIO) -> None:
        from ..vision.cpp_export import export_graph_to_cpp

        cpp = cm5_src / "rcj_vision_stream.cpp"
        if not cpp.is_file():
            raise StepError(f"{cpp.name} not found in {cm5_src.name}/")
        hpp = work / "pipeline.hpp"
        export_graph_to_cpp(graph, hpp)
        files.append(hpp)
        files.append(cpp)
        script = cm5_src / "build_and_run.sh"
        if script.is_file():
            files.append(script)
        io.log(f"exported pipeline.hpp ({hpp.stat().st_size} bytes)")

    mkdir = f"mkdir -p {rdir}"
    steps = [
        Step("vision.export", "vision", "Export C++ pipeline", "(local)", export),
        Step("vision.mkdir", "vision", "Create vision directory", mkdir, lambda io: io.ssh(mkdir, timeout=15)),
        Step("vision.copy", "vision", "Copy streamer sources", f"scp -> {dest_root}/", lambda io: io.scp(files, dest_root + "/", timeout=30)),
    ]
    for i, vm in enumerate(models):
        parent = Path(vm.rel_dst).parent.as_posix()
        target_path = f"{dest_root}/{vm.rel_dst}"
        mk = f"mkdir -p {rdir}/{shlex.quote(parent)}" if parent and parent != "." else None

        def copy_model(io: DeployIO, vm: VisionModel = vm, mk: str | None = mk, target_path: str = target_path) -> None:
            if mk:
                io.ssh(mk, timeout=10)
            io.scp([vm.local], target_path, timeout=60)

        steps.append(Step(f"vision.model.{i}", "vision", f"Copy {Path(vm.rel_dst).name}", f"{(mk + '; ') if mk else ''}scp -> {target_path}", copy_model))
    build = (
        f"cd {rdir} && chmod +x build_and_run.sh && "
        "g++ -std=c++20 -O3 -march=native -pthread rcj_vision_stream.cpp "
        "$(pkg-config --cflags --libs opencv4) -o rcj_vision_stream"
    )
    steps.append(Step("vision.compile", "vision", "Compile on the robot", build, lambda io: io.ssh(build, timeout=COMPILE_TIMEOUT_S)))
    return steps


def parse_resolution(text: str) -> tuple[int, int]:
    """``"640x480"`` -> ``(640, 480)``."""
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise ValueError(f"bad resolution {text!r}, expected WIDTHxHEIGHT") from None
    if w <= 0 or h <= 0:
        raise ValueError(f"bad resolution {text!r}")
    return w, h


def calib_start_command(c: DeployConnection) -> str:
    q = remote_path(c.calib_dir)
    return (
        f"if [ -f {q}/calib_server.pid ]; then kill $(cat {q}/calib_server.pid) 2>/dev/null || true; fi; "
        f"sleep 0.2; "
        f"setsid python3 {q}/pi_libcamera_calib.py --serve --port {int(c.calib_port)} "
        f"--camera {int(c.calib_camera)} --width {int(c.calib_width)} --height {int(c.calib_height)} --fps {int(c.calib_fps)} "
        f"--format {shlex.quote(c.calib_format)} "
        f"--cols {int(c.board_cols)} --rows {int(c.board_rows)} --square-mm {float(c.square_mm)} "
        f"--model {shlex.quote(c.calib_model)} --board-dir {q}/calib_boards "
        f"--out {q}/fisheye_calib.json > {q}/calib_server.log 2>&1 < /dev/null & "
        f"echo $! > {q}/calib_server.pid; "
        # a server that dies on startup (camera busy, missing module) must fail this step
        f"sleep 1; kill -0 $(cat {q}/calib_server.pid) 2>/dev/null || {{ tail -n 20 {q}/calib_server.log; exit 1; }}"
    )


def _calib_steps(c: DeployConnection, script: Path) -> list[Step]:
    q = remote_path(c.calib_dir)
    mkdir = f"mkdir -p {q}"
    chmod = f"chmod +x {q}/pi_libcamera_calib.py"
    start = calib_start_command(c)
    dest = f"{scp_dest(c.calib_dir)}/pi_libcamera_calib.py"

    def copy(io: DeployIO) -> None:
        if not script.is_file():
            raise StepError(f"{script.name} not found")
        io.scp([script], dest, timeout=30)

    return [
        Step("calib.mkdir", "calib_server", "Create calibration directory", mkdir, lambda io: io.ssh(mkdir, timeout=15)),
        Step("calib.copy", "calib_server", "Copy calibration script", f"scp -> {dest}", copy),
        Step("calib.chmod", "calib_server", "Make script executable", chmod, lambda io: io.ssh(chmod, timeout=15)),
        Step("calib.start", "calib_server", "Restart calibration server", start, lambda io: io.ssh(start, timeout=20)),
    ]


def plan_deploy(
    conn: DeployConnection,
    targets: list[str],
    work: Path,
    *,
    model: ModelSource | None = None,
    graph: Any = None,
    vision_models: list[VisionModel] | None = None,
    root: Path,
) -> list[Step]:
    """Steps in the fixed order model -> vision -> calib_server, whatever order ``targets`` came in."""
    unknown = [t for t in targets if t not in TARGETS]
    if unknown:
        raise ValueError(f"unknown deploy target {unknown[0]!r}")
    steps: list[Step] = []
    if "model" in targets:
        if model is None:
            raise ValueError("target 'model' needs a model")
        steps += _model_steps(conn, model, work)
    if "vision" in targets:
        if graph is None:
            raise ValueError("target 'vision' needs a graph")
        steps += _vision_steps(conn, graph, vision_models or [], root / "cm5", work)
    if "calib_server" in targets:
        steps += _calib_steps(conn, root / "scripts" / "pi_libcamera_calib.py")
    return steps


def validate_rel_dst(rel: str) -> str:
    """A relative destination below the deploy dir: no ``..``, no absolute/``~`` paths, plain characters only."""
    p = Path(rel)
    if p.is_absolute() or rel.startswith("~") or ".." in p.parts or not p.parts:
        raise ValueError(f"unsafe remote destination {rel!r}")
    return validate_remote_dir(p.as_posix())


# -- runner -------------------------------------------------------------------------------------------------------


def run_deploy(
    steps: list[Step],
    conn: DeployConnection,
    *,
    ssh: Callable[..., Any] = ssh_stream,
    scp: Callable[..., Any] = scp_stream,
    on_line: Line = lambda _l: None,
    cancel: threading.Event | None = None,
    on_update: Callable[[list[StepResult], int], None] | None = None,
) -> tuple[Literal["ok", "failed", "cancelled"], list[StepResult]]:
    """Run ``steps`` in order. The first failure (or cancel) stops the rest, which are reported as ``skipped``.

    ``on_update(results, index)`` is called when a step starts and when it ends.
    """
    cancel = cancel or threading.Event()
    results = [StepResult(s.id, s.target, s.label, s.command) for s in steps]
    io = DeployIO(conn.target, ssh, scp, on_line, cancel)
    outcome: Literal["ok", "failed", "cancelled"] = "ok"

    def update(i: int) -> None:
        if on_update is not None:
            on_update(results, i)

    for i, (step, res) in enumerate(zip(steps, results, strict=True)):
        if outcome != "ok":
            res.status = "skipped"
            continue
        res.status, res.started = "running", time.time()
        update(i)
        on_line(f"== {step.id}: {step.label}")
        t0 = time.monotonic()
        try:
            step.run(io)
            res.status = "ok"
        except DeployCancelled:
            res.status, res.message, outcome = "cancelled", "cancelled", "cancelled"
        except StepError as exc:
            res.status, res.message, outcome = "failed", str(exc), "failed"
        except (OSError, ValueError, shutil.Error) as exc:
            res.status, res.message, outcome = "failed", f"{type(exc).__name__}: {exc}", "failed"
        res.duration_s = round(time.monotonic() - t0, 3)
        if res.status != "ok":
            on_line(f"!! {step.id} {res.status}: {res.message}")
        update(i)
    if outcome == "ok" and cancel.is_set():
        outcome = "cancelled"
    return outcome, results
