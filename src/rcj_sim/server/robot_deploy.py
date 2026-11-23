"""Robot deploy center (chunk G2): ``POST /api/robot/deploy`` runs ONE thread job that executes the ordered steps of
``hardware/deploy.py`` and records a ``deploy`` run.

* The host comes only from ``robot.connection``. The request names targets, a model id and a vision tab id; models go
  through the tester's resolver (``models/`` or the runs dir, or ``run:<id>``) and graph-referenced models must lie in
  ``models/``. Nothing in the body is ever a host or a free path.
* The job runs on the io pool (never the engine thread), streams subprocess output line by line into the job log and the
  run's ``events.log``, and holds the G1 SSH lock for its whole life so a streamer action and a deploy cannot overlap.
* The run records the targets, per-step results (``summary.steps``), the model sha256, the graph hash and, when the model
  comes from a train run (by id or by matching the run's ``model.onnx`` sha256), that run in ``parents`` so the pipeline
  Deploy chip can show lineage. No host, user or environment values are recorded.
"""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from ..hardware.deploy import (
    DeployConnection,
    ModelSource,
    StepResult,
    VisionModel,
    plan_deploy,
    run_deploy,
    sha256_file,
    parse_resolution,
    validate_rel_dst,
)
from ..hardware.robot_config import InvalidRobotConfig, ssh_target, validate_remote_dir
from ..vision.graph import VisionGraph
from .engine import Engine
from .jobs import JobCancelled, JobContext, JobInfo, JobSpec, RunSpec
from .paths import PathNotAllowed, resolve_allowed
from .robot_service import RobotService
from .runs import RunStore
from .schemas.robot import DeployRequest
from .tester import BadInput, ModelNotFound, TesterService
from .vision_tabs import TabNotFound, VisionTabs

ORDER = ("model", "vision", "calib_server")
LINEAGE_SCAN = 25  # newest succeeded train runs checked for a matching model sha


class DeployError(RuntimeError):
    """A deploy step failed (job error text names the step)."""


class DeployRejected(Exception):
    """Request problem: ``status`` is the HTTP code (404 unknown reference, 422 bad input)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def graph_hash(graph_dict: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(graph_dict, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _labels_for(onnx: Path) -> Path | None:
    for cand in (onnx.with_suffix(".labels.json"), onnx.with_name("labels.json") if onnx.name == "model.onnx" else None):
        if cand is not None and cand.is_file():
            return cand
    return None


class DeployService:
    def __init__(self, robot: RobotService, engine: Engine, runs: RunStore, tabs: VisionTabs, tester: TesterService) -> None:
        self.robot, self.engine, self.runs, self.tabs, self.tester = robot, engine, runs, tabs, tester
        self._holds_lock = False
        engine.jobs.finish_listeners.append(self._on_finish)

    # -- request -> job ------------------------------------------------------------------------------

    def start(self, req: DeployRequest) -> JobInfo:
        conn_s = self.robot.settings.get().robot.connection
        if not conn_s.host:
            raise InvalidRobotConfig("no robot host configured (set robot.connection.host)")
        conn = DeployConnection(
            ssh_target(conn_s.host, conn_s.ssh_user),
            validate_remote_dir(conn_s.vision_dir),
            validate_remote_dir(conn_s.calib_dir),
            validate_remote_dir(conn_s.models_dir),
            conn_s.calib_port,
            *self._board(),
            *self._calib_opts(),
        )
        targets = [t for t in ORDER if t in req.targets]
        root = self.engine.root_dir

        model: ModelSource | None = None
        model_id = None
        train_run: str | None = None
        if "model" in targets:
            if not req.model:
                raise DeployRejected(422, "target 'model' needs `model`")
            model, train_run = self._resolve_model(req.model)
            model_id = req.model
            if train_run is None:  # a file in models/: lineage by content (the train job also writes its ONNX there)
                train_run = self._train_run_by_sha(model.sha256)

        graph: VisionGraph | None = None
        g_hash = None
        vision_models: list[VisionModel] = []
        graph_shas: dict[str, str] = {}
        if "vision" in targets:
            if not req.tab:
                raise DeployRejected(422, "target 'vision' needs `tab`")
            graph, g_hash = self._snapshot_tab(req.tab)
            vision_models, graph_shas = self._graph_models(graph, root)

        parents: list[str] = []
        if train_run:
            parents.append(train_run)
        for sha in graph_shas.values():
            rid = self._train_run_by_sha(sha)
            if rid and rid not in parents:
                parents.append(rid)

        inputs: dict[str, Any] = {"targets": targets}
        if model is not None:
            inputs["model"] = {"id": model_id, "name": model.name, "sha256": model.sha256}
        if g_hash:
            inputs["graph_hash"] = g_hash
            inputs["tab"] = req.tab
            inputs["graph_models"] = graph_shas
        run_spec = RunSpec(
            kind="deploy",
            name="Deploy " + " + ".join(targets),
            config={"targets": targets, "model": model_id, "tab": req.tab if "vision" in targets else None},
            parents=parents,
            inputs=inputs,
        )
        spec = JobSpec(
            kind="deploy",
            title="Deploy to robot: " + ", ".join(targets),
            params={"targets": targets},
            resources={"cm5"},
            executor="thread",
            run=run_spec,
        )
        self.robot.acquire_ssh()  # RobotBusy -> 409 while a streamer action or another deploy runs
        self._holds_lock = True
        try:
            return self.engine.jobs.submit(spec, self._make_job(conn, targets, model, graph, vision_models, root))
        except BaseException:
            self._holds_lock = False
            self.robot.release_ssh()
            raise

    def _on_finish(self, info: JobInfo, _spec: JobSpec, _result: Any) -> None:
        if info.kind == "deploy" and self._holds_lock:
            self._holds_lock = False
            self.robot.release_ssh()

    def _board(self) -> tuple[int, int, float]:
        b = self.robot.settings.get().robot.calib_board
        return b.cols, b.rows, b.square_mm

    def _calib_opts(self) -> tuple[int, int, int, int, str, str]:
        """``robot.calib`` as the calibration server's start options: camera, width, height, fps, format, model."""
        c = self.robot.settings.get().robot.calib
        w, h = parse_resolution(c.resolution)
        return c.camera, w, h, c.fps, c.format, c.model

    # -- resolving references ------------------------------------------------------------------------

    def _resolve_model(self, model_id: str) -> tuple[ModelSource, str | None]:
        try:
            path, rid = self.tester.resolve(model_id)
        except ModelNotFound as exc:
            raise DeployRejected(404, str(exc)) from None
        except BadInput as exc:
            raise DeployRejected(422, str(exc)) from None
        runs_root = self.runs.root.resolve()
        name = rid if (rid and path.is_relative_to(runs_root)) else path.stem
        try:
            validate_remote_dir(name)
        except InvalidRobotConfig:
            raise DeployRejected(422, f"model file name {name!r} has characters that are not allowed on the robot") from None
        return ModelSource(path, _labels_for(path), name, sha256_file(path)), rid

    def _snapshot_tab(self, tab_id: str) -> tuple[VisionGraph, str]:
        try:
            with self.tabs.lock:
                data = copy.deepcopy(self.tabs.get(tab_id).graph.to_dict())
        except TabNotFound:
            raise DeployRejected(404, f"no vision tab {tab_id!r}") from None
        return VisionGraph.from_dict(copy.deepcopy(data)), graph_hash(data)

    def _graph_models(self, graph: VisionGraph, root: Path) -> tuple[list[VisionModel], dict[str, str]]:
        """Models referenced by ``onnx_classifier`` nodes, which must exist in ``models/``.

        The C++ embeds ``onnx_path`` verbatim and the streamer runs from the vision dir, so this graph snapshot is rewritten
        to the ``models/...`` path the file is copied to: a local absolute path would compile and then fail on the robot.
        """
        out: list[VisionModel] = []
        shas: dict[str, str] = {}
        models_root = (root / "models").resolve()
        for node in graph.nodes.values():
            if node.op != "onnx_classifier":
                continue
            mp_str = str(node.params.get("onnx_path") or node.params.get("model_path") or "").strip()
            if not mp_str:
                raise DeployRejected(422, "an ONNX node in the graph has no model path")
            try:
                abs_mp = resolve_allowed(mp_str, [models_root], base=root)
            except PathNotAllowed as exc:
                raise DeployRejected(422, f"graph model {mp_str!r}: {exc}") from None
            if not abs_mp.is_file():
                raise DeployRejected(422, f"graph model {mp_str!r} does not exist")
            model_rel = f"models/{abs_mp.relative_to(models_root).as_posix()}"
            node.params["onnx_path"] = model_rel
            candidates = [(abs_mp, model_rel)]
            lbl = abs_mp.with_suffix(".labels.json")
            if lbl.is_file():
                candidates.append((lbl, f"models/{lbl.relative_to(models_root).as_posix()}"))
            for local, rel in candidates:
                try:
                    validate_rel_dst(rel)
                except (ValueError, InvalidRobotConfig) as exc:
                    raise DeployRejected(422, f"graph model {rel!r}: {exc}") from None
                if all(v.rel_dst != rel for v in out):
                    out.append(VisionModel(local, rel))
            shas[model_rel] = sha256_file(abs_mp)
        return out, shas

    def _train_run_by_sha(self, sha: str) -> str | None:
        """The newest succeeded train run whose ``model.onnx`` artifact has this sha256 (lineage for models in ``models/``)."""
        for r in self.runs.list(kind="train")[:LINEAGE_SCAN]:
            if r.status != "succeeded":
                continue
            p = self.runs.root / r.id / "artifacts" / "model.onnx"
            try:
                if p.is_file() and sha256_file(p) == sha:
                    return r.id
            except OSError:
                continue
        return None

    # -- the job -------------------------------------------------------------------------------------

    def _make_job(self, conn, targets, model, graph, vision_models, root):  # noqa: ANN001, ANN202
        ssh, scp = self.robot.deploy_transports()
        inputs_sha = model.sha256 if model else None

        def job(ctx: JobContext) -> dict[str, Any]:
            with tempfile.TemporaryDirectory(prefix="rcj-deploy-") as work:
                steps = plan_deploy(conn, targets, Path(work), model=model, graph=graph, vision_models=vision_models, root=root)
                total = len(steps)

                def on_update(results: list[StepResult], i: int) -> None:
                    ctx.progress(i / total if total else None, f"{results[i].id}: {results[i].status}")
                    if ctx.run is not None:
                        ctx.run.update(summary={"steps": [r.to_dict() for r in results]})

                outcome, results = run_deploy(
                    steps, conn, ssh=ssh, scp=scp, on_line=ctx.log, cancel=ctx.cancelled, on_update=on_update
                )
            summary = {
                "targets": targets,
                "steps": [r.to_dict() for r in results],
                "model_sha256": inputs_sha,
                "graph_hash": ctx.run.record.inputs.get("graph_hash") if ctx.run is not None else None,
            }
            if outcome == "cancelled":
                if ctx.run is not None:
                    ctx.run.update(summary=summary)
                raise JobCancelled()
            if outcome == "failed":
                if ctx.run is not None:
                    ctx.run.update(summary=summary)
                bad = next(r for r in results if r.status == "failed")
                raise DeployError(f"step {bad.id} ({bad.label}) failed: {bad.message}")
            return summary

        return job
