"""One-flow train wizard: generate dataset -> generate held-out set -> train -> evaluate (issue #149).

``POST /api/train/wizard`` starts ONE user-visible parent job (a ``thread`` job, kind ``train.wizard``) that chains the
existing jobs as **hidden children** (``JobSpec.hidden``): Fast 2D generation (``data_generate.fast2d_spec``), training
(``train_api.train_spec``, holds ``gpu-train``) and evaluation (``tester_api.eval_spec``). The parent only polls them, so
it never blocks a request handler or the engine thread, and the children keep their own process/thread executors and
resource handling. Cancelling the parent cancels the running child (the job manager terminates ``spawn`` processes after
its grace period) and removes everything the wizard created. A failure names the stage in ``JobInfo.error``; outputs of
stages that completed before it are kept, the failed stage leaves nothing (generation/export are atomic).

Evaluation runs on a **separately generated held-out set** (different seed), never on the training data. Every name is
unique (``wiz_<time>_<rand>``) and checked against ``datasets/`` and ``models/`` so no existing file is touched.
"""

from __future__ import annotations

import json
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from ..dataset.auto_train import CLASSES_PRESET, SIZES, auto_pick, heldout_samples
from ..dataset.explorer import DatasetStore
from ..dataset.cnn_trainer import run_train
from ..dataset.generate import OLD_PREFIX, STAGING_PREFIX, run_fast2d
from ..dataset.pose_sampler import SYNTH_CLASS_PRESETS
from .data_generate import fast2d_spec, run_config
from .engine import Engine
from .jobs import JobCancelled, JobContext, JobInfo, JobSpec, RunSpec
from .runs import RunStore
from .schemas.data import GenerateSettings, StudioSettings
from .schemas.train import EvaluateBody, TrainArch, TrainPreprocess, TrainSettings
from .schemas.train_wizard import (
    WizardClassMetrics,
    WizardPlan,
    WizardPlans,
    WizardResult,
    WizardSettings,
    WizardSize,
    WizardStart,
)
from .settings import SettingsStore
from .tester import TesterService
from .tester_api import eval_spec
from .train_api import train_spec

KIND = "train.wizard"
EVAL_CONF = 0.55
HELDOUT_SEED_OFFSET = 7919
# honest ballpark for the whole flow (generate + train + evaluate); only 'small' was measured (CPU, no GPU)
TIME_ESTIMATE = {
    WizardSize.small: "about 1-3 min (measured: 1 min on a CPU-only dev machine)",
    WizardSize.medium: "about 5-15 min (extrapolated, not measured)",
    WizardSize.large: "about 20-60 min (extrapolated, not measured)",
}
STAGES = (("generate", "Generate dataset"), ("heldout", "Generate held-out set"), ("train", "Train"), ("evaluate", "Evaluate"))
# share of the overall progress bar each stage owns
WEIGHTS = {"generate": 0.15, "heldout": 0.05, "train": 0.65, "evaluate": 0.15}


class StageError(RuntimeError):
    def __init__(self, stage: str, message: str) -> None:
        super().__init__(f"Stage '{stage}' failed: {message}")
        self.stage = stage


def class_names() -> list[str]:
    return list(SYNTH_CLASS_PRESETS[CLASSES_PRESET][1])


def make_plan(size: WizardSize) -> WizardPlan:
    n = SIZES[size.value]
    pick = auto_pick(n)
    return WizardPlan(
        size=size,
        label=size.value.capitalize(),
        samples=n,
        heldout_samples=heldout_samples(n),
        settings=WizardSettings(**pick.as_dict()),
        time_estimate=TIME_ESTIMATE[size],
    )


def unique_names(root: Path) -> tuple[str, str]:
    """``(dataset, heldout)`` names (the model shares the dataset name) that collide with nothing on disk."""
    while True:
        base = f"wiz_{time.strftime('%Y%m%d-%H%M%S')}_{secrets.token_hex(2)}"
        names = (base, f"{base}_heldout")
        taken = [root / "datasets" / n for n in names] + [root / "models" / f"{base}.onnx", root / "models" / f"{base}.labels.json"]
        if not any(p.exists() for p in taken):
            return names


def cleanup(root: Path, datasets: list[str], model: str | None) -> None:
    """Remove what the wizard created: its datasets, leftover staging dirs of them and the model files."""
    droot = root / "datasets"
    for n in datasets:
        shutil.rmtree(droot / n, ignore_errors=True)
        if droot.is_dir():
            for p in droot.glob(f"{STAGING_PREFIX}{n}-*"):
                shutil.rmtree(p, ignore_errors=True)
            for p in droot.glob(f"{OLD_PREFIX}{n}-*"):
                shutil.rmtree(p, ignore_errors=True)
    if model:
        mdir = root / "models"
        for p in (mdir / f"{model}.onnx", mdir / f"{model}.labels.json"):
            p.unlink(missing_ok=True)
        if mdir.is_dir():
            for p in mdir.glob(f".export-{model}-*"):  # only this model's: another training may be exporting
                shutil.rmtree(p, ignore_errors=True)


def make_wizard_job(
    engine: Engine, runs: RunStore, store: DatasetStore, svc: TesterService, size: WizardSize, studio: StudioSettings, seed: int,
    names: tuple[str, str],
):
    root = engine.root_dir
    jobs = engine.jobs
    plan = make_plan(size)
    ds_name, held_name = names
    created_ds: list[str] = []
    model_made = False

    def gen_settings(name: str, samples: int, sd: int) -> GenerateSettings:
        return GenerateSettings(
            out_dir=f"datasets/{name}", samples=samples, seed=sd, size=64, classes_preset=CLASSES_PRESET
        )

    def job(ctx: JobContext) -> dict[str, Any]:
        nonlocal model_made
        t0 = time.monotonic()
        state = {k: "pending" for k, _ in STAGES}
        text = {k: "" for k, _ in STAGES}
        done_w = 0.0

        def publish(current: str, frac: float, msg: str) -> None:
            ctx.progress(min(done_w + WEIGHTS[current] * frac, 0.999), f"{dict(STAGES)[current]}: {msg}" if msg else dict(STAGES)[current])
            ctx.detail({"stage": current, "stages": [{"key": k, "label": lb, "state": state[k], "text": text[k]} for k, lb in STAGES]})

        def run_child(stage: str, spec: JobSpec, fn: Any) -> tuple[JobInfo, Any]:
            nonlocal done_w
            ctx.check_cancelled()
            state[stage] = "running"
            publish(stage, 0.0, "starting")
            child = jobs.submit(spec, fn)
            cancelled_sent = False
            while True:
                if ctx.cancelled.is_set() and not cancelled_sent:
                    jobs.cancel(child.id)
                    cancelled_sent = True
                info = jobs.wait(child.id, 0.1)
                if info.state not in ("queued", "running"):
                    break
                text[stage] = info.progress_text or ("waiting for gpu-train" if info.state == "queued" else "")
                publish(stage, info.progress or 0.0, text[stage])
            if ctx.cancelled.is_set() or info.state == "cancelled":
                state[stage] = "cancelled"
                raise JobCancelled()
            if info.state != "succeeded":
                state[stage] = "failed"
                text[stage] = info.error or info.state
                publish(stage, 1.0, text[stage])
                raise StageError(stage, info.error or info.state)
            state[stage] = "done"
            done_w += WEIGHTS[stage]
            publish(stage, 1.0, "done")
            return info, jobs.result(child.id)

        try:
            base = studio.model_copy()
            # 1) training dataset
            g = gen_settings(ds_name, plan.samples, seed)
            cfg = run_config(g, base)
            cfg["roi_source"] = {"kind": "none"}
            created_ds.append(ds_name)
            ds_info, _ = run_child("generate", fast2d_spec(g, cfg, root / "datasets" / ds_name, hidden=True), run_fast2d)
            # 2) held-out dataset: a different seed, never trained on
            gh = gen_settings(held_name, plan.heldout_samples, seed + HELDOUT_SEED_OFFSET)
            cfgh = run_config(gh, base)
            cfgh["roi_source"] = {"kind": "none"}
            created_ds.append(held_name)
            held_info, _ = run_child("heldout", fast2d_spec(gh, cfgh, root / "datasets" / held_name, hidden=True), run_fast2d)
            # 3) train
            s = plan.settings
            t = TrainSettings(
                dataset=ds_name, arch=TrainArch(s.arch), input_size=s.input_size, preprocess=TrainPreprocess(s.preprocess),
                epochs=s.epochs, batch_size=s.batch_size, patience=s.patience, out_onnx=f"models/{ds_name}.onnx",
            )
            out = root / "models" / f"{ds_name}.onnx"
            model_made = True  # from here on a cancel may leave an export behind
            train_info, train_res = run_child("train", train_spec(t, root / "datasets" / ds_name, out, runs, root, hidden=True), run_train)
            # 4) evaluate on the held-out set
            body = EvaluateBody(model=f"run:{train_info.run_id}", dataset=held_name, conf_thresh=EVAL_CONF)
            espec, efn = eval_spec(svc, runs, store, body, hidden=True)
            eval_info, _ = run_child("evaluate", espec, efn)
            rdir = runs.run_dir(eval_info.run_id) / "artifacts"
            ev = json.loads((rdir / "evaluation.json").read_text(encoding="utf-8"))
            conf = json.loads((rdir / "confusion.json").read_text(encoding="utf-8"))
            per = [WizardClassMetrics(class_name=str(r["class"]), precision=r["precision"], recall=r["recall"], f1=r["f1"], support=r["support"]) for r in ev["per_class"]]
            tr = train_res if isinstance(train_res, dict) else {}
            result = WizardResult(
                run_id=ctx.run.id if ctx.run is not None else "",
                size=size, dataset=ds_name, heldout_dataset=held_name, model=f"models/{ds_name}.onnx",
                dataset_run=ds_info.run_id, train_run=train_info.run_id, eval_run=eval_info.run_id,
                evaluated_on=f"held-out set '{held_name}' ({ev['total']} samples, seed {seed + HELDOUT_SEED_OFFSET}), not the training data",
                accuracy=ev["accuracy"], macro_f1=ev["macro_f1"], total=ev["total"], classes=list(conf["classes"]),
                confusion=conf["matrix"], per_class=per, settings=s,
                epochs_run=tr.get("epochs_run"), best_val_acc=tr.get("best_val_acc"), n_train=tr.get("n_train"), n_val=tr.get("n_val"),
                elapsed_s=round(time.monotonic() - t0, 1),
            )
            payload = result.model_dump(mode="json")
            if ctx.run is not None:
                ctx.run.write_json("wizard.json", payload)
                ctx.run.write_json("confusion.json", conf)
                ctx.run.write_json("per_class.json", ev["per_class"])
                ctx.run.update(
                    parents=[r for r in (ds_info.run_id, held_info.run_id, train_info.run_id, eval_info.run_id) if r],
                    inputs={"dataset": ds_name, "heldout_dataset": held_name, "model": f"models/{ds_name}.onnx"},
                )
                ctx.metric(event="wizard", accuracy=result.accuracy, macro_f1=result.macro_f1, total=result.total)
            ctx.progress(1.0, "done")
            return {k: payload[k] for k in ("size", "dataset", "heldout_dataset", "model", "evaluated_on", "accuracy", "macro_f1", "total", "elapsed_s", "dataset_run", "train_run", "eval_run")}
        except JobCancelled:
            cleanup(root, created_ds, ds_name if model_made else None)
            raise
        except StageError:
            if state.get("train") == "failed":
                cleanup(root, [], ds_name)  # nothing exported on failure; drop a stray staging dir
            raise

    return job


def register_train_wizard(
    app: FastAPI, engine: Engine, settings: SettingsStore, runs: RunStore, store: DatasetStore, svc: TesterService
) -> None:
    start_lock = threading.Lock()

    @app.get("/api/train/wizard/plans", response_model=WizardPlans)
    def plans() -> WizardPlans:
        """The three sizes with their auto-picked settings and an honest time estimate."""
        return WizardPlans(plans=[make_plan(s) for s in WizardSize], classes=class_names())

    @app.post("/api/train/wizard", response_model=JobInfo)
    def start(body: WizardStart) -> JobInfo:
        """Start the one-flow wizard job (generate -> train -> evaluate on a held-out set). 409 while one is active:
        each parent occupies an io-pool thread while it waits, and its evaluate child needs a free one."""
        plan = make_plan(body.size)
        with start_lock:
            if any(j.kind == KIND and j.state in ("queued", "running") for j in engine.jobs.list()):
                raise HTTPException(409, "a train wizard is already running; wait for it or cancel it")
            names = unique_names(engine.root_dir)
            seed = secrets.randbelow(2**30)
            fn = make_wizard_job(engine, runs, store, svc, body.size, settings.get().data.studio, seed, names)
            spec = JobSpec(
                kind=KIND,
                title=f"Train wizard ({body.size.value}, {plan.samples} samples)",
                params={"size": body.size.value, "dataset": names[0]},
                executor="thread",
                run=RunSpec(
                    kind="train-wizard", name=f"{names[0]} ({body.size.value})",
                    config={"size": body.size.value, "samples": plan.samples, "heldout_samples": plan.heldout_samples, "seed": seed,
                            "settings": plan.settings.model_dump(), "dataset": names[0], "heldout_dataset": names[1]},
                ),
            )
            return engine.jobs.submit(spec, fn)

    @app.get("/api/train/wizard/{run_id}", response_model=WizardResult)
    def result(run_id: str) -> WizardResult:
        """The result of a finished wizard run (``wizard.json`` artifact)."""
        try:
            f = runs.run_dir(run_id) / "artifacts" / "wizard.json"
        except KeyError:
            raise HTTPException(404, f"unknown run {run_id!r}") from None
        if not f.is_file():
            raise HTTPException(404, "this run has no wizard result (still running, failed or cancelled)")
        return WizardResult.model_validate_json(f.read_text(encoding="utf-8"))
