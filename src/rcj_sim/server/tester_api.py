"""ONNX tester REST (chunk D2) on top of ``tester.py``. Model loading, inference and dataset reads run on the shared io
pool; the whole-dataset evaluation is a thread job recording an ``eval-model`` run."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TypeVar

from fastapi import FastAPI, HTTPException

from ..dataset.explorer import DatasetError, DatasetNotFound, DatasetStore
from .engine import Engine
from .jobs import JobInfo, JobSpec, RunSpec
from .runs import RunStore
from .schemas.train import (
    EvaluateBody,
    PredictBody,
    PredictResponse,
    TesterLoadBody,
    TesterModelInfo,
    TesterModels,
)
from .train_api import latest_dataset_run
from .tester import BadInput, ModelNotFound, TesterService, decode_image

T = TypeVar("T")


def eval_spec(svc: TesterService, runs: RunStore, store: DatasetStore, body: EvaluateBody, *, hidden: bool = False):
    """``(JobSpec, fn)`` of the ``eval.model`` thread job (records an ``eval-model`` run)."""
    path, train_run = svc.resolve(body.model)
    ds = store.get(body.dataset)
    ds_run = latest_dataset_run(runs, body.dataset)
    parents = [ds_run] if ds_run else []
    if train_run:
        parents.append(train_run)
    config = body.model_dump(mode="json")
    spec = JobSpec(
        kind="eval.model",
        title=f"Evaluate {path.name} on '{body.dataset}'",
        params=config,
        executor="thread",
        run=RunSpec(kind="eval-model", name=f"{path.name} @ {body.dataset}", config=config, parents=parents,
                    inputs={"dataset": body.dataset, "model": body.model}),
        hidden=hidden,
    )
    return spec, svc.make_eval_job(body.model, ds, body.conf_thresh)


def register_tester(app: FastAPI, engine: Engine, runs: RunStore, store: DatasetStore) -> TesterService:
    svc = TesterService(engine.root_dir, runs)
    app.state.tester = svc

    async def io(fn: Callable[[], T]) -> T:
        try:
            return await asyncio.get_running_loop().run_in_executor(engine.jobs.io_pool(), fn)
        except (ModelNotFound, DatasetNotFound) as exc:
            raise HTTPException(404, str(exc)) from None
        except (BadInput, DatasetError) as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/api/tester/models", response_model=TesterModels)
    async def models() -> TesterModels:
        """ONNX files under ``models/`` plus the model of every succeeded train run, with labels sidecar info."""
        return TesterModels(models=await io(svc.list_models))

    @app.post("/api/tester/load", response_model=TesterModelInfo)
    async def load(body: TesterLoadBody) -> TesterModelInfo:
        """Load a model into the LRU cache (``path`` inside models/ or the runs dir, or a train ``run_id``)."""
        if (body.path is None) == (body.run_id is None):
            raise HTTPException(422, "give exactly one of path, run_id")
        model_id = f"run:{body.run_id}" if body.run_id else str(body.path)

        def work() -> TesterModelInfo:
            svc.load(model_id)
            return svc.info(model_id)

        return await io(work)

    @app.post("/api/tester/predict", response_model=PredictResponse)
    async def predict(body: PredictBody) -> PredictResponse:
        """Class probabilities for one sample (``dataset`` + ``sample_id``) or an uploaded image, after the
        perturbations; the response carries the perturbed image."""
        if (body.sample_id is None) == (body.image_b64 is None):
            raise HTTPException(422, "give exactly one of sample_id (with dataset) or image_b64")
        if body.sample_id is not None and not body.dataset:
            raise HTTPException(422, "sample_id needs a dataset")

        def work() -> PredictResponse:
            true_label = None
            if body.image_b64 is not None:
                img = decode_image(body.image_b64)
            else:
                ds = store.get(str(body.dataset))
                img = ds.image(int(body.sample_id))  # type: ignore[arg-type]
                true_label = str(ds.records[int(body.sample_id)]["label"])  # type: ignore[arg-type]
            return svc.predict(body.model, img, body.perturb, true_label)

        return await io(work)

    @app.post("/api/tester/evaluate", response_model=JobInfo)
    async def evaluate(body: EvaluateBody) -> JobInfo:
        """Evaluate a model on a whole dataset: a thread job (``eval.model``) recording an ``eval-model`` run with
        accuracy, per-class P/R/F1 (``per_class.json``), the confusion matrix and the misclassified samples
        (``errors.json``: id, true, predicted, confidence)."""

        def work() -> JobInfo:
            spec, fn = eval_spec(svc, runs, store, body)
            return engine.jobs.submit(spec, fn)

        return await io(work)

    return svc
