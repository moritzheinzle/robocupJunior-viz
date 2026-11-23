"""ONNX tester service (chunk D2): an LRU cache of loaded classifiers, single-sample prediction with the perturbation
pad, and the whole-dataset evaluation job. No FastAPI imports (routes live in ``tester_api.py``).

Models are addressed by an id: a path (relative to the project, or absolute) inside ``models/`` or the runs directory,
or ``run:<run_id>`` for the ``model.onnx`` artifact of a train run. The cache key is ``(path, mtime_ns)``, so a retrained
file is reloaded transparently (the key also covers the labels sidecar's mtime). The cv2 ``Net`` is not thread-safe: each cached model has a lock around setInput/forward.
Evaluation jobs load their own private ``Net`` and never contend with the interactive pad.

Evaluation records a run of kind ``eval-model`` (not ``eval``: that kind is the maze evaluation, whose summary and
artifacts have a different shape) with artifacts ``evaluation.json`` (summary + per-class), ``confusion.json``,
``per_class.json`` and ``errors.json`` (misclassified: sample id, true, predicted, confidence).
"""

from __future__ import annotations

import base64
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..dataset.cnn_trainer import (
    OnnxNetWrapper,
    evaluate_onnx_detailed,
    load_onnx_classifier,
    perturb_image_for_test,
    predict_onnx_sample,
    read_labels_meta,
)
from ..dataset.explorer import Dataset
from .jobs import JobCancelled, JobContext
from .paths import resolve_allowed
from .runs import RunStore
from .schemas.train import ClassProb, Perturb, PredictResponse, TesterModelInfo

CACHE_SIZE = 4
MAX_IMAGE_B64 = 4 * 1024 * 1024


class ModelNotFound(LookupError):
    pass


class BadInput(ValueError):
    pass


@dataclass
class LoadedModel:
    id: str
    path: Path
    mtime_ns: int
    net: OnnxNetWrapper
    classes: list[str]
    input_size: int
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def preprocess(self) -> str:
        return self.net.preprocess


def _labels_mtime_ns(path: Path) -> int:
    """mtime of the sidecar :func:`read_labels_meta` would read (0 when there is none)."""
    for p in (path.with_suffix(".labels.json"), path.with_name("labels.json")):
        try:
            return p.stat().st_mtime_ns
        except OSError:
            continue
    return 0


class ModelCache:
    """LRU of loaded models keyed by ``(path, onnx mtime_ns, labels mtime_ns)``: the export replaces the two files one
    after the other, so a load in between must not stay cached with the wrong class names."""

    def __init__(self, size: int = CACHE_SIZE) -> None:
        self.size = size
        self._items: OrderedDict[tuple[str, int, int], LoadedModel] = OrderedDict()
        self._lock = threading.Lock()
        self.loads = 0  # how often a model was actually read from disk (tests)

    def get(self, path: Path, model_id: str | None = None) -> LoadedModel:
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            raise ModelNotFound(f"model file not found: {path}") from None
        key = (str(path), mtime, _labels_mtime_ns(path))  # stamped before loading: a later change forces a reload
        with self._lock:
            hit = self._items.get(key)
            if hit is not None:
                self._items.move_to_end(key)
                return hit
        try:
            net, classes, size = load_onnx_classifier(path)
        except Exception as exc:  # noqa: BLE001  (cv2.error, bad sidecar json)
            raise BadInput(f"cannot load {path.name}: {exc}") from None
        m = LoadedModel(model_id or str(path), path, mtime, net, classes, size)
        with self._lock:
            for k in [k for k in self._items if k[0] == key[0]]:  # stale versions of the same file
                del self._items[k]
            self._items[key] = m
            self.loads += 1
            while len(self._items) > self.size:
                self._items.popitem(last=False)
        return m

    def is_loaded(self, path: Path) -> bool:
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return False
        with self._lock:
            return (str(path), mtime, _labels_mtime_ns(path)) in self._items


class TesterService:
    def __init__(self, root: Path, runs: RunStore) -> None:
        self.root = Path(root)
        self.runs = runs
        self.cache = ModelCache()

    # -- model addressing ----------------------------------------------------------------------------

    def resolve(self, model_id: str) -> tuple[Path, str | None]:
        """``(onnx path, train run id or None)`` for a model id (see the module docstring)."""
        if model_id.startswith("run:"):
            rid = model_id[4:]
            try:
                d = self.runs.run_dir(rid)
            except KeyError:
                raise ModelNotFound(f"unknown run {rid!r}") from None
            p = d / "artifacts" / "model.onnx"
            if not p.is_file():
                raise ModelNotFound(f"run {rid} has no model.onnx artifact")
            return p.resolve(), rid
        try:
            p = resolve_allowed(model_id, [self.root / "models", self.runs.root], base=self.root)
        except ValueError as exc:
            raise BadInput(str(exc)) from None
        if p.suffix.lower() != ".onnx":
            raise BadInput(f"not an .onnx file: {model_id!r}")
        if not p.is_file():
            raise ModelNotFound(f"model file not found: {model_id!r}")
        rid = None
        if p.is_relative_to(self.runs.root.resolve()):
            rel = p.relative_to(self.runs.root.resolve()).parts
            rid = rel[0] if rel else None
        return p, rid

    def load(self, model_id: str) -> LoadedModel:
        p, _rid = self.resolve(model_id)
        return self.cache.get(p, model_id)

    def _info(self, p: Path, model_id: str, source: str, name: str, run_id: str | None) -> TesterModelInfo:
        meta = read_labels_meta(p) or {}
        st = p.stat()
        return TesterModelInfo(
            id=model_id, source=source, name=name, path=str(p), run_id=run_id, size_kb=round(st.st_size / 1024.0, 1),
            mtime=st.st_mtime, classes=[str(c) for c in meta.get("classes", [])],
            input_size=int(meta["input_size"]) if "input_size" in meta else None,
            preprocess=str(meta.get("preprocess", "gray")) if meta else None,
            arch=str(meta["arch"]) if "arch" in meta else None, loaded=self.cache.is_loaded(p),
        )

    def info(self, model_id: str) -> TesterModelInfo:
        p, rid = self.resolve(model_id)
        return self._info(p, model_id, "run" if model_id.startswith("run:") else ("models" if rid is None else "file"), p.name, rid)

    def list_models(self) -> list[TesterModelInfo]:
        """ONNX files under ``models/`` and the ``model.onnx`` of every succeeded train run (newest first)."""
        out: list[TesterModelInfo] = []
        mroot = self.root / "models"
        if mroot.is_dir():
            for p in sorted(mroot.rglob("*.onnx")):
                parts = p.relative_to(mroot).parts
                if "presets" in parts or any(part.startswith(".") for part in parts):  # .export-* staging dirs
                    continue
                rel = p.relative_to(self.root).as_posix()
                out.append(self._info(p, rel, "models", p.name, None))
        for r in self.runs.list(kind="train"):
            p = self.runs.root / r.id / "artifacts" / "model.onnx"
            if r.status == "succeeded" and p.is_file():
                out.append(self._info(p, f"run:{r.id}", "run", r.name or r.id, r.id))
        return out

    # -- predict ---------------------------------------------------------------------------------------

    def predict(
        self, model_id: str, image: np.ndarray, perturb: Perturb, true_label: str | None = None
    ) -> PredictResponse:
        m = self.load(model_id)
        pert = perturb_image_for_test(
            image, noise_sigma=perturb.noise, brightness_delta=perturb.brightness, blur_k=perturb.blur,
            h_flip=perturb.hflip, rot_deg=perturb.rotation,
        )
        with m.lock:
            pred, conf, probs, ms = predict_onnx_sample(m.net, pert, m.classes, m.input_size)
        by_label = dict(probs)
        ok, png = cv2.imencode(".png", pert)
        if not ok:
            raise RuntimeError("png encode failed")
        return PredictResponse(
            model=model_id, pred=pred, conf=conf,
            probs=[ClassProb(label=c, prob=by_label.get(c, 0.0)) for c in m.classes], infer_ms=round(ms, 3),
            true_label=true_label, image_png_b64=base64.b64encode(png.tobytes()).decode("ascii"),
        )

    # -- evaluate --------------------------------------------------------------------------------------

    def make_eval_job(self, model_id: str, dataset: Dataset, conf_thresh: float):
        """``fn(ctx)`` for the thread executor."""
        path, _rid = self.resolve(model_id)

        def eval_model(ctx: JobContext) -> dict[str, Any]:
            t0 = time.monotonic()
            net, classes, size = load_onnx_classifier(path)  # private Net: no contention with the pad
            samples = _LazySamples(dataset)
            last = 0.0

            def progress(done: int, total: int) -> bool:
                nonlocal last
                now = time.monotonic()
                if now - last >= 0.1:
                    last = now
                    ctx.progress(done / max(total, 1), f"{done}/{total}")
                return not ctx.cancelled.is_set()

            ctx.log(f"Evaluating {path.name} on {dataset.name} ({len(samples)} samples)")
            ev = evaluate_onnx_detailed(net, samples, classes, size, conf_thresh=conf_thresh, on_progress=progress)
            if ev["stopped"]:
                raise JobCancelled()
            errors = [{"id": i, "true": t, "pred": p, "conf": round(c, 4)} for i, t, p, c in ev["errors"]]
            per_class = ev["per_class"]
            macro_f1 = float(np.mean([r["f1"] for r in per_class])) if per_class else 0.0
            summary = {
                "model": model_id, "dataset": dataset.name, "conf_thresh": conf_thresh, "total": ev["total"],
                "accuracy": ev["accuracy"], "macro_f1": macro_f1, "avg_ms": ev["avg_ms"],
                "low_conf_count": ev["low_conf_count"], "n_errors": len(errors), "preprocess": net.preprocess,
                "input_size": size, "classes": ev["cm_labels"], "elapsed_s": round(time.monotonic() - t0, 2),
            }
            ctx.metric(event="eval", **{k: summary[k] for k in ("accuracy", "macro_f1", "avg_ms", "total", "n_errors", "low_conf_count")})
            if ctx.run is not None:
                ctx.run.write_json("evaluation.json", {**summary, "per_class": per_class})
                ctx.run.write_json("confusion.json", {"classes": ev["cm_labels"], "matrix": ev["cm_matrix"]})
                ctx.run.write_json("per_class.json", per_class)
                ctx.run.write_json("errors.json", errors)
            ctx.progress(1.0, "done")
            return summary

        return eval_model


@dataclass
class _Sample:
    idx: int
    label: str
    image_u8: np.ndarray


class _LazySamples:
    """Sequence view over a dataset that reads each image only when iterated."""

    def __init__(self, ds: Dataset) -> None:
        self.ds = ds

    def __len__(self) -> int:
        return len(self.ds)

    def __iter__(self) -> Iterator[_Sample]:
        for i, r in enumerate(self.ds.records):
            yield _Sample(i, str(r["label"]), self.ds.image(i))


def decode_image(b64: str) -> np.ndarray:
    if len(b64) > MAX_IMAGE_B64:
        raise BadInput("image_b64 too large")
    if b64.startswith("data:") and "," in b64:
        b64 = b64.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64, validate=False)
    except ValueError:
        raise BadInput("image_b64 is not valid base64") from None
    if not raw:
        raise BadInput("image_b64 is empty")
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise BadInput("image_b64 is not a decodable image")
    return im
