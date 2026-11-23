"""CNN training REST (chunk D1): ``train`` settings, architectures, training presets and ``POST /api/train``.

Training runs as a **process** job (``dataset.cnn_trainer.run_train`` -> ``train_cnn``) holding the ``gpu-train``
resource, so torch never starves the engine and cancel is a hard kill after the grace period. The job records a
``train`` run whose parent is the latest succeeded ``dataset`` run for the dataset (lineage), with per-epoch metrics
(``event=epoch``: epoch, train/val loss + acc, lr), one ``event=final`` row (per-class F1, params, latency), a live
``detail`` payload (phase, epoch, batch, ETA) on topic ``job:<id>`` and the artifacts ``model.onnx``, ``labels.json``
(classes, input size, arch, preprocess), ``confusion.json``, ``per_class.json`` and ``bench.json``. The ONNX is also
written to ``models/`` (the configured ``out_onnx``) so the robot deploy and the old legacy desktop UI app find it.

Presets are the legacy desktop UI preset files in ``models/presets/*.json`` (same keys, both directions).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException

from ..core.victim_presets import _sanitize_name
from ..dataset.cnn_trainer import MODEL_REGISTRY, TrainConfig, get_model_spec, run_train
from ..dataset.explorer import is_dataset_dir, metadata_hash
from .engine import Engine
from .jobs import JobInfo, JobSpec, RunSpec
from .paths import PathNotAllowed, resolve_allowed
from .runs import RunStore
from .schemas.train import (
    ArchInfo,
    ArchList,
    TrainArch,
    TrainPresetInfo,
    TrainPresetSave,
    TrainPresets,
    TrainSettings,
)
from .settings import SettingsError, SettingsStore


def preset_dir(root: Path) -> Path:
    return root / "models" / "presets"


def preset_path(root: Path, name: str) -> Path:
    return preset_dir(root) / f"{_sanitize_name(name)}.json"


def settings_to_preset(t: TrainSettings) -> dict[str, Any]:
    """The legacy desktop UI preset dict for ``t``."""
    keys = [m.key for m in MODEL_REGISTRY]
    return {
        "dataset_dir": f"datasets/{t.dataset}",
        "out_onnx": t.out_onnx,
        "input_size_idx": 0 if t.input_size == 32 else 1,
        "arch_idx": keys.index(t.arch.value),
        "preprocess_idx": 1 if t.preprocess.value == "otsu" else 0,
        "epochs": t.epochs,
        "batch_size": t.batch_size,
        "lr": t.lr,
        "use_class_weights": t.class_weighted,
        "early_stop_patience": t.patience,
        "augment": t.augment,
        "real_cam_aug": t.real_cam_aug,
    }


def preset_to_patch(d: dict[str, Any]) -> dict[str, Any]:
    """A ``train`` merge-patch from a legacy desktop UI preset dict (unknown keys are dropped)."""
    p: dict[str, Any] = {}
    if "dataset_dir" in d:
        p["dataset"] = Path(str(d["dataset_dir"]).rstrip("/\\")).name
    if "out_onnx" in d:
        p["out_onnx"] = d["out_onnx"]
        p["auto_name"] = False
    if "input_size_idx" in d:
        p["input_size"] = 32 if int(d["input_size_idx"]) == 0 else 64
    if "arch_idx" in d:
        p["arch"] = get_model_spec(int(d["arch_idx"])).key
    if "preprocess_idx" in d:
        p["preprocess"] = "otsu" if int(d["preprocess_idx"]) == 1 else "gray"
    for src, dst in (
        ("epochs", "epochs"),
        ("batch_size", "batch_size"),
        ("lr", "lr"),
        ("use_class_weights", "class_weighted"),
        ("early_stop_patience", "patience"),
        ("augment", "augment"),
        ("real_cam_aug", "real_cam_aug"),
    ):
        if src in d:
            p[dst] = d[src]
    return {"train": p}


def out_onnx_path(t: TrainSettings, root: Path) -> Path:
    """Where the ONNX goes: ``models/<name>.onnx`` (auto-named from arch/size/preprocess when ``auto_name``)."""
    if t.auto_name:
        short = get_model_spec(t.arch.value).short_name
        rel = f"models/{short}_{t.input_size}x{t.input_size}_{t.preprocess.value}.onnx"
    else:
        rel = t.out_onnx
    p = resolve_allowed(rel, [root / "models"], base=root)
    if p.suffix.lower() != ".onnx":
        raise PathNotAllowed(f"out_onnx must end in .onnx (got {rel!r})")
    if p.parent.name == "presets":
        raise PathNotAllowed("out_onnx must not be inside models/presets")
    return p


def train_config(t: TrainSettings, dataset_dir: Path, out_onnx: Path) -> TrainConfig:
    return TrainConfig(
        dataset_dir=str(dataset_dir),
        out_onnx=str(out_onnx),
        input_size=int(t.input_size),
        arch=t.arch.value,
        preprocess=t.preprocess.value,
        epochs=t.epochs,
        batch_size=t.batch_size,
        lr=t.lr,
        augment=t.augment,
        real_cam_aug=t.real_cam_aug,
        class_weights=t.class_weighted,
        patience=t.patience,
    )


def latest_dataset_run(runs: RunStore, name: str) -> str | None:
    for r in runs.list(kind="dataset"):
        if r.status == "succeeded" and r.summary.get("dataset") == name:
            return r.id
    return None


def train_spec(t: TrainSettings, ds_path: Path, out: Path, runs: RunStore, root: Path, *, hidden: bool = False) -> JobSpec:
    """The ``train`` process job (``run_train``, resource ``gpu-train``) recording a ``train`` run."""
    cfg = train_config(t, ds_path, out)
    parent = latest_dataset_run(runs, t.dataset)
    config = {**t.model_dump(mode="json"), "out_onnx": str(out.relative_to(root.resolve()) if out.is_relative_to(root.resolve()) else out)}
    return JobSpec(
        kind="train",
        title=f"Train {get_model_spec(t.arch.value).short_name} {t.input_size}px on '{t.dataset}' ({t.epochs} epochs)",
        params={"cfg": cfg.__dict__.copy()},
        resources={"gpu-train"},
        executor="process",
        run=RunSpec(
            kind="train",
            name=f"{t.dataset} / {t.arch.value}",
            config=config,
            parents=[parent] if parent else [],
            inputs={"dataset": t.dataset, "dataset_hash": metadata_hash(ds_path)},
        ),
        hidden=hidden,
    )


def register_train(app: FastAPI, engine: Engine, settings: SettingsStore, runs: RunStore) -> None:
    def root() -> Path:
        return engine.root_dir

    @app.get("/api/train/archs", response_model=ArchList)
    def archs() -> ArchList:
        return ArchList(
            archs=[
                ArchInfo(key=TrainArch(m.key), short_name=m.short_name, label=m.display_name, default_input_size=m.default_input_size)
                for m in MODEL_REGISTRY
            ]
        )

    # -- presets (models/presets/*.json, legacy desktop UI format) --

    def _presets() -> TrainPresets:
        d = preset_dir(root())
        names = sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []
        return TrainPresets(presets=[TrainPresetInfo(name=n) for n in names])

    @app.get("/api/train/presets", response_model=TrainPresets)
    def list_presets() -> TrainPresets:
        return _presets()

    @app.post("/api/train/presets", response_model=TrainPresets)
    def save_preset(body: TrainPresetSave) -> TrainPresets:
        """Save the current ``train`` settings as ``models/presets/<name>.json`` (loadable by the old UI too)."""
        f = preset_path(root(), body.name)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(settings_to_preset(settings.get().train), indent=2) + "\n", encoding="utf-8")
        return _presets()

    @app.post("/api/train/presets/{name}/apply", response_model=TrainSettings)
    def apply_preset(name: str) -> TrainSettings:
        f = preset_path(root(), name)
        if not f.is_file():
            raise HTTPException(404, f"no preset {name!r}")
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("preset is not a JSON object")
            return settings.apply_patch(preset_to_patch(data)).train
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, SettingsError):
                raise HTTPException(422, detail=exc.errors or str(exc)) from None
            raise HTTPException(422, f"unreadable preset: {exc}") from None

    @app.delete("/api/train/presets/{name}", response_model=TrainPresets)
    def delete_preset(name: str) -> TrainPresets:
        f = preset_path(root(), name)
        if not f.is_file():
            raise HTTPException(404, f"no preset {name!r}")
        f.unlink()
        return _presets()

    # -- train --

    @app.post("/api/train", response_model=JobInfo)
    def train(body: TrainSettings | None = Body(default=None)) -> JobInfo:
        """Start a training job from ``train`` settings (or the posted ones) and record a ``train`` run."""
        t = body or settings.get().train
        ds_path = root() / "datasets" / t.dataset
        if "/" in t.dataset or "\\" in t.dataset or t.dataset.startswith(".") or not is_dataset_dir(ds_path):
            raise HTTPException(404, f"no dataset {t.dataset!r} (see GET /api/datasets)")
        try:
            out = out_onnx_path(t, root())
        except PathNotAllowed as exc:
            raise HTTPException(422, str(exc)) from None
        return engine.jobs.submit(train_spec(t, ds_path, out, runs, root()), run_train)
