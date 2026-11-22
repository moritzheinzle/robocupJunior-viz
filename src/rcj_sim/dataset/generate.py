"""Dataset generation plumbing shared by the web jobs: staged output, atomic commit, run artifacts, Fast 2D worker.

Cancel/rollback contract: a generator writes into a hidden staging directory (``<datasets>/.gen-<id>``) next to the
target. Only after it finished successfully is the staging directory swapped in for the target (``commit``); a
cancelled, failed or killed job leaves the target exactly as it was. For ``append`` the staging directory starts as
a copy of the target. A staging directory left behind by a killed process is removed by :func:`reap_staging`.
The swap is two ``rename`` calls (target -> ``.old-<id>``, staging -> target), not a single atomic operation; the
window in between is microseconds and a failure of the second rename restores the target.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .explorer import Dataset, DatasetError, atlas_png, metadata_hash, preview_ids
from .variance import SmileyVarianceConfig

STAGING_PREFIX = ".gen-"
OLD_PREFIX = ".old-"
PREVIEW_ARTIFACT = "preview.png"
SUMMARY_ARTIFACT = "dataset.json"
PREVIEW_N = 64
PREVIEW_CELL = 64
PREVIEW_COLS = 8

# DatasetGen keys accepted by iter_generate_fast_2d_dataset (everything but out_dir / smiley_var / append)
FAST2D_KEYS = (
    "num_samples", "size", "seed", "class_preset_idx", "group_unknown", "bw_mode", "perspective_max_deg", "noise_max",
    "white_outside", "fake_white_ratio", "rim_pad_min", "rim_pad_max", "blur_prob", "jpeg_min", "gain_min", "gain_max",
)


def make_staging(target: Path, *, append: bool) -> Path:
    """A fresh staging directory next to ``target`` (a copy of it when appending to an existing dataset)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.parent / f"{STAGING_PREFIX}{target.name}-{uuid.uuid4().hex[:8]}"
    if append and target.is_dir():
        shutil.copytree(target, stage)
    else:
        stage.mkdir()
    return stage


def commit(stage: Path, target: Path) -> None:
    """Replace ``target`` with the finished ``stage`` directory (see the module docstring)."""
    if not target.exists():
        os.rename(stage, target)
        return
    old = target.parent / f"{OLD_PREFIX}{target.name}-{uuid.uuid4().hex[:8]}"
    os.rename(target, old)
    try:
        os.rename(stage, target)
    except BaseException:
        os.rename(old, target)
        raise
    shutil.rmtree(old, ignore_errors=True)


def discard(stage: Path | None) -> None:
    if stage is not None:
        shutil.rmtree(stage, ignore_errors=True)


def reap_staging(datasets_root: Path) -> int:
    """Remove staging/old directories left behind by a killed process. Call before any generation job runs."""
    n = 0
    if datasets_root.is_dir():
        for p in datasets_root.iterdir():
            if p.is_dir() and p.name.startswith((STAGING_PREFIX, OLD_PREFIX)):
                shutil.rmtree(p, ignore_errors=True)
                n += 1
    return n


def dataset_result(target: Path, config: dict[str, Any], added: int, elapsed_s: float) -> dict[str, Any]:
    """The run summary of a finished dataset (counts per class, size, content hash)."""
    ds = Dataset.load(target)
    size = ds.size()
    return {
        "dataset": target.name,
        "out_dir": str(target),
        "total": len(ds),
        "added": int(added),
        "counts": ds.class_counts(),
        "size": list(size) if size else None,
        "content_hash": metadata_hash(target),
        "elapsed_s": round(elapsed_s, 2),
        "mode": config.get("mode"),
        "format": config.get("format"),
    }


def write_run_artifacts(artifacts_dir: Path, target: Path, config: dict[str, Any], result: dict[str, Any]) -> None:
    """``preview.png`` (a small atlas spread over the classes) and ``dataset.json`` (config + counts) for a run."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    try:
        ds = Dataset.load(target)
        ids = preview_ids(ds, PREVIEW_N)
        png, _w, _h = atlas_png([ds.image(i) for i in ids], PREVIEW_CELL, PREVIEW_COLS)
        (artifacts_dir / PREVIEW_ARTIFACT).write_bytes(png)
    except DatasetError:
        pass  # empty dataset: no preview
    (artifacts_dir / SUMMARY_ARTIFACT).write_text(
        json.dumps({"config": config, **result}, indent=2, default=str) + "\n", encoding="utf-8"
    )


def smiley_var_from_dict(d: dict[str, Any] | None) -> SmileyVarianceConfig:
    cfg = SmileyVarianceConfig()
    for k, v in (d or {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def run_fast2d(params: dict[str, Any], emit: Callable[..., None], cancel_evt: Any) -> dict[str, Any]:
    """Process-executor job: ``fn(params, emit, cancel_evt)``. ``params`` is picklable:

    ``out_dir`` (absolute target), ``append``, ``kwargs`` (see ``FAST2D_KEYS``), ``smiley`` (dict), ``config`` (echoed
    into the artifacts) and ``_run_dir`` (added by the job manager when the job records a run).
    """
    from .synth_2d import iter_generate_fast_2d_dataset

    t0 = time.monotonic()
    target = Path(params["out_dir"])
    append = bool(params.get("append")) and target.is_dir()
    stage = make_staging(target, append=append)
    committed = False
    try:
        total = int(params["kwargs"]["num_samples"])
        added = 0
        last = 0.0
        gen = iter_generate_fast_2d_dataset(
            out_dir=stage, append=append, smiley_var=smiley_var_from_dict(params.get("smiley")), **params["kwargs"]
        )
        for done, tot, _gt, _fp, _miss, res in gen:
            if cancel_evt.is_set():
                gen.close()
                return {"cancelled": True}
            now = time.monotonic()
            if now - last >= 0.05 or done == tot:
                last = now
                emit("progress", {"frac": done / max(total, 1), "text": f"{done}/{tot}"})
            if res is not None:
                added = int(res["added"])
        if cancel_evt.is_set():
            return {"cancelled": True}
        commit(stage, target)
        committed = True
        result = dataset_result(target, params.get("config", {}), added, time.monotonic() - t0)
        _record(params, emit, target, result)
        return result
    finally:
        if not committed:
            discard(stage)


def _record(params: dict[str, Any], emit: Callable[..., None], target: Path, result: dict[str, Any]) -> None:
    for label, n in result["counts"].items():
        emit("metric", {"event": "class_count", "label": label, "count": n})
    emit("metric", {"event": "dataset", "total": result["total"], "added": result["added"], "classes": len(result["counts"])})
    run_dir = params.get("_run_dir")
    if run_dir:
        write_run_artifacts(Path(run_dir) / "artifacts", target, params.get("config", {}), result)
