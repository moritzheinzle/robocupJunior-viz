"""Dataset generation REST + jobs (chunk C2): ``data.generate`` presets, ROI scripts and ``POST /api/data/generate``.

* Fast 2D runs as a **process** job (``dataset.generate.run_fast2d``, picklable params, progress through ``emit``).
* 3D PBR runs as a **GL-slice** job holding the ``scene`` resource; one slice per sample. The pose/lighting/noise
  variance comes from ``data.studio`` and the smiley style from ``data.studio.smiley`` (snapshotted into the run).
* Both write into a staging directory and swap it in on success, so a cancel/failure leaves the target untouched
  (``dataset/generate.py`` documents the rollback). Every job records a ``dataset`` run: config, per-class counts as
  metrics, ``preview.png`` (atlas of up to 64 samples) and ``dataset.json`` as artifacts.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException

from ..core.victim_presets import _sanitize_name
from ..dataset.generate import (
    FAST2D_KEYS,
    commit,
    dataset_result,
    discard,
    make_staging,
    reap_staging,
    run_fast2d,
    smiley_var_from_dict,
    write_run_artifacts,
)
from ..dataset.presets import DATASET_GEN_PRESETS, get_dataset_roi_script_options, resolve_roi_graph
from ..dataset.variance import CATEGORY_KEYS, filter_victims_by_category
from ..vision.graph import VisionGraph
from ..vision.presets import build_preset_graph
from .engine import Engine
from .eval_job import graph_hash
from .jobs import JobContext, JobInfo, JobSpec, RunSpec
from .paths import PathNotAllowed, resolve_allowed
from .schemas.data import (
    ROI_MODE_INDEX,
    GenerateSettings,
    GenFormat,
    GenMode,
    GenPresetApplied,
    GenPresetInfo,
    GenPresetSave,
    GenPresets,
    RoiMode,
    RoiScript,
    RoiScripts,
    SmileyStyleSettings,
    StudioSettings,
    studio_config,
)
from .settings import SettingsError, SettingsStore
from .vision_tabs import TabNotFound, VisionTabs

DIFFICULTIES = ("off", "easy", "medium", "hard")
RESERVED_NAMES = ("presets",)

# legacy desktop UI preset key -> ``data.generate`` field (see dataset/presets.py::DATASET_GEN_PRESETS)
_DIRECT = {
    "dataset_out_dir": "out_dir",
    "dataset_append": "append",
    "dataset_group_unknown": "group_unknown",
    "dataset_samples": "samples",
    "dataset_seed": "seed",
    "dataset_fast2d_persp_deg": "persp_deg",
    "dataset_fast2d_noise_max": "noise_max",
    "dataset_fast2d_white_outside": "white_outside",
    "dataset_fast2d_fake_white_ratio": "fake_white_ratio",
    "dataset_fast2d_rim_pad_min": "rim_pad_min",
    "dataset_fast2d_rim_pad_max": "rim_pad_max",
    "dataset_fast2d_blur_prob": "blur_prob",
    "dataset_fast2d_jpeg_min": "jpeg_min",
    "dataset_fast2d_gain_min": "gain_min",
    "dataset_fast2d_gain_max": "gain_max",
    "dataset_studio_1wall": "studio_3tile",
    "dataset_synth_all": "vary_image",
    "dataset_save_fp": "save_fp",
    "dataset_include_wall_fakes": "include_wall_fakes",
    "dataset_curriculum_seed": "curriculum_seed",
}
_ROI_MODES = ("vision_iou", "ground_truth", "vision")


def roi_script_list(root: Path) -> list[RoiScript]:
    out: list[RoiScript] = []
    for label, kind, ref in get_dataset_roi_script_options(root, use_cache=False):
        if kind == "active":
            sid = "active"
        elif kind == "preset":
            sid = f"preset:{label.removeprefix('Preset: ')}"
        else:
            sid = f"file:{Path(str(ref)).name}"
        out.append(RoiScript(id=sid, label=label, kind=kind))
    return out


def roi_script_index(root: Path, script_id: str) -> int:
    """Index into ``get_dataset_roi_script_options`` for a ``data.generate.roi_script`` id (0 = active)."""
    for i, s in enumerate(roi_script_list(root)):
        if s.id == script_id:
            return i
    raise KeyError(script_id)


def legacy_preset_to_patch(d: dict[str, Any], root: Path) -> dict[str, Any]:
    """A settings merge-patch from a legacy desktop UI-style preset dict (built-ins and ``datasets/presets/*.json`` made by the
    old UI). Keys the web settings do not know are dropped."""
    gen: dict[str, Any] = {k2: d[k1] for k1, k2 in _DIRECT.items() if k1 in d}
    if "dataset_gen_mode" in d:
        gen["mode"] = "pbr3d" if int(d["dataset_gen_mode"]) == 1 else "fast2d"
    cls = d.get("dataset_fast2d_preset_idx", d.get("dataset_synth_preset_idx"))
    if cls is not None:
        gen["classes_preset"] = int(cls)
    if "dataset_fast2d_size_idx" in d:
        gen["size"] = 64 if int(d["dataset_fast2d_size_idx"]) == 1 else 32
    bw = d.get("dataset_gt_bw", d.get("dataset_fast2d_bw"))
    if bw is not None:
        gen["format"] = "otsu" if bw else "gray"
    if "dataset_roi_mode" in d:
        gen["roi_mode"] = _ROI_MODES[min(max(int(d["dataset_roi_mode"]), 0), 2)]
    if "dataset_curriculum_idx" in d:
        gen["difficulty"] = DIFFICULTIES[min(max(int(d["dataset_curriculum_idx"]), 0), 3)]
    if "dataset_roi_script_idx" in d:
        scripts = roi_script_list(root)
        gen["roi_script"] = scripts[min(max(int(d["dataset_roi_script_idx"]), 0), len(scripts) - 1)].id
    studio: dict[str, Any] = {}
    sv = d.get("smiley_var")
    if isinstance(sv, dict):
        known = SmileyStyleSettings.model_fields
        studio["smiley"] = {k: v for k, v in sv.items() if k in known}
    return {"data": {"generate": gen, **({"studio": studio} if studio else {})}}


def preset_dir(root: Path) -> Path:
    return root / "datasets" / "presets"


def user_preset_path(root: Path, name: str) -> Path:
    return preset_dir(root) / f"{_sanitize_name(name)}.json"


def list_user_presets(root: Path) -> list[str]:
    d = preset_dir(root)
    return sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []


def preset_to_patch(name: str, root: Path) -> dict[str, Any] | None:
    """The patch for a user preset (web format or old legacy desktop UI dump) or a built-in; None when unknown."""
    f = user_preset_path(root, name)
    if f.is_file():
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data.get("generate"), dict):
            patch: dict[str, Any] = {"data": {"generate": data["generate"]}}
            if isinstance(data.get("smiley"), dict):
                patch["data"]["studio"] = {"smiley": data["smiley"]}
            return patch
        return legacy_preset_to_patch(data, root)
    for pname, cfg in DATASET_GEN_PRESETS:
        if pname == name:
            return legacy_preset_to_patch(cfg, root)
    return None


# -- config -> job params ----------------------------------------------------------------------------------------


def fast2d_kwargs(g: GenerateSettings) -> dict[str, Any]:
    kw = {
        "num_samples": g.samples,
        "size": int(g.size),
        "seed": g.seed,
        "class_preset_idx": g.classes_preset,
        "group_unknown": g.group_unknown,
        "bw_mode": g.format == GenFormat.otsu,
        "perspective_max_deg": g.persp_deg,
        "noise_max": g.noise_max,
        "white_outside": g.white_outside,
        "fake_white_ratio": g.fake_white_ratio,
        "rim_pad_min": g.rim_pad_min,
        "rim_pad_max": max(g.rim_pad_min, g.rim_pad_max),
        "blur_prob": g.blur_prob,
        "jpeg_min": g.jpeg_min,
        "gain_min": g.gain_min,
        "gain_max": max(g.gain_min, g.gain_max),
    }
    assert set(kw) == set(FAST2D_KEYS)
    return kw


def run_config(g: GenerateSettings, studio: StudioSettings) -> dict[str, Any]:
    """Everything that shaped the dataset (stored in the run): the generate settings, the smiley style and, for 3D, the
    pose/lighting/noise variance."""
    cfg: dict[str, Any] = g.model_dump(mode="json")
    cfg["smiley"] = studio.smiley.model_dump(mode="json")
    if g.mode == GenMode.pbr3d:
        cfg["variance"] = {
            "pose": studio.pose.model_dump(mode="json"),
            "lighting": studio.lighting.model_dump(mode="json"),
            "noise": studio.noise.model_dump(mode="json"),
        }
    return cfg


def fast2d_spec(g: GenerateSettings, config: dict[str, Any], out: Path, *, hidden: bool = False) -> JobSpec:
    """The Fast 2D process job (``run_fast2d``) for ``g``; ``config`` is :func:`run_config` plus ``roi_source``."""
    params = {"out_dir": str(out), "append": g.append, "kwargs": fast2d_kwargs(g), "smiley": config["smiley"], "config": config}
    return JobSpec(
        kind="dataset.fast2d",
        title=f"Fast 2D dataset '{out.name}' ({g.samples} samples)",
        params=params,
        executor="process",
        run=RunSpec(kind="dataset", name=out.name, config=config),
        hidden=hidden,
    )


def resolve_out_dir(g: GenerateSettings, root: Path) -> Path:
    """``out_dir`` must be ``datasets/<name>`` inside the project (so the explorer lists it)."""
    droot = (root / "datasets").resolve()
    p = resolve_allowed(g.out_dir, [droot], base=root)
    if p.parent != droot or p.name.startswith(".") or p.name in RESERVED_NAMES:
        raise PathNotAllowed(f"out_dir must be datasets/<name> (got {g.out_dir!r})")
    return p


# -- ROI source ---------------------------------------------------------------------------------------------------


class RoiSourceError(ValueError):
    """``roi_script='active'`` cannot be resolved (no active tab, empty graph, no output node)."""


def snapshot_active_tab(tabs: VisionTabs, *, require_output: bool = True) -> tuple[VisionGraph, dict[str, Any]]:
    """A deep copy of the active Vision tab's graph taken now (under the tab lock) and its source record. Later edits of
    the tab do not reach the copy. Raises :class:`RoiSourceError` for a missing tab, an empty graph or no output node."""
    with tabs.lock:
        try:
            tab = tabs.get(tabs.active)
        except TabNotFound:
            raise RoiSourceError("ROI script 'Active Vision Tab': there is no active Vision tab") from None
        graph = VisionGraph.from_dict(copy.deepcopy(tab.graph.to_dict()))
        tab_id, name = tab.id, tab.name
    if require_output:
        if not graph.nodes:
            raise RoiSourceError(f"ROI script 'Active Vision Tab': tab {name!r} has an empty graph")
        if not any(n.op == "output" and not n.bypass for n in graph.nodes.values()):
            raise RoiSourceError(f"ROI script 'Active Vision Tab': tab {name!r} has no Output node, so it yields no ROI")
    return graph, {"kind": "tab", "tab": tab_id, "name": name, "graph_hash": graph_hash(graph)}


def static_roi_source(script_id: str) -> dict[str, Any]:
    kind, _, ref = script_id.partition(":")
    return {"kind": kind, "ref": ref}


# -- 3D PBR GL job -----------------------------------------------------------------------------------------------


def make_pbr3d_job(
    g: GenerateSettings, studio: StudioSettings, out_dir: Path, root: Path, config: dict[str, Any],
    tab_graph: VisionGraph | None = None,
):
    """Generator ``fn(ctx, app)`` for the GL-slice executor: one exporter step per slice, staged output."""
    from ..dataset.exporter_3d import iter_export_32x32_dataset

    scfg = studio_config(studio)
    script_idx = roi_script_index(root, g.roi_script)

    def pbr3d_job(ctx: JobContext, app: Any):
        t0 = time.monotonic()
        pool = filter_victims_by_category(app.maze.victims, CATEGORY_KEYS.index(g.category.value))
        if not g.include_wall_fakes and g.category.value == "all":
            pool = [v for v in pool if not v.subtype.startswith("fake")]
        if not pool and not g.studio_3tile:
            raise ValueError("No victims in the selected category (enable the 3-tile studio to synthesize them)")
        src = config.get("roi_source") or {}
        if tab_graph is not None:
            graph = tab_graph
            ctx.log(f"ROI pipeline: Vision tab {src.get('name')!r} ({src.get('tab')}), graph {src.get('graph_hash')}")
        else:
            graph = resolve_roi_graph(script_idx, build_preset_graph(0), root)
            ctx.log(f"ROI pipeline: {g.roi_script}")
        graph.active_calib = app.fisheye
        append = g.append and out_dir.is_dir()
        stage = make_staging(out_dir, append=append)
        committed = False
        ctx.progress(0.0, "Starting")
        yield
        try:
            gen = iter_export_32x32_dataset(
                maze=app.maze,
                victims=pool,
                renderer=app.renderer,
                rig=app.rig,
                fisheye=app.fisheye,
                robot_model=app.robot.model_matrix(),
                wall_aabbs=app.robot.wall_aabbs,
                base_lighting=app.lighting,
                graph=graph,
                out_dir=stage,
                num_samples=g.samples,
                pose_range=scfg.pose_range,
                light_var=scfg.light_var,
                noise_var=scfg.noise_var,
                seed=g.seed,
                roi_mode=ROI_MODE_INDEX[g.roi_mode],
                gt_bw_mode=1 if g.format == GenFormat.otsu else 0,
                save_fp_negatives=g.save_fp,
                synthesize_variations=g.vary_image,
                include_fakes=g.include_wall_fakes,
                synth_class_preset_idx=g.classes_preset,
                use_studio_1wall=g.studio_3tile,
                victim_items=app.victim_items,
                difficulty=g.difficulty.value,
                curriculum_seed=g.curriculum_seed,
                smiley_var=smiley_var_from_dict(config["smiley"]),
                group_unknown=g.group_unknown,
                append=append,
                size=int(g.size),
                iou_min=float(g.iou_min),
                roi_pad_px=int(g.roi_pad_px),
            )
            exp: dict[str, Any] = {}
            slice_interval = (1.0 / g.max_fps) if getattr(g, "max_fps", 0) > 0 else 0.0
            last_slice_t = time.monotonic()
            try:
                for done, tot, gt_v, fp_v, miss_v, res in gen:
                    ctx.progress(done / max(tot, 1), f"{done}/{tot} (GT {gt_v}, FP {fp_v}, missed {miss_v})")
                    if res is not None:
                        exp = res
                    ctx.check_cancelled()
                    if slice_interval > 0.0:
                        rem = slice_interval - (time.monotonic() - last_slice_t)
                        if rem > 0.0:
                            time.sleep(rem)
                        last_slice_t = time.monotonic()
                    yield
            finally:
                gen.close()
            commit(stage, out_dir)
            committed = True
            result = dataset_result(out_dir, config, int(exp.get("count", 0)), time.monotonic() - t0)
            result.update(roi_source=config.get("roi_source"), gt_valid=exp.get("gt_valid"), fp_saved=exp.get("fp_saved"), missed=exp.get("missed"))
            for label, n in result["counts"].items():
                ctx.metric(event="class_count", label=label, count=n)
            ctx.metric(event="dataset", total=result["total"], added=result["added"], classes=len(result["counts"]))
            if ctx.run is not None:
                write_run_artifacts(ctx.run.artifacts_dir, out_dir, config, result)
            return result
        finally:
            if not committed:
                discard(stage)

    return pbr3d_job


# -- REST -------------------------------------------------------------------------------------------------------


def register_data_generate(app: FastAPI, engine: Engine, settings: SettingsStore, tabs: VisionTabs) -> None:
    def root() -> Path:
        return engine.root_dir

    reap_staging(root() / "datasets")
    active: dict[str, str] = {}  # dataset name -> job id of the job generating it

    @app.get("/api/data/roi-scripts", response_model=RoiScripts)
    def roi_scripts() -> RoiScripts:
        with tabs.lock:
            try:
                tab = tabs.get(tabs.active)
                tab_ref: tuple[str | None, str | None] = (tab.id, tab.name)
            except TabNotFound:
                tab_ref = (None, None)
        return RoiScripts(scripts=roi_script_list(root()), active_tab=tab_ref[0], active_tab_name=tab_ref[1])

    # -- presets (built-ins + user files in datasets/presets) --

    def _preset_list() -> GenPresets:
        out: list[GenPresetInfo] = []
        for name, cfg in DATASET_GEN_PRESETS:
            out.append(GenPresetInfo(name=name, builtin=True, mode=GenMode.pbr3d if cfg.get("dataset_gen_mode") == 1 else GenMode.fast2d))
        for name in list_user_presets(root()):
            mode: GenMode | None = None
            try:
                data = json.loads(user_preset_path(root(), name).read_text(encoding="utf-8"))
                m = data.get("generate", {}).get("mode") if isinstance(data.get("generate"), dict) else None
                if m is None and "dataset_gen_mode" in data:
                    m = "pbr3d" if data["dataset_gen_mode"] == 1 else "fast2d"
                mode = GenMode(m) if m else None
            except (OSError, ValueError):
                pass
            out.append(GenPresetInfo(name=name, builtin=False, mode=mode))
        return GenPresets(presets=out)

    @app.get("/api/data/presets/generate", response_model=GenPresets)
    def list_gen_presets() -> GenPresets:
        return _preset_list()

    @app.post("/api/data/presets/generate", response_model=GenPresets)
    def save_gen_preset(body: GenPresetSave) -> GenPresets:
        """Save the current ``data.generate`` (+ ``data.studio.smiley``) as a user preset in ``datasets/presets``."""
        if body.name in {n for n, _ in DATASET_GEN_PRESETS}:
            raise HTTPException(409, f"{body.name!r} is a built-in preset; pick another name")
        s = settings.get().data
        f = user_preset_path(root(), body.name)
        f.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format": "web1", "generate": s.generate.model_dump(mode="json"), "smiley": s.studio.smiley.model_dump(mode="json")}
        f.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return _preset_list()

    @app.post("/api/data/presets/generate/{name}/apply", response_model=GenPresetApplied)
    def apply_gen_preset(name: str) -> GenPresetApplied:
        try:
            patch = preset_to_patch(name, root())
        except (OSError, ValueError) as exc:
            raise HTTPException(422, f"unreadable preset: {exc}") from None
        if patch is None:
            raise HTTPException(404, f"no preset {name!r}")
        try:
            new = settings.apply_patch(patch)
        except SettingsError as exc:
            raise HTTPException(422, detail=exc.errors or str(exc)) from None
        return GenPresetApplied(generate=new.data.generate, smiley=new.data.studio.smiley)

    @app.delete("/api/data/presets/generate/{name}", response_model=GenPresets)
    def delete_gen_preset(name: str) -> GenPresets:
        if name in {n for n, _ in DATASET_GEN_PRESETS}:
            raise HTTPException(403, "built-in presets cannot be deleted")
        f = user_preset_path(root(), name)
        if not f.is_file():
            raise HTTPException(404, f"no preset {name!r}")
        f.unlink()
        return _preset_list()

    # -- generate --

    @app.post("/api/data/generate", response_model=JobInfo)
    def generate(body: GenerateSettings | None = Body(default=None)) -> JobInfo:
        """Start a generation job from ``data.generate`` (or the posted settings) and record a ``dataset`` run."""
        d = settings.get().data
        g = body or d.generate
        try:
            out = resolve_out_dir(g, root())
            roi_script_index(root(), g.roi_script)
        except PathNotAllowed as exc:
            raise HTTPException(422, str(exc)) from None
        except KeyError:
            raise HTTPException(422, f"unknown roi_script {g.roi_script!r} (see GET /api/data/roi-scripts)") from None
        busy = active.get(out.name)
        if busy is not None:
            try:
                if engine.jobs.info(busy).state in ("queued", "running"):
                    raise HTTPException(409, f"dataset {out.name!r} is already being generated (job {busy})")
            except KeyError:
                pass
        config = run_config(g, d.studio)
        tab_graph: VisionGraph | None = None
        if g.mode == GenMode.fast2d:
            config["roi_source"] = {"kind": "none"}  # Fast 2D renders patches directly, without an ROI pipeline
        elif g.roi_script == "active":
            try:
                tab_graph, config["roi_source"] = snapshot_active_tab(tabs, require_output=g.roi_mode != RoiMode.ground_truth)
            except RoiSourceError as exc:
                raise HTTPException(422, str(exc)) from None
        else:
            config["roi_source"] = static_roi_source(g.roi_script)
        if g.mode == GenMode.fast2d:
            info = engine.jobs.submit(fast2d_spec(g, config, out), run_fast2d)
        else:
            spec = JobSpec(
                kind="dataset.pbr3d",
                title=f"3D PBR dataset '{out.name}' ({g.samples} samples)",
                params={"out_dir": str(out)},
                resources={"scene"},
                executor="gl",
                run=RunSpec(kind="dataset", name=out.name, config=config, inputs={"roi_source": config["roi_source"]}),
            )
            info = engine.jobs.submit(spec, make_pbr3d_job(g, d.studio, out, root(), config, tab_graph))
        active[out.name] = info.id
        return info
