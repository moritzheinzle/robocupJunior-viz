"""Data section REST (chunk C1): Victim Studio capture, target list and victim presets.

Settings live in ``data.studio`` (:class:`schemas.data.StudioSettings`). A capture is an ``engine.call`` (GL on the
engine thread) that renders one fisheye view, stores it as the ``data.victim`` stream frame and forces a frame out.
Presets are JSON files in ``configs/victim_presets/`` (named ones only: the legacy desktop UI ``_last.json`` is never touched
by the server) and share the legacy desktop UI file format.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, TypeVar

from fastapi import FastAPI, HTTPException

from ..core.app_context import AppContext
from ..core.victim_presets import (
    _sanitize_name,
    delete_victim_preset,
    list_victim_presets,
    read_victim_preset,
    save_victim_preset,
)
from ..dataset.pose_sampler import SYNTH_CLASS_PRESETS
from ..dataset.variance import CATEGORY_KEYS, VictimViewConfig
from ..dataset.victim_studio import NoVictimsError
from .engine import Engine
from .schemas.data import (
    CaptureResponse,
    StudioSettings,
    StudioVictim,
    StudioVictims,
    VictimPresetNames,
    VictimPresetSave,
    studio_config,
)
from .settings import SettingsError, SettingsStore

T = TypeVar("T")
CALL_TIMEOUT_S = 15.0

# preset payload group -> DTO field
_GROUPS = {"pose_range": "pose", "light_var": "lighting", "noise_var": "noise", "smiley_var": "smiley"}


def victim_category(v: Any) -> str:
    if str(v.subtype).startswith("fake"):
        return "fake"
    return "smiley" if v.type == "smiley" else "cognitive"


def view_config(s: StudioSettings) -> VictimViewConfig:
    """The preset payload source for ``data.studio`` (same keys the legacy desktop UI presets use)."""
    c = studio_config(s)
    return VictimViewConfig(
        pose_range=c.pose_range,
        light_var=c.light_var,
        noise_var=c.noise_var,
        smiley_var=c.smiley_var,
        dataset={
            "victim_category_idx": c.category_idx,
            "dataset_synth_all": c.vary_image,
            "dataset_studio_1wall": c.studio_3tile,
            "dataset_synth_preset_idx": c.synth_preset_idx,
            "dataset_include_wall_fakes": c.include_wall_fakes,
        },
    )


def preset_to_patch(data: dict[str, Any]) -> dict[str, Any]:
    """A ``data.studio`` merge-patch from a preset payload (fields the DTO does not know are dropped)."""
    studio: dict[str, Any] = {}
    for group, field in _GROUPS.items():
        grp = data.get(group)
        if isinstance(grp, dict):
            known = StudioSettings.model_fields[field].annotation.model_fields  # type: ignore[union-attr]
            studio[field] = {k: v for k, v in grp.items() if k in known}
    ds = data.get("dataset")
    if isinstance(ds, dict):
        if isinstance(ds.get("victim_category_idx"), int) and 0 <= ds["victim_category_idx"] < len(CATEGORY_KEYS):
            studio["category"] = CATEGORY_KEYS[ds["victim_category_idx"]]
        for key, field in (
            ("dataset_synth_all", "vary_image"),
            ("dataset_studio_1wall", "studio_3tile"),
            ("dataset_synth_preset_idx", "classes_preset"),
            ("dataset_include_wall_fakes", "include_wall_fakes"),
        ):
            if key in ds:
                studio[field] = ds[key]
    return {"data": {"studio": studio}}


def register_data(app: FastAPI, engine: Engine, settings: SettingsStore) -> None:
    def call(fn: Callable[[AppContext], T]) -> T:
        try:
            return engine.call(fn).result(CALL_TIMEOUT_S)
        except FutureTimeout:
            raise HTTPException(504, "engine did not answer in time") from None
        except RuntimeError as exc:
            if "not running" in str(exc) or "stopped" in str(exc):
                raise HTTPException(503, str(exc)) from None
            raise

    @app.post("/api/data/studio/capture", response_model=CaptureResponse)
    def capture(seed: int | None = None) -> CaptureResponse:
        """Render a new victim view with the current ``data.studio`` settings; the frame goes out on ``data.victim``."""
        cfg = studio_config(settings.get().data.studio)

        def f(a: AppContext) -> CaptureResponse:
            return engine.data.capture(a, cfg, seed)

        try:
            return call(f)
        except NoVictimsError as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get("/api/data/studio/victims", response_model=StudioVictims)
    def victims() -> StudioVictims:
        """The victims of the current maze (for the target picker)."""

        def f(a: AppContext) -> list[StudioVictim]:
            return [
                StudioVictim(
                    id=v.id, type=str(v.type), subtype=v.subtype, tile=[v.col, v.row, v.elevation_level],
                    wall_side=str(v.wall_side), category=victim_category(v),
                )
                for v in a.maze.victims
            ]

        return StudioVictims(victims=call(f), class_presets=[name for name, _ in SYNTH_CLASS_PRESETS])

    # -- victim presets (named files in configs/victim_presets) --------------------------------------------------

    @app.get("/api/data/presets/victim", response_model=VictimPresetNames)
    def list_presets() -> VictimPresetNames:
        return VictimPresetNames(names=list_victim_presets(engine.root_dir))

    @app.post("/api/data/presets/victim", response_model=VictimPresetNames)
    def save_preset(body: VictimPresetSave) -> VictimPresetNames:
        """Save the current ``data.studio`` settings under ``body.name``."""
        save_victim_preset(engine.root_dir, body.name, view_config(settings.get().data.studio))
        return VictimPresetNames(names=list_victim_presets(engine.root_dir))

    @app.post("/api/data/presets/victim/{name}/apply", response_model=StudioSettings)
    def apply_preset(name: str) -> StudioSettings:
        """Load a preset and patch ``data.studio`` with it."""
        data = read_victim_preset(engine.root_dir, name)
        if data is None:
            raise HTTPException(404, f"no preset {name!r}")
        try:
            return settings.apply_patch(preset_to_patch(data)).data.studio
        except SettingsError as exc:
            raise HTTPException(422, detail=exc.errors or str(exc)) from None

    @app.delete("/api/data/presets/victim/{name}", response_model=VictimPresetNames)
    def delete_preset(name: str) -> VictimPresetNames:
        if _sanitize_name(name) == "_last" or not delete_victim_preset(engine.root_dir, name):
            raise HTTPException(404, f"no preset {name!r}")
        return VictimPresetNames(names=list_victim_presets(engine.root_dir))
