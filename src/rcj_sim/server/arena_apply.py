"""Apply the ``arena`` settings section to the live :class:`AppContext` (engine thread only).

The core dataclasses stay pydantic-free; :func:`apply_dto` maps DTO fields onto them. Applying is idempotent and
cheap, so every settings change simply re-applies the whole section; material presets only touch the GPU items
when the preset index actually changed (or after the scene was rebuilt, see ``Engine._reapply_arena_if_needed``).
"""

from __future__ import annotations

from typing import Any

from ..core.app_context import AppContext
from ..render.pbr_renderer import OverheadLight
from .schemas.arena import (
    LIGHTING_ATTR_MAP,
    PID_ATTR_MAP,
    SIGNAL_ATTR_MAP,
    apply_dto,
    dto_from_obj,
    LightSettings,
    LensSettings,
)
from .settings import AppSettings, ArenaSettings, SettingsStore


def apply_arena_to_app(engine: Any, app: AppContext, a: ArenaSettings, *, force: bool = False) -> None:
    """Push ``a`` into ``app`` / the engine's view state. Must run on the engine thread."""
    v = engine.arena.view
    v.show_debug_rays = a.show_debug_rays
    v.show_3d_map = a.show_3d_map
    v.follow_robot = a.follow_robot
    engine.sim_speed = a.sim_speed
    engine.max_fps = a.max_fps

    # scene materials (GPU texture loads are cached per preset but still avoided when unchanged)
    w, al, f = a.scene.indices()
    if (force or w != v.wall_preset_idx) and app.wall_item is not None:
        app.wall_item.material = app.get_wall_mat(w)
    if (force or al != v.alu_preset_idx) and app.posts_item is not None:
        app.posts_item.material = app.get_alu_mat(al)
    if (force or f != v.floor_preset_idx) and app.white_floor_item is not None:
        app.white_floor_item.material = app.get_floor_mat(f)
    v.wall_preset_idx, v.alu_preset_idx, v.floor_preset_idx = w, al, f

    robot = app.robot
    apply_dto(a.drive, robot.pid)
    apply_dto(a.pid, robot.pid, PID_ATTR_MAP)
    vs = robot.victim_signal
    apply_dto(a.signal, vs.cfg, SIGNAL_ATTR_MAP)
    if not vs.cfg.enabled and vs.signaling:
        vs.signaling = False
        vs.signal_timer_s = 0.0

    lt = app.lighting
    apply_dto(a.lighting, lt, LIGHTING_ATTR_MAP)
    want = a.lighting.lights
    while len(lt.overhead_lights) > len(want):
        lt.overhead_lights.pop()
    while len(lt.overhead_lights) < len(want):
        lt.overhead_lights.append(OverheadLight())
    for dst, src in zip(lt.overhead_lights, want, strict=True):
        apply_dto(src, dst)

    apply_dto(a.lens, app.fisheye)


def lens_from_params(params: Any) -> LensSettings:
    return LensSettings(**dto_from_obj(LensSettings, params))


def lights_from_lighting(lighting: Any) -> list[LightSettings]:
    return [LightSettings(**dto_from_obj(LightSettings, ol)) for ol in lighting.overhead_lights]


def install_arena_settings(engine: Any, settings: SettingsStore) -> None:
    """Wire ``settings`` to ``engine``: the engine loop applies the latest arena section on its own thread
    (also after the scene or robot was rebuilt, see ``Engine._reapply_arena_if_needed``)."""

    def set_latest(s: AppSettings) -> None:
        a = s.arena
        engine.arena_apply = lambda app, force=False: apply_arena_to_app(engine, app, a, force=force)
        engine.wake()

    settings.add_listener(lambda new, _old, _paths: set_latest(new))
    set_latest(settings.get())
