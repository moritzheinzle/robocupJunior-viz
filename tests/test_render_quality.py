"""Non-GL unit tests for render quality presets, flags resolution, and schema defaults."""

from __future__ import annotations

from rcj_sim.render.pbr_renderer import LightingSettings, resolve_render_flags
from rcj_sim.server.schemas.arena import LightingSettings as LightingDto, apply_dto


def test_resolve_render_flags_presets_arena_and_fisheye() -> None:
    s = LightingSettings(arena_quality="ultra_rt", fisheye_quality="high")
    arena = resolve_render_flags(s, "arena")
    fisheye = resolve_render_flags(s, "fisheye")

    assert arena.rt_reflections is True
    assert arena.rt_soft_shadows_gi is True
    assert arena.hdr_bloom is True
    assert arena.material_detail is True
    assert arena.shadow_taps == 16

    assert fisheye.rt_reflections is True
    assert fisheye.rt_soft_shadows_gi is False
    assert fisheye.hdr_bloom is False
    assert fisheye.material_detail is True
    assert fisheye.shadow_taps == 5


def test_resolve_render_flags_fast_disables_heavy_fx() -> None:
    s = LightingSettings(arena_quality="fast", fisheye_quality="fast")
    for target in ("arena", "fisheye"):
        f = resolve_render_flags(s, target)
        assert f.rt_reflections is False
        assert f.rt_soft_shadows_gi is False
        assert f.hdr_bloom is False
        assert f.material_detail is False


def test_resolve_render_flags_custom_and_master_toggle() -> None:
    s = LightingSettings(
        arena_quality="custom",
        raytraced_fx=True,
        rt_reflections=True,
        rt_soft_shadows_gi=False,
        hdr_bloom=False,
        material_detail=True,
    )
    f = resolve_render_flags(s, "arena")
    assert f.rt_reflections is True
    assert f.rt_soft_shadows_gi is False
    assert f.hdr_bloom is False
    assert f.material_detail is True

    s.raytraced_fx = False
    f_off = resolve_render_flags(s, "arena")
    assert f_off.rt_reflections is False
    assert f_off.rt_soft_shadows_gi is False


def test_lighting_dto_applies_new_quality_fields() -> None:
    dto = LightingDto(
        arena_quality="high",
        fisheye_quality="ultra_rt",
        hdr_bloom=False,
        bloom_intensity=0.42,
        rt_reflections=False,
        rt_soft_shadows_gi=True,
        material_detail=False,
    )
    target = LightingSettings()
    apply_dto(dto, target)
    assert target.arena_quality == "high"
    assert target.fisheye_quality == "ultra_rt"
    assert target.hdr_bloom is False
    assert abs(target.bloom_intensity - 0.42) < 1e-6
    assert target.rt_reflections is False
    assert target.rt_soft_shadows_gi is True
    assert target.material_detail is False
