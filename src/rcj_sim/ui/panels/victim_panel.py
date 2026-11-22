"""Workspace 2: Victim 3D Fisheye Inspector & Pose/Lighting/Noise Variance panel."""

from __future__ import annotations

from pathlib import Path

from imgui_bundle import icons_fontawesome_6 as fa6
from imgui_bundle import imgui

from ...dataset.pose_sampler import SYNTH_CLASS_PRESETS
from ...fisheye_rig import DualFisheyeRig
from ...maze_schema import MazeData
from ..victim_preset_adapter import delete_victim_preset, load_victim_preset, save_victim_preset
from ..components import (
    badge,
    mono_font,
    primary_button,
    prop_grid,
    prop_row,
    section_card,
)
from ..state import (
    UIActions,
    UIState,
    get_cached_victim_presets,
    invalidate_victim_presets_cache,
)
from ..theme import get_palette
from .sim_panel import draw_fitted_cam


def _draw_victim_metadata_bar(rig: DualFisheyeRig, ui_state: UIState) -> None:
    """Render a compact wrapping bar of semantic metadata badges above the 3D victim render."""
    pal = get_palette()
    pills: list[tuple[str, str, str]] = [
        (f"{rig.out_width}x{rig.out_height}", "neutral", fa6.ICON_FA_EXPAND),
        ("160° Fisheye", "info", fa6.ICON_FA_EYE),
        (
            "3-Tile Studio" if ui_state.dataset_studio_1wall else "Maze Scene",
            "teal" if ui_state.dataset_studio_1wall else "accent",
            fa6.ICON_FA_CUBE,
        ),
    ]

    info = (ui_state.victim_view_info or "").strip()
    if info and "\n" in info:
        for line in info.splitlines():
            for raw_tok in line.split("|"):
                tok = raw_tok.strip()
                if not tok:
                    continue
                low = tok.lower()
                if low.startswith("victim:"):
                    tone = "warn" if "fake" in low else "ok"
                    pills.append((tok.replace("Victim:", "").strip(), tone, fa6.ICON_FA_BULLSEYE))
                elif low.startswith("dist:") or low.startswith("yaw:") or low.startswith("h:"):
                    pills.append((tok, "accent", ""))
                elif low.startswith("led:") or low.startswith("exp:") or low.startswith("temp:"):
                    pills.append((tok, "warn", ""))
                elif low.startswith("noise:"):
                    pills.append((tok, "err", ""))
                else:
                    pills.append((tok, "neutral", ""))
    elif info:
        tone = "warn" if "no victims" in info.lower() else "neutral"
        pills.append((info, tone, fa6.ICON_FA_CIRCLE_INFO))

    imgui.push_style_color(imgui.Col_.child_bg, pal.card_bg)
    imgui.push_style_color(imgui.Col_.border, pal.border_subtle)
    imgui.push_style_var(imgui.StyleVar_.window_padding, (10.0, 8.0))
    imgui.push_style_var(imgui.StyleVar_.child_rounding, 8.0)
    if imgui.begin_child("##victim_meta_bar", (0.0, 0.0), imgui.ChildFlags_.borders | imgui.ChildFlags_.auto_resize_y):
        avail_w = max(120.0, imgui.get_content_region_avail().x)
        cur_x = 0.0
        gap = 6.0
        for idx, (txt, tone, icon) in enumerate(pills):
            lbl = f"{icon} {txt}" if icon else txt
            est_w = imgui.calc_text_size(lbl).x + 18.0
            if idx > 0 and (cur_x + gap + est_w) <= avail_w:
                imgui.same_line(spacing=gap)
                cur_x += gap
            else:
                cur_x = 0.0
            badge(txt, tone=tone, icon=icon)
            cur_x += est_w
    imgui.end_child()
    imgui.pop_style_var(2)
    imgui.pop_style_color(2)
    imgui.spacing()


def draw_victim_workspace(
    maze: MazeData,
    rig: DualFisheyeRig,
    ui_state: UIState,
    actions: UIActions,
    root_dir: Path,
) -> None:
    """Render the Victim Inspector controls and 3D PBR Fisheye render window."""
    pal = get_palette()

    if imgui.begin("Victim Inspector"):
        # Primary CTA right at the top
        if primary_button(
            "Capture Random Victim View (N)",
            icon=fa6.ICON_FA_CAMERA,
            width=-1.0,
            height=36.0,
            tone="accent",
        ):
            actions.capture_victim_view = True
        if not imgui.get_io().want_capture_keyboard and imgui.is_key_pressed(imgui.Key.n, False):
            actions.capture_victim_view = True
        imgui.spacing()

        # Single-pass categorization (replaces 4 redundant filter_victims_by_category calls per frame)
        smileys: list = []
        cognitives: list = []
        fakes: list = []
        for v in maze.victims:
            if v.subtype.startswith("fake"):
                fakes.append(v)
            elif v.type == "smiley":
                smileys.append(v)
            elif v.type == "cognitive":
                cognitives.append(v)
        buckets = (maze.victims, smileys, cognitives, fakes)

        # Target & Mode card
        with section_card("Target & Mode", fa6.ICON_FA_CROSSHAIRS, id_suffix="v_target"):
            cat_labels = [
                f"All Victims ({len(maze.victims)})",
                f"Valid Smileys ({len(smileys)})",
                f"Valid Cognitive ({len(cognitives)})",
                f"Fake / Decoys ({len(fakes)})",
            ]
            cat_idx = max(0, min(len(buckets) - 1, ui_state.victim_category_idx))
            filtered_v = buckets[cat_idx]
            v_labels = ["Random in Category"] + [
                f"{v.id} ({v.type}: {v.subtype})" for v in filtered_v
            ]
            ui_state.victim_view_idx = min(ui_state.victim_view_idx, len(v_labels) - 1)

            with prop_grid("v_target_grid") as ok:
                if ok:
                    prop_row("Category")
                    cat_c, new_cat = imgui.combo("##v_cat", ui_state.victim_category_idx, cat_labels)
                    if cat_c:
                        ui_state.victim_category_idx = new_cat
                        ui_state.victim_view_idx = 0

                    prop_row("Target")
                    _, ui_state.victim_view_idx = imgui.combo("##v_target_sel", ui_state.victim_view_idx, v_labels)

                    prop_row("Vary Image", "Randomize the victim decal after every capture")
                    _, ui_state.dataset_synth_all = imgui.checkbox("##v_vary_img", ui_state.dataset_synth_all)

                    prop_row("3-Tile Studio", "Render inside an isolated 3-tile PBR studio instead of the full maze")
                    _, ui_state.dataset_studio_1wall = imgui.checkbox("##v_studio", ui_state.dataset_studio_1wall)

                    if ui_state.dataset_studio_1wall and ui_state.dataset_synth_all:
                        prop_row("Classes")
                        _, ui_state.dataset_synth_preset_idx = imgui.combo(
                            "##ds_cls",
                            ui_state.dataset_synth_preset_idx,
                            [p[0] for p in SYNTH_CLASS_PRESETS],
                        )

        # Presets card
        with section_card("Presets", fa6.ICON_FA_FLOPPY_DISK, id_suffix="v_presets"):
            vp_list = get_cached_victim_presets(root_dir)
            if vp_list:
                ui_state.victim_preset_idx = min(ui_state.victim_preset_idx, len(vp_list) - 1)
                avail_x = imgui.get_content_region_avail().x
                btn_w = 54.0
                combo_w = max(80.0, avail_x - (btn_w * 2.0 + 16.0))
                imgui.set_next_item_width(combo_w)
                _, ui_state.victim_preset_idx = imgui.combo("##vp_sel", ui_state.victim_preset_idx, vp_list)
                imgui.same_line()
                if imgui.button("Load##vp", (btn_w, 0.0)):
                    sel_name = vp_list[ui_state.victim_preset_idx]
                    if load_victim_preset(root_dir, sel_name, ui_state):
                        ui_state.victim_preset_name = sel_name
                        ui_state.victim_preset_status = f"Loaded '{sel_name}'"
                imgui.same_line()
                if imgui.button("Del##vp", (btn_w, 0.0)):
                    sel_name = vp_list[ui_state.victim_preset_idx]
                    if delete_victim_preset(root_dir, sel_name):
                        invalidate_victim_presets_cache(root_dir)
                        ui_state.victim_preset_status = f"Deleted '{sel_name}'"
            else:
                imgui.text_colored(pal.text_muted, "No saved presets yet.")

            avail_x = imgui.get_content_region_avail().x
            save_w = 72.0
            imgui.set_next_item_width(max(80.0, avail_x - save_w - 8.0))
            _, ui_state.victim_preset_name = imgui.input_text("##vp_name", ui_state.victim_preset_name)
            imgui.same_line()
            if imgui.button("Save##vp", (save_w, 0.0)):
                p_out = save_victim_preset(root_dir, ui_state.victim_preset_name, ui_state)
                invalidate_victim_presets_cache(root_dir)
                ui_state.victim_preset_status = f"Saved '{p_out.stem}'"

            if ui_state.victim_preset_status:
                with mono_font():
                    badge(ui_state.victim_preset_status, tone="info")

        # Progressive Disclosure variance cards
        pr = ui_state.pose_range
        with section_card(
            "Pose Variance",
            fa6.ICON_FA_ARROWS_UP_DOWN_LEFT_RIGHT,
            id_suffix="v_pose",
            collapsible=True,
            default_open=True,
        ) as opened:
            if opened:
                with prop_grid("v_pose_grid") as ok:
                    if ok:
                        prop_row("Dist Min")
                        _, pr.dist_min_cm = imgui.slider_float("##pr_dmin", pr.dist_min_cm, 1.5, 14.0, "%.1f cm")
                        prop_row("Dist Max")
                        _, pr.dist_max_cm = imgui.slider_float("##pr_dmax", pr.dist_max_cm, 2.5, 22.0, "%.1f cm")
                        prop_row("Angle +/-")
                        _, pr.yaw_max_deg = imgui.slider_float("##pr_yaw", pr.yaw_max_deg, 0.0, 45.0, "%.0f deg")

        lv = ui_state.light_var
        with section_card(
            "Lighting Variance",
            fa6.ICON_FA_SUN,
            id_suffix="v_light",
            collapsible=True,
            default_open=False,
        ) as opened:
            if opened:
                with prop_grid("v_light_grid") as ok:
                    if ok:
                        prop_row("Randomize")
                        _, lv.enabled = imgui.checkbox("##lv_en", lv.enabled)
                        if lv.enabled:
                            prop_row("Jitter Overhead")
                            _, lv.diffuser_jitter = imgui.checkbox("##lv_jit", lv.diffuser_jitter)
                            prop_row("Overhead Min")
                            _, lv.overhead_scale_min = imgui.slider_float("##lv_omin", lv.overhead_scale_min, 0.1, 1.5, "%.2fx")
                            prop_row("Overhead Max")
                            _, lv.overhead_scale_max = imgui.slider_float("##lv_omax", lv.overhead_scale_max, 0.5, 3.0, "%.2fx")
                            prop_row("LED Min")
                            _, lv.led_min = imgui.slider_float("##lv_lmin", lv.led_min, 0.0, 2.0, "%.2f")
                            prop_row("LED Max")
                            _, lv.led_max = imgui.slider_float("##lv_lmax", lv.led_max, 0.5, 4.5, "%.2f")
                            prop_row("Kelvin Min")
                            _, lv.kelvin_min = imgui.slider_float("##lv_kmin", lv.kelvin_min, 2700.0, 6000.0, "%.0f K")
                            prop_row("Kelvin Max")
                            _, lv.kelvin_max = imgui.slider_float("##lv_kmax", lv.kelvin_max, 4000.0, 8500.0, "%.0f K")
                            prop_row("Exposure Min")
                            _, lv.exposure_min = imgui.slider_float("##lv_emin", lv.exposure_min, 0.5, 1.5, "%.2f")
                            prop_row("Exposure Max")
                            _, lv.exposure_max = imgui.slider_float("##lv_emax", lv.exposure_max, 0.8, 2.5, "%.2f")

        nv = ui_state.noise_var
        with section_card(
            "Noise & Sensor Artifacts",
            fa6.ICON_FA_WAVE_SQUARE,
            id_suffix="v_noise",
            collapsible=True,
            default_open=False,
        ) as opened:
            if opened:
                with prop_grid("v_noise_grid") as ok:
                    if ok:
                        prop_row("Randomize")
                        _, nv.enabled = imgui.checkbox("##nv_en", nv.enabled)
                        if nv.enabled:
                            prop_row("Surface Min")
                            _, nv.surface_noise_min = imgui.slider_float("##nv_smin", nv.surface_noise_min, 0.0, 1.0, "%.2f")
                            prop_row("Surface Max")
                            _, nv.surface_noise_max = imgui.slider_float("##nv_smax", nv.surface_noise_max, 0.0, 1.5, "%.2f")
                            prop_row("Cam Grain Min")
                            _, nv.cam_grain_min = imgui.slider_float("##nv_gmin", nv.cam_grain_min, 0.0, 15.0, "%.1f")
                            prop_row("Cam Grain Max")
                            _, nv.cam_grain_max = imgui.slider_float("##nv_gmax", nv.cam_grain_max, 0.0, 25.0, "%.1f")
                            prop_row("JPEG Min Q")
                            _, nv.jpeg_quality_min = imgui.slider_int("##nv_jpg", nv.jpeg_quality_min, 40, 100)
                            prop_row("Motion Blur Max")
                            _, nv.motion_blur_max = imgui.slider_int("##nv_mb", nv.motion_blur_max, 0, 9)
                            prop_row("Vignette Max")
                            _, nv.vignette_max = imgui.slider_float("##nv_vig", nv.vignette_max, 0.0, 0.65, "%.2f")
                            prop_row("Chromatic Shift")
                            _, nv.chromatic_max = imgui.slider_float("##nv_ca", nv.chromatic_max, 0.0, 2.5, "%.1f px")

        sv = ui_state.smiley_var
        with section_card(
            "Smiley Style Variance",
            fa6.ICON_FA_FACE_SMILE,
            id_suffix="v_smiley",
            collapsible=True,
            default_open=False,
        ) as opened:
            if opened:
                with prop_grid("v_smiley_grid") as ok:
                    if ok:
                        prop_row("Randomize")
                        _, sv.enabled = imgui.checkbox("##sv_en", sv.enabled)
                        if sv.enabled:
                            prop_row("Stroke Min")
                            _, sv.stroke_min = imgui.slider_float("##sv_smin", sv.stroke_min, 1.0, 6.0, "%.1f")
                            prop_row("Stroke Max")
                            _, sv.stroke_max = imgui.slider_float("##sv_smax", sv.stroke_max, 1.5, 9.5, "%.1f")
                            sv.stroke_max = max(sv.stroke_min, sv.stroke_max)
                            prop_row("Colors")
                            _, sv.color_mode = imgui.combo(
                                "##sv_col",
                                sv.color_mode,
                                ["High-Contrast All", "Dark / Charcoal Only", "Vibrant Colors", "Low-Contrast / Pastel"],
                            )
                            prop_row("Rotation +/-")
                            _, sv.rot_max_deg = imgui.slider_float("##sv_rot", sv.rot_max_deg, 0.0, 180.0, "%.0f deg")
                            prop_row("Vary Eye Shape")
                            _, sv.vary_eye_shape = imgui.checkbox("##sv_eye", sv.vary_eye_shape)

        if imgui.button(f"{fa6.ICON_FA_DATABASE}  Open Dataset Generator ->", (-1.0, 30.0)):
            ui_state.active_workspace = 4
    imgui.end()

    if imgui.begin("Victim 3D Render"):
        _draw_victim_metadata_bar(rig, ui_state)
        sensor_aspect = rig.out_width / max(float(rig.out_height), 1.0)
        avail_v = imgui.get_content_region_avail()
        draw_fitted_cam(
            rig.victim_cam.out_tex.glo,
            "Real 3D PBR 160° Fisheye Render",
            sensor_aspect,
            max(200.0, avail_v.y - 24.0),
        )
    imgui.end()
