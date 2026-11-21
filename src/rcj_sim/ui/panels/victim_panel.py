"""Workspace 2: Victim 3D Fisheye Inspector & Pose/Lighting/Noise Variance panel."""

from __future__ import annotations

from pathlib import Path

from imgui_bundle import imgui

from ...dataset.pose_sampler import SYNTH_CLASS_PRESETS
from ...fisheye_rig import DualFisheyeRig
from ...maze_schema import MazeData
from ...victim_presets import delete_victim_preset, load_victim_preset, save_victim_preset
from ..state import (
    UIActions,
    UIState,
    get_cached_victim_presets,
    invalidate_victim_presets_cache,
)
from .sim_panel import draw_fitted_cam


def draw_victim_workspace(
    maze: MazeData,
    rig: DualFisheyeRig,
    ui_state: UIState,
    actions: UIActions,
    root_dir: Path,
) -> None:
    """Render the Victim Inspector controls and 3D PBR Fisheye render window."""
    if imgui.begin("Victim Inspector"):
        imgui.text("Victim 3D Fisheye Inspector")
        imgui.text_disabled("Captures a real 3D PBR fisheye view from a")
        imgui.text_disabled("physically valid, randomized camera pose.")
        if imgui.collapsing_header("Victim View Presets (Save / Load)##vp", imgui.TreeNodeFlags_.default_open):
            vp_list = get_cached_victim_presets(root_dir)
            if vp_list:
                ui_state.victim_preset_idx = min(ui_state.victim_preset_idx, len(vp_list) - 1)
                imgui.push_item_width(150.0)
                _, ui_state.victim_preset_idx = imgui.combo("##vp_sel", ui_state.victim_preset_idx, vp_list)
                imgui.pop_item_width()
                imgui.same_line()
                if imgui.button("Load##vp"):
                    sel_name = vp_list[ui_state.victim_preset_idx]
                    if load_victim_preset(root_dir, sel_name, ui_state):
                        ui_state.victim_preset_name = sel_name
                        ui_state.victim_preset_status = f"Loaded '{sel_name}'"
                imgui.same_line()
                if imgui.button("Del##vp"):
                    sel_name = vp_list[ui_state.victim_preset_idx]
                    if delete_victim_preset(root_dir, sel_name):
                        invalidate_victim_presets_cache(root_dir)
                        ui_state.victim_preset_status = f"Deleted '{sel_name}'"
            else:
                imgui.text_disabled("No saved presets yet.")
            imgui.push_item_width(150.0)
            _, ui_state.victim_preset_name = imgui.input_text("##vp_name", ui_state.victim_preset_name)
            imgui.pop_item_width()
            imgui.same_line()
            if imgui.button("Save Preset##vp"):
                p_out = save_victim_preset(root_dir, ui_state.victim_preset_name, ui_state)
                invalidate_victim_presets_cache(root_dir)
                ui_state.victim_preset_status = f"Saved '{p_out.stem}'"
            if ui_state.victim_preset_status:
                imgui.text_disabled(ui_state.victim_preset_status)
        imgui.separator()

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

        cat_labels = [
            f"All Victims ({len(maze.victims)})",
            f"Valid Smileys ({len(smileys)})",
            f"Valid Cognitive ({len(cognitives)})",
            f"Fake / Decoys ({len(fakes)})",
        ]
        cat_c, new_cat = imgui.combo("Category", ui_state.victim_category_idx, cat_labels)
        if cat_c:
            ui_state.victim_category_idx = new_cat
            ui_state.victim_view_idx = 0

        cat_idx = max(0, min(len(buckets) - 1, ui_state.victim_category_idx))
        filtered_v = buckets[cat_idx]
        v_labels = ["Random in Category"] + [
            f"{v.id} ({v.type}: {v.subtype})" for v in filtered_v
        ]
        ui_state.victim_view_idx = min(ui_state.victim_view_idx, len(v_labels) - 1)
        _, ui_state.victim_view_idx = imgui.combo("Target", ui_state.victim_view_idx, v_labels)
        _, ui_state.dataset_synth_all = imgui.checkbox("Vary Victim Image After Every Visit", ui_state.dataset_synth_all)
        _, ui_state.dataset_studio_1wall = imgui.checkbox("Use 3-Tile Studio (Instead of Maze)", ui_state.dataset_studio_1wall)
        if ui_state.dataset_studio_1wall and ui_state.dataset_synth_all:
            _, ui_state.dataset_synth_preset_idx = imgui.combo(
                "Classes##ds",
                ui_state.dataset_synth_preset_idx,
                [p[0] for p in SYNTH_CLASS_PRESETS],
            )
        imgui.spacing()
        if imgui.button("Capture Random Victim View (N)", (-1, 34.0)):
            actions.capture_victim_view = True
        if not imgui.get_io().want_capture_keyboard and imgui.is_key_pressed(imgui.Key.n, False):
            actions.capture_victim_view = True
        imgui.spacing()
        imgui.separator()
        pr = ui_state.pose_range
        if imgui.collapsing_header("Pose Variance (Physical Limits)", imgui.TreeNodeFlags_.default_open):
            _, pr.dist_min_cm = imgui.slider_float("Dist Min", pr.dist_min_cm, 1.5, 14.0, "%.1f cm")
            _, pr.dist_max_cm = imgui.slider_float("Dist Max", pr.dist_max_cm, 2.5, 22.0, "%.1f cm")
            _, pr.yaw_max_deg = imgui.slider_float("Angle +/-", pr.yaw_max_deg, 0.0, 45.0, "%.0f deg")
        lv = ui_state.light_var
        if imgui.collapsing_header("Lighting Variance", imgui.TreeNodeFlags_.default_open):
            _, lv.enabled = imgui.checkbox("Randomize Lighting", lv.enabled)
            if lv.enabled:
                _, lv.diffuser_jitter = imgui.checkbox("Jitter Overhead Position", lv.diffuser_jitter)
                _, lv.overhead_scale_min = imgui.slider_float("Overhead Min", lv.overhead_scale_min, 0.1, 1.5, "%.2fx")
                _, lv.overhead_scale_max = imgui.slider_float("Overhead Max", lv.overhead_scale_max, 0.5, 3.0, "%.2fx")
                _, lv.led_min = imgui.slider_float("LED Min", lv.led_min, 0.0, 2.0, "%.2f")
                _, lv.led_max = imgui.slider_float("LED Max", lv.led_max, 0.5, 4.5, "%.2f")
                _, lv.kelvin_min = imgui.slider_float("Kelvin Min", lv.kelvin_min, 2700.0, 6000.0, "%.0f K")
                _, lv.kelvin_max = imgui.slider_float("Kelvin Max", lv.kelvin_max, 4000.0, 8500.0, "%.0f K")
                _, lv.exposure_min = imgui.slider_float("Exposure Min", lv.exposure_min, 0.5, 1.5, "%.2f")
                _, lv.exposure_max = imgui.slider_float("Exposure Max", lv.exposure_max, 0.8, 2.5, "%.2f")
        nv = ui_state.noise_var
        if imgui.collapsing_header("Wall / Victim / Cam Noise", imgui.TreeNodeFlags_.default_open):
            _, nv.enabled = imgui.checkbox("Randomize Noise", nv.enabled)
            if nv.enabled:
                _, nv.surface_noise_min = imgui.slider_float("Surface Min", nv.surface_noise_min, 0.0, 1.0, "%.2f")
                _, nv.surface_noise_max = imgui.slider_float("Surface Max", nv.surface_noise_max, 0.0, 1.5, "%.2f")
                _, nv.cam_grain_min = imgui.slider_float("Cam Grain Min", nv.cam_grain_min, 0.0, 15.0, "%.1f")
                _, nv.cam_grain_max = imgui.slider_float("Cam Grain Max", nv.cam_grain_max, 0.0, 25.0, "%.1f")
                _, nv.jpeg_quality_min = imgui.slider_int("JPEG Min Q", nv.jpeg_quality_min, 40, 100)
                _, nv.motion_blur_max = imgui.slider_int("Motion Blur Max", nv.motion_blur_max, 0, 9)
                _, nv.vignette_max = imgui.slider_float("Vignette Max", nv.vignette_max, 0.0, 0.65, "%.2f")
                _, nv.chromatic_max = imgui.slider_float("Chromatic Shift", nv.chromatic_max, 0.0, 2.5, "%.1f px")
        sv = ui_state.smiley_var
        if imgui.collapsing_header("Smiley Style Variance", imgui.TreeNodeFlags_.default_open):
            _, sv.enabled = imgui.checkbox("Randomize Smiley Style", sv.enabled)
            if sv.enabled:
                _, sv.stroke_min = imgui.slider_float("Stroke Min##sv", sv.stroke_min, 1.0, 6.0, "%.1f")
                _, sv.stroke_max = imgui.slider_float("Stroke Max##sv", sv.stroke_max, 1.5, 9.5, "%.1f")
                sv.stroke_max = max(sv.stroke_min, sv.stroke_max)
                _, sv.color_mode = imgui.combo(
                    "Colors##sv",
                    sv.color_mode,
                    ["High-Contrast All", "Dark / Charcoal Only", "Vibrant Colors", "Low-Contrast / Pastel"],
                )
                _, sv.rot_max_deg = imgui.slider_float("Rotation +/-##sv", sv.rot_max_deg, 0.0, 180.0, "%.0f deg")
                _, sv.vary_eye_shape = imgui.checkbox("Vary Eye Shape##sv", sv.vary_eye_shape)
        imgui.spacing()
        if imgui.button("Open Dataset Generator ->", (-1, 28.0)):
            ui_state.active_workspace = 4
        imgui.separator()
        imgui.text_wrapped(ui_state.victim_view_info)
    imgui.end()

    if imgui.begin("Victim 3D Render"):
        sensor_aspect = rig.out_width / max(float(rig.out_height), 1.0)
        avail_v = imgui.get_content_region_avail()
        draw_fitted_cam(
            rig.victim_cam.out_tex.glo,
            "Real 3D PBR 160° Fisheye Render (640x480)",
            sensor_aspect,
            max(200.0, avail_v.y - 28.0),
        )
    imgui.end()
