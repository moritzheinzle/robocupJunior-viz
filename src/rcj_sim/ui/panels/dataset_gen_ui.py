"""Unified, preset-driven Dataset Generator UI for Fast 2D & 3D PBR + ROI generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from imgui_bundle import icons_fontawesome_6 as fa6
from imgui_bundle import imgui

from ...dataset.pose_sampler import SYNTH_CLASS_PRESETS
from ...dataset.presets import _STATE_KEYS, DATASET_GEN_PRESETS  # noqa: F401
from ..components import (
    badge,
    mono_font,
    primary_button,
    prop_grid,
    prop_row,
    section_card,
)
from ..theme import get_palette
from .file_browser import FileBrowserState, draw_file_browser_modal, open_file_browser

def dataset_settings_to_dict(ui_state: Any) -> dict[str, Any]:
    data = {k: getattr(ui_state, k) for k in _STATE_KEYS if hasattr(ui_state, k)}
    sv = ui_state.smiley_var
    data["smiley_var"] = {
        "enabled": bool(sv.enabled),
        "stroke_min": float(sv.stroke_min),
        "stroke_max": float(sv.stroke_max),
        "color_mode": int(sv.color_mode),
        "rot_max_deg": float(sv.rot_max_deg),
        "vary_eye_shape": bool(sv.vary_eye_shape),
    }
    return data


def apply_dataset_settings_dict(ui_state: Any, cfg: dict[str, Any]) -> None:
    for k in _STATE_KEYS:
        if k in cfg and hasattr(ui_state, k):
            setattr(ui_state, k, cfg[k])
    sv_cfg = cfg.get("smiley_var")
    if isinstance(sv_cfg, dict):
        sv = ui_state.smiley_var
        for sk in ("enabled", "stroke_min", "stroke_max", "color_mode", "rot_max_deg", "vary_eye_shape"):
            if sk in sv_cfg:
                setattr(sv, sk, sv_cfg[sk])


def apply_dataset_preset(ui_state: Any, idx: int) -> str:
    idx = max(0, min(len(DATASET_GEN_PRESETS) - 1, int(idx)))
    name, cfg = DATASET_GEN_PRESETS[idx]
    apply_dataset_settings_dict(ui_state, cfg)
    return name


def save_dataset_preset_json(ui_state: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dataset_settings_to_dict(ui_state), indent=2), encoding="utf-8")


def load_dataset_preset_json(ui_state: Any, path: Path) -> None:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    apply_dataset_settings_dict(ui_state, cfg)


def draw_dataset_generator_panel(
    ui_state: Any,
    actions: Any,
    root_p: Path,
    roi_opts: list[tuple[str, str, int | Path | None]],
) -> None:
    """Render the unified, preset-driven Dataset Generator controls inside any container."""
    pal = get_palette()
    presets_dir = root_p / "datasets" / "presets"
    fb: FileBrowserState = ui_state.ds_preset_fb

    # Presets card
    with section_card("Presets", fa6.ICON_FA_SLIDERS, id_suffix="ds_presets"):
        avail_x = imgui.get_content_region_avail().x
        apply_w = 64.0
        imgui.set_next_item_width(max(90.0, avail_x - apply_w - 8.0))
        c_p, ui_state.ds_preset_idx = imgui.combo(
            "##ds_preset_combo",
            ui_state.ds_preset_idx,
            [p[0] for p in DATASET_GEN_PRESETS],
        )
        if c_p:
            pname = apply_dataset_preset(ui_state, ui_state.ds_preset_idx)
            ui_state.dataset_status = f"Applied preset: {pname}"

        imgui.same_line()
        if imgui.button("Apply##ds_p", (apply_w, 0.0)):
            pname = apply_dataset_preset(ui_state, ui_state.ds_preset_idx)
            ui_state.dataset_status = f"Applied preset: {pname}"

        with prop_grid("ds_preset_file_grid", label_ratio=0.34) as ok:
            if ok:
                prop_row("Preset File")
                _, ui_state.ds_preset_file = imgui.input_text("##ds_pf", ui_state.ds_preset_file)

        b3_w = (imgui.get_content_region_avail().x - 16.0) / 3.0
        if imgui.button(f"{fa6.ICON_FA_FLOPPY_DISK} Save##ds_p", (b3_w, 26.0)):
            try:
                fname = ui_state.ds_preset_file.strip() or "my_preset.json"
                if not fname.endswith(".json"):
                    fname += ".json"
                save_dataset_preset_json(ui_state, presets_dir / fname)
                ui_state.dataset_status = f"Saved preset: {fname}"
            except Exception as exc:
                ui_state.dataset_status = f"Save err: {exc}"
        imgui.same_line()
        if imgui.button(f"{fa6.ICON_FA_FOLDER_OPEN} Load##ds_p", (b3_w, 26.0)):
            try:
                fn_l = ui_state.ds_preset_file.strip()
                if not fn_l.endswith(".json"):
                    fn_l += ".json"
                load_dataset_preset_json(ui_state, presets_dir / fn_l)
                ui_state.dataset_status = f"Loaded preset: {fn_l}"
            except Exception as exc:
                ui_state.dataset_status = f"Load err: {exc}"
        imgui.same_line()
        if imgui.button(f"{fa6.ICON_FA_ELLIPSIS} Browse##ds_p", (b3_w, 26.0)):
            presets_dir.mkdir(parents=True, exist_ok=True)

            def _on_pick_ds_preset(rel_p: str) -> None:
                sel = root_p / rel_p
                ui_state.ds_preset_file = sel.name
                try:
                    load_dataset_preset_json(ui_state, sel)
                    ui_state.dataset_status = f"Loaded preset: {sel.name}"
                except Exception as exc:
                    ui_state.dataset_status = f"Load err: {exc}"

            open_file_browser(
                fb,
                title="Browse Dataset Presets",
                base_dir=presets_dir,
                root_dir=root_p,
                extensions=(".json",),
                on_select=_on_pick_ds_preset,
            )

    # 1. Core Target & Output
    with section_card(
        "Core Target & Output",
        fa6.ICON_FA_DATABASE,
        id_suffix="ds_core",
        collapsible=True,
        default_open=True,
    ) as opened:
        if opened:
            with prop_grid("ds_core_grid") as ok:
                if ok:
                    prop_row("Pipeline")
                    _, ui_state.dataset_gen_mode = imgui.combo(
                        "##dsg_pipe",
                        ui_state.dataset_gen_mode,
                        ["Fast Synthetic 2D (No 3D/ROI)", "3D PBR + Fisheye/ROI"],
                    )
                    prop_row("Output Dir")
                    _, ui_state.dataset_out_dir = imgui.input_text("##dsg_out", ui_state.dataset_out_dir)

                    prop_row("Append Mode", "Append new samples to an existing dataset directory")
                    _, ui_state.dataset_append = imgui.checkbox("##dsg_app", ui_state.dataset_append)

                    prop_row("Classes")
                    _, ui_state.dataset_fast2d_preset_idx = imgui.combo(
                        "##dsg_cls",
                        ui_state.dataset_fast2d_preset_idx,
                        [p[0] for p in SYNTH_CLASS_PRESETS],
                    )
                    ui_state.dataset_synth_preset_idx = ui_state.dataset_fast2d_preset_idx

                    prop_row("Group Fakes", "Group fake/decoy and FP crops into the 'unknown' class")
                    _, ui_state.dataset_group_unknown = imgui.checkbox("##dsg_unk", ui_state.dataset_group_unknown)

                    prop_row("Image Size")
                    _, ui_state.dataset_fast2d_size_idx = imgui.combo(
                        "##dsg_sz",
                        ui_state.dataset_fast2d_size_idx,
                        ["32 x 32", "64 x 64"],
                    )

                    prop_row("Format")
                    fmt_idx = 1 if ui_state.dataset_fast2d_bw else 0
                    c_fmt, fmt_idx = imgui.combo("##dsg_fmt", fmt_idx, ["Grayscale", "Otsu BW"])
                    if c_fmt:
                        ui_state.dataset_fast2d_bw = (fmt_idx == 1)
                        ui_state.dataset_gt_bw = fmt_idx

                    prop_row("Samples")
                    _, ui_state.dataset_samples = imgui.slider_int("##dsg_n", ui_state.dataset_samples, 20, 10000)

                    prop_row("Seed")
                    _, ui_state.dataset_seed = imgui.input_int("##dsg_seed", ui_state.dataset_seed)

    # 2. Smiley & Target Style (Progressive Disclosure)
    with section_card(
        "Smiley & Target Style",
        fa6.ICON_FA_FACE_SMILE,
        id_suffix="ds_style",
        collapsible=True,
        default_open=False,
    ) as opened:
        if opened:
            sv = ui_state.smiley_var
            with prop_grid("ds_style_grid") as ok:
                if ok:
                    prop_row("Randomize Style")
                    _, sv.enabled = imgui.checkbox("##dsg_sv_en", sv.enabled)
                    if sv.enabled:
                        prop_row("Colors")
                        _, sv.color_mode = imgui.combo(
                            "##dsg_sv_col",
                            sv.color_mode,
                            ["High-Contrast All", "Dark / Charcoal Only", "Vibrant Colors", "Low-Contrast / Pastel"],
                        )
                        prop_row("Stroke Min")
                        _, sv.stroke_min = imgui.slider_float("##dsg_sv_smin", sv.stroke_min, 1.0, 6.0, "%.1f")
                        prop_row("Stroke Max")
                        _, sv.stroke_max = imgui.slider_float("##dsg_sv_smax", sv.stroke_max, 1.5, 9.5, "%.1f")
                        sv.stroke_max = max(sv.stroke_min, sv.stroke_max)
                        prop_row("Rotation +/-")
                        _, sv.rot_max_deg = imgui.slider_float("##dsg_sv_rot", sv.rot_max_deg, 0.0, 180.0, "%.0f deg")
                        prop_row("Vary Eye Shape")
                        _, sv.vary_eye_shape = imgui.checkbox("##dsg_sv_eye", sv.vary_eye_shape)

                    prop_row("White Outside", "Force pure white pixels outside the target boundary")
                    _, ui_state.dataset_fast2d_white_outside = imgui.checkbox("##dsg_wout", ui_state.dataset_fast2d_white_outside)

                    prop_row("Fake White Rim")
                    _, ui_state.dataset_fast2d_fake_white_ratio = imgui.slider_float(
                        "##dsg_fwr",
                        ui_state.dataset_fast2d_fake_white_ratio,
                        0.0,
                        1.0,
                        "%.2f",
                    )

                    prop_row("Rim Pad Min")
                    _, ui_state.dataset_fast2d_rim_pad_min = imgui.slider_float(
                        "##dsg_rmin",
                        ui_state.dataset_fast2d_rim_pad_min,
                        1.00,
                        1.25,
                        "%.2fx",
                    )

                    prop_row("Rim Pad Max")
                    _, ui_state.dataset_fast2d_rim_pad_max = imgui.slider_float(
                        "##dsg_rmax",
                        ui_state.dataset_fast2d_rim_pad_max,
                        1.00,
                        1.35,
                        "%.2fx",
                    )
                    ui_state.dataset_fast2d_rim_pad_max = max(
                        ui_state.dataset_fast2d_rim_pad_min,
                        ui_state.dataset_fast2d_rim_pad_max,
                    )

    # 3. Camera & Sensor Realism (Progressive Disclosure)
    with section_card(
        "Camera & Sensor Realism",
        fa6.ICON_FA_CAMERA,
        id_suffix="ds_cam",
        collapsible=True,
        default_open=False,
    ) as opened:
        if opened:
            with prop_grid("ds_cam_grid") as ok:
                if ok:
                    prop_row("Perspective Tilt")
                    _, ui_state.dataset_fast2d_persp_deg = imgui.slider_float(
                        "##dsg_persp",
                        ui_state.dataset_fast2d_persp_deg,
                        0.0,
                        45.0,
                        "%.0f deg",
                    )
                    prop_row("Blur Prob")
                    _, ui_state.dataset_fast2d_blur_prob = imgui.slider_float(
                        "##dsg_blur",
                        ui_state.dataset_fast2d_blur_prob,
                        0.0,
                        1.0,
                        "%.2f",
                    )
                    prop_row("Sensor Noise Max")
                    _, ui_state.dataset_fast2d_noise_max = imgui.slider_float(
                        "##dsg_noise",
                        ui_state.dataset_fast2d_noise_max,
                        0.0,
                        25.0,
                        "%.1f",
                    )
                    prop_row("JPEG Min Q")
                    _, ui_state.dataset_fast2d_jpeg_min = imgui.slider_int(
                        "##dsg_jpg",
                        ui_state.dataset_fast2d_jpeg_min,
                        30,
                        100,
                    )
                    prop_row("Gain Min")
                    _, ui_state.dataset_fast2d_gain_min = imgui.slider_float(
                        "##dsg_gmin",
                        ui_state.dataset_fast2d_gain_min,
                        0.45,
                        1.2,
                        "%.2fx",
                    )
                    prop_row("Gain Max")
                    _, ui_state.dataset_fast2d_gain_max = imgui.slider_float(
                        "##dsg_gmax",
                        ui_state.dataset_fast2d_gain_max,
                        0.8,
                        1.6,
                        "%.2fx",
                    )
                    ui_state.dataset_fast2d_gain_max = max(
                        ui_state.dataset_fast2d_gain_min,
                        ui_state.dataset_fast2d_gain_max,
                    )

    # 4. 3D PBR & ROI Options
    with section_card(
        "3D PBR & ROI Options",
        fa6.ICON_FA_CUBE,
        id_suffix="ds_3d",
        collapsible=True,
        default_open=(ui_state.dataset_gen_mode == 1),
    ) as opened:
        if opened:
            if ui_state.dataset_gen_mode == 0:
                badge("Active when Pipeline = 3D PBR + Fisheye/ROI", tone="neutral", icon=fa6.ICON_FA_CIRCLE_INFO)
                imgui.spacing()
            with prop_grid("ds_3d_grid") as ok:
                if ok:
                    prop_row("3-Tile Studio", "Render inside an isolated 3-tile PBR studio instead of the maze")
                    _, ui_state.dataset_studio_1wall = imgui.checkbox("##dsg3d_studio", ui_state.dataset_studio_1wall)

                    prop_row("Vary Image", "Randomize victim image after every visit")
                    _, ui_state.dataset_synth_all = imgui.checkbox("##dsg3d_vary", ui_state.dataset_synth_all)

                    prop_row("ROI Mode")
                    _, ui_state.dataset_roi_mode = imgui.combo(
                        "##dsg3d_roi",
                        ui_state.dataset_roi_mode,
                        ["Vision ROI + IoU Check", "Ground-Truth 3D ROI", "Vision ROI (No IoU)"],
                    )

                    if ui_state.dataset_roi_mode == 0:
                        prop_row("Save Stray FP", "Save stray ROIs as background_fp")
                        _, ui_state.dataset_save_fp = imgui.checkbox("##dsg3d_fp", ui_state.dataset_save_fp)

                    if ui_state.dataset_roi_mode in (0, 2):
                        ui_state.dataset_roi_script_idx = min(ui_state.dataset_roi_script_idx, len(roi_opts) - 1)
                        prop_row("ROI Script")
                        _, ui_state.dataset_roi_script_idx = imgui.combo(
                            "##dsg3d_script",
                            ui_state.dataset_roi_script_idx,
                            [o[0] for o in roi_opts],
                        )

                    prop_row("3D Wall Fakes")
                    _, ui_state.dataset_include_wall_fakes = imgui.checkbox(
                        "##dsg3d_fakes",
                        ui_state.dataset_include_wall_fakes,
                    )

                    prop_row("Difficulty")
                    _, ui_state.dataset_curriculum_idx = imgui.combo(
                        "##dsg3d_diff",
                        ui_state.dataset_curriculum_idx,
                        ["Off (Manual)", "Easy", "Medium", "Hard"],
                    )

    # Action CTA / Progress
    if ui_state.dataset_exporting:
        imgui.progress_bar(ui_state.dataset_progress, (-1.0, 24.0), ui_state.dataset_progress_text)
        imgui.spacing()
        if primary_button("Cancel Generation##dsg", icon=fa6.ICON_FA_STOP, width=-1.0, height=30.0, tone="err"):
            actions.cancel_export = True
    else:
        btn_lbl = "Generate Fast 2D Dataset" if ui_state.dataset_gen_mode == 0 else "Generate 3D PBR Dataset"
        if primary_button(btn_lbl, icon=fa6.ICON_FA_PLAY, width=-1.0, height=36.0, tone="ok"):
            if ui_state.dataset_gen_mode == 0:
                actions.generate_fast2d = True
            else:
                actions.export_dataset = True

    if ui_state.dataset_status:
        imgui.spacing()
        st_low = ui_state.dataset_status.lower()
        tone = "err" if "err" in st_low else ("ok" if ("saved" in st_low or "done" in st_low or "generated" in st_low) else "info")
        with mono_font():
            imgui.text_colored(pal.err if tone == "err" else pal.text_muted, ui_state.dataset_status)

    draw_file_browser_modal(fb)


def draw_dataset_generator_window(
    ui_state: Any,
    actions: Any,
    root_p: Path,
    roi_opts: list[tuple[str, str, int | Path | None]],
) -> None:
    """Render the unified, preset-driven Dataset Generator window."""
    if imgui.begin("Dataset Generator"):
        draw_dataset_generator_panel(ui_state, actions, root_p, roi_opts)
    imgui.end()
