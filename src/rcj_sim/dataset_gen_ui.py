"""Unified, preset-driven Dataset Generator UI for Fast 2D & 3D PBR + ROI generation."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any

from imgui_bundle import imgui

from .dataset_exporter import SYNTH_CLASS_PRESETS
from .file_browser import FileBrowserState, draw_file_browser_modal, open_file_browser


DATASET_GEN_PRESETS: list[tuple[str, dict[str, Any]]] = [
    (
        "CM5 64x64 ResNet (5-Class Balanced)",
        {
            "dataset_gen_mode": 0,
            "dataset_out_dir": "datasets/cm5_64x64_resnet",
            "dataset_fast2d_preset_idx": 1,  # All 5 Classes
            "dataset_fast2d_size_idx": 1,    # 64x64
            "dataset_fast2d_bw": False,
            "dataset_gt_bw": 0,
            "dataset_group_unknown": True,
            "dataset_samples": 3000,
            "dataset_fast2d_persp_deg": 24.0,
            "dataset_fast2d_noise_max": 9.0,
            "dataset_fast2d_white_outside": True,
            "dataset_fast2d_fake_white_ratio": 0.40,
            "dataset_fast2d_rim_pad_min": 1.04,
            "dataset_fast2d_rim_pad_max": 1.18,
            "dataset_fast2d_blur_prob": 0.35,
            "dataset_fast2d_jpeg_min": 55,
            "dataset_fast2d_gain_min": 0.72,
            "dataset_fast2d_gain_max": 1.28,
            "smiley_var": {
                "enabled": True, "stroke_min": 2.0, "stroke_max": 6.0,
                "color_mode": 0, "rot_max_deg": 20.0, "vary_eye_shape": True,
            },
        },
    ),
    (
        "CM5 64x64 Otsu BW (High-Contrast)",
        {
            "dataset_gen_mode": 0,
            "dataset_out_dir": "datasets/cm5_64x64_otsu",
            "dataset_fast2d_preset_idx": 1,
            "dataset_fast2d_size_idx": 1,
            "dataset_fast2d_bw": True,
            "dataset_gt_bw": 1,
            "dataset_group_unknown": True,
            "dataset_samples": 3000,
            "dataset_fast2d_persp_deg": 20.0,
            "dataset_fast2d_noise_max": 6.0,
            "dataset_fast2d_white_outside": True,
            "dataset_fast2d_fake_white_ratio": 0.45,
            "dataset_fast2d_rim_pad_min": 1.03,
            "dataset_fast2d_rim_pad_max": 1.15,
            "dataset_fast2d_blur_prob": 0.25,
            "dataset_fast2d_jpeg_min": 65,
            "dataset_fast2d_gain_min": 0.78,
            "dataset_fast2d_gain_max": 1.22,
            "smiley_var": {
                "enabled": True, "stroke_min": 2.2, "stroke_max": 6.5,
                "color_mode": 1, "rot_max_deg": 18.0, "vary_eye_shape": True,
            },
        },
    ),
    (
        "CM5 32x32 Tiny-CNN (Ultra-Fast)",
        {
            "dataset_gen_mode": 0,
            "dataset_out_dir": "datasets/smiley_32x32",
            "dataset_fast2d_preset_idx": 1,
            "dataset_fast2d_size_idx": 0,    # 32x32
            "dataset_fast2d_bw": False,
            "dataset_gt_bw": 0,
            "dataset_group_unknown": True,
            "dataset_samples": 2000,
            "dataset_fast2d_persp_deg": 20.0,
            "dataset_fast2d_noise_max": 8.0,
            "dataset_fast2d_white_outside": True,
            "dataset_fast2d_fake_white_ratio": 0.40,
            "dataset_fast2d_rim_pad_min": 1.04,
            "dataset_fast2d_rim_pad_max": 1.16,
            "dataset_fast2d_blur_prob": 0.30,
            "dataset_fast2d_jpeg_min": 60,
            "dataset_fast2d_gain_min": 0.75,
            "dataset_fast2d_gain_max": 1.25,
            "smiley_var": {
                "enabled": True, "stroke_min": 2.0, "stroke_max": 5.5,
                "color_mode": 0, "rot_max_deg": 15.0, "vary_eye_shape": True,
            },
        },
    ),
    (
        "3D PBR Studio + Vision ROI (Hard)",
        {
            "dataset_gen_mode": 1,
            "dataset_out_dir": "datasets/pbr_3d_hard",
            "dataset_studio_1wall": True,
            "dataset_synth_all": True,
            "dataset_synth_preset_idx": 1,
            "dataset_roi_mode": 0,
            "dataset_save_fp": True,
            "dataset_group_unknown": True,
            "dataset_include_wall_fakes": True,
            "dataset_curriculum_idx": 3,     # Hard
            "dataset_samples": 1200,
        },
    ),
    (
        "Quick Smoke Test (200 Samples)",
        {
            "dataset_gen_mode": 0,
            "dataset_out_dir": "datasets/smoke_test",
            "dataset_fast2d_preset_idx": 1,
            "dataset_fast2d_size_idx": 1,
            "dataset_fast2d_bw": False,
            "dataset_group_unknown": True,
            "dataset_samples": 200,
        },
    ),
]

_STATE_KEYS = (
    "dataset_gen_mode", "dataset_out_dir", "dataset_append",
    "dataset_fast2d_preset_idx", "dataset_fast2d_size_idx", "dataset_fast2d_bw",
    "dataset_group_unknown", "dataset_samples", "dataset_seed",
    "dataset_fast2d_persp_deg", "dataset_fast2d_noise_max",
    "dataset_fast2d_white_outside", "dataset_fast2d_fake_white_ratio",
    "dataset_fast2d_rim_pad_min", "dataset_fast2d_rim_pad_max",
    "dataset_fast2d_blur_prob", "dataset_fast2d_jpeg_min",
    "dataset_fast2d_gain_min", "dataset_fast2d_gain_max",
    "dataset_studio_1wall", "dataset_synth_all", "dataset_synth_preset_idx",
    "dataset_roi_mode", "dataset_gt_bw", "dataset_save_fp",
    "dataset_roi_script_idx", "dataset_include_wall_fakes", "dataset_curriculum_idx",
)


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
    presets_dir = root_p / "datasets" / "presets"

    # ---- PRESET BAR ----
    imgui.text("Presets")
    p_idx = int(getattr(ui_state, "_ds_preset_idx", 0))
    c_p, p_idx = imgui.combo(
        "##ds_preset_combo",
        p_idx,
        [p[0] for p in DATASET_GEN_PRESETS],
    )
    ui_state._ds_preset_idx = p_idx
    if c_p:
        pname = apply_dataset_preset(ui_state, p_idx)
        ui_state.dataset_status = f"Applied preset: {pname}"

    imgui.same_line()
    if imgui.button("Apply##ds_p"):
        pname = apply_dataset_preset(ui_state, p_idx)
        ui_state.dataset_status = f"Applied preset: {pname}"

    p_name = str(getattr(ui_state, "_ds_preset_file", "my_preset.json"))
    _, p_name = imgui.input_text("Preset File##ds_pf", p_name)
    ui_state._ds_preset_file = p_name
    b3_w = (imgui.get_content_region_avail().x - 16.0) / 3.0
    if imgui.button("Save Preset##ds_p", (b3_w, 24.0)):
        try:
            fname = p_name.strip() or "my_preset.json"
            if not fname.endswith(".json"):
                fname += ".json"
            save_dataset_preset_json(ui_state, presets_dir / fname)
            ui_state.dataset_status = f"Saved preset: {fname}"
        except Exception as exc:
            ui_state.dataset_status = f"Save err: {exc}"
    imgui.same_line()
    if imgui.button("Load Preset##ds_p", (b3_w, 24.0)):
        try:
            fn_l = p_name.strip()
            if not fn_l.endswith(".json"):
                fn_l += ".json"
            load_dataset_preset_json(ui_state, presets_dir / fn_l)
            ui_state.dataset_status = f"Loaded preset: {fn_l}"
        except Exception as exc:
            ui_state.dataset_status = f"Load err: {exc}"
    imgui.same_line()
    fb = getattr(ui_state, "_ds_preset_fb", None)
    if fb is None:
        fb = FileBrowserState()
        ui_state._ds_preset_fb = fb
    if imgui.button("Browse...##ds_p", (b3_w, 24.0)):
        presets_dir.mkdir(parents=True, exist_ok=True)
        def _on_pick_ds_preset(rel_p: str) -> None:
            sel = root_p / rel_p
            ui_state._ds_preset_file = sel.name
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

    imgui.separator()

    # ---- 1. CORE TARGET & OUTPUT (Unified) ----
    if imgui.collapsing_header("1. Core Target & Output", imgui.TreeNodeFlags_.default_open):
        _, ui_state.dataset_gen_mode = imgui.combo(
            "Pipeline##dsg",
            ui_state.dataset_gen_mode,
            ["Fast Synthetic 2D (No 3D/ROI)", "3D PBR + Fisheye/ROI"],
        )
        _, ui_state.dataset_out_dir = imgui.input_text("Output Dir##dsg", ui_state.dataset_out_dir)
        _, ui_state.dataset_append = imgui.checkbox("Append to Existing Dataset##dsg", ui_state.dataset_append)

        # Sync class preset across 2D & 3D
        _, ui_state.dataset_fast2d_preset_idx = imgui.combo(
            "Classes##dsg",
            ui_state.dataset_fast2d_preset_idx,
            [p[0] for p in SYNTH_CLASS_PRESETS],
        )
        ui_state.dataset_synth_preset_idx = ui_state.dataset_fast2d_preset_idx
        _, ui_state.dataset_group_unknown = imgui.checkbox("Group Fakes/FP as 'unknown'##dsg", ui_state.dataset_group_unknown)

        _, ui_state.dataset_fast2d_size_idx = imgui.combo("Image Size##dsg", ui_state.dataset_fast2d_size_idx, ["32 x 32", "64 x 64"])
        fmt_idx = 1 if ui_state.dataset_fast2d_bw else 0
        c_fmt, fmt_idx = imgui.combo("Format##dsg", fmt_idx, ["Grayscale", "Otsu BW"])
        if c_fmt:
            ui_state.dataset_fast2d_bw = (fmt_idx == 1)
            ui_state.dataset_gt_bw = fmt_idx

        _, ui_state.dataset_samples = imgui.slider_int("Samples##dsg", ui_state.dataset_samples, 20, 10000)
        _, ui_state.dataset_seed = imgui.input_int("Seed##dsg", ui_state.dataset_seed)

    # ---- 2. SMILEY & TARGET STYLE ----
    if imgui.collapsing_header("2. Smiley & Target Style", imgui.TreeNodeFlags_.default_open):
        sv = ui_state.smiley_var
        _, sv.enabled = imgui.checkbox("Randomize Smiley Style##dsg", sv.enabled)
        if sv.enabled:
            _, sv.color_mode = imgui.combo(
                "Colors##dsg",
                sv.color_mode,
                ["High-Contrast All", "Dark / Charcoal Only", "Vibrant Colors", "Low-Contrast / Pastel"],
            )
            _, sv.stroke_min = imgui.slider_float("Stroke Min##dsg", sv.stroke_min, 1.0, 6.0, "%.1f")
            _, sv.stroke_max = imgui.slider_float("Stroke Max##dsg", sv.stroke_max, 1.5, 9.5, "%.1f")
            sv.stroke_max = max(sv.stroke_min, sv.stroke_max)
            _, sv.rot_max_deg = imgui.slider_float("Rotation +/-##dsg", sv.rot_max_deg, 0.0, 180.0, "%.0f deg")
            _, sv.vary_eye_shape = imgui.checkbox("Vary Eye Shape##dsg", sv.vary_eye_shape)
        _, ui_state.dataset_fast2d_white_outside = imgui.checkbox("Pure White Outside Targets##dsg", ui_state.dataset_fast2d_white_outside)
        _, ui_state.dataset_fast2d_fake_white_ratio = imgui.slider_float("Fakes White-Rim Ratio##dsg", ui_state.dataset_fast2d_fake_white_ratio, 0.0, 1.0, "%.2f")
        _, ui_state.dataset_fast2d_rim_pad_min = imgui.slider_float("Rim Pad Min##dsg", ui_state.dataset_fast2d_rim_pad_min, 1.00, 1.25, "%.2fx")
        _, ui_state.dataset_fast2d_rim_pad_max = imgui.slider_float("Rim Pad Max##dsg", ui_state.dataset_fast2d_rim_pad_max, 1.00, 1.35, "%.2fx")
        ui_state.dataset_fast2d_rim_pad_max = max(ui_state.dataset_fast2d_rim_pad_min, ui_state.dataset_fast2d_rim_pad_max)

    # ---- 3. CAMERA & SENSOR REALISM ----
    if imgui.collapsing_header("3. Camera & Sensor Realism"):
        _, ui_state.dataset_fast2d_persp_deg = imgui.slider_float("Perspective Tilt##dsg", ui_state.dataset_fast2d_persp_deg, 0.0, 45.0, "%.0f deg")
        _, ui_state.dataset_fast2d_blur_prob = imgui.slider_float("Blur Prob##dsg", ui_state.dataset_fast2d_blur_prob, 0.0, 1.0, "%.2f")
        _, ui_state.dataset_fast2d_noise_max = imgui.slider_float("Sensor Noise Max##dsg", ui_state.dataset_fast2d_noise_max, 0.0, 25.0, "%.1f")
        _, ui_state.dataset_fast2d_jpeg_min = imgui.slider_int("JPEG Min Q##dsg", ui_state.dataset_fast2d_jpeg_min, 30, 100)
        _, ui_state.dataset_fast2d_gain_min = imgui.slider_float("Gain Min##dsg", ui_state.dataset_fast2d_gain_min, 0.45, 1.2, "%.2fx")
        _, ui_state.dataset_fast2d_gain_max = imgui.slider_float("Gain Max##dsg", ui_state.dataset_fast2d_gain_max, 0.8, 1.6, "%.2fx")
        ui_state.dataset_fast2d_gain_max = max(ui_state.dataset_fast2d_gain_min, ui_state.dataset_fast2d_gain_max)

    # ---- 4. 3D PBR & ROI SETTINGS ----
    hdr_flags = imgui.TreeNodeFlags_.default_open if ui_state.dataset_gen_mode == 1 else imgui.TreeNodeFlags_.none
    if imgui.collapsing_header("4. 3D PBR & ROI Options", hdr_flags):
        if ui_state.dataset_gen_mode == 0:
            imgui.text_disabled("(Active when Pipeline = '3D PBR + Fisheye/ROI')")
        _, ui_state.dataset_studio_1wall = imgui.checkbox("Use 3-Tile Studio (Instead of Maze)##dsg3d", ui_state.dataset_studio_1wall)
        _, ui_state.dataset_synth_all = imgui.checkbox("Vary Victim Image After Every Visit##dsg3d", ui_state.dataset_synth_all)
        _, ui_state.dataset_roi_mode = imgui.combo(
            "ROI Mode##dsg3d",
            ui_state.dataset_roi_mode,
            ["Vision ROI + IoU Check", "Ground-Truth 3D ROI", "Vision ROI (No IoU)"],
        )
        if ui_state.dataset_roi_mode == 0:
            _, ui_state.dataset_save_fp = imgui.checkbox("Save Stray ROIs as background_fp##dsg3d", ui_state.dataset_save_fp)
        if ui_state.dataset_roi_mode in (0, 2):
            ui_state.dataset_roi_script_idx = min(ui_state.dataset_roi_script_idx, len(roi_opts) - 1)
            _, ui_state.dataset_roi_script_idx = imgui.combo(
                "ROI Script##dsg3d",
                ui_state.dataset_roi_script_idx,
                [o[0] for o in roi_opts],
            )
        _, ui_state.dataset_include_wall_fakes = imgui.checkbox("Include 3D Wall Fakes##dsg3d", ui_state.dataset_include_wall_fakes)
        _, ui_state.dataset_curriculum_idx = imgui.combo(
            "Difficulty##dsg3d",
            ui_state.dataset_curriculum_idx,
            ["Off (Manual)", "Easy", "Medium", "Hard"],
        )

    imgui.separator()
    if ui_state.dataset_exporting:
        imgui.progress_bar(ui_state.dataset_progress, (-1, 24.0), ui_state.dataset_progress_text)
        if imgui.button("Cancel Generation##dsg", (-1, 28.0)):
            actions.cancel_export = True
    else:
        imgui.push_style_color(imgui.Col_.button, (0.14, 0.58, 0.34, 1.0))
        imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
        btn_lbl = "Generate Fast 2D Dataset" if ui_state.dataset_gen_mode == 0 else "Generate 3D PBR Dataset"
        if imgui.button(btn_lbl, (-1, 34.0)):
            if ui_state.dataset_gen_mode == 0:
                actions.generate_fast2d = True
            else:
                actions.export_dataset = True
        imgui.pop_style_color(2)

    if ui_state.dataset_status:
        imgui.text_wrapped(ui_state.dataset_status)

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
