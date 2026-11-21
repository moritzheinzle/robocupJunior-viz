"""CNN Training config, live training charts, deduplicated confusion/F1 tables, and ONNX tester panel."""

from __future__ import annotations

import json
from pathlib import Path
import random as _rnd
from typing import Any

from imgui_bundle import imgui

from ...dataset.cnn_trainer import (
    MODEL_REGISTRY,
    deploy_onnx_to_cm5,
    evaluate_onnx_detailed,
    get_model_spec,
    load_onnx_classifier,
    perturb_image_for_test,
    predict_onnx_sample,
    start_cnn_training,
)
from .dataset_panel import DatasetExplorerState
from .file_browser import open_file_browser


def _draw_dual_curve_chart(
    title: str,
    s1: list[float],
    s2: list[float],
    lbl1: str,
    lbl2: str,
    col1_dark: tuple[int, int, int, int],
    col2_dark: tuple[int, int, int, int],
    col1_light: tuple[int, int, int, int],
    col2_light: tuple[int, int, int, int],
    y_min: float | None = None,
    y_max: float | None = None,
    as_pct: bool = False,
    height: float = 112.0,
) -> None:
    """Draw a theme-aware, interactive multi-curve chart with axes, legend, and hover tooltip."""
    is_light = imgui.get_style().color_(imgui.Col_.window_bg).x > 0.5
    c1 = col1_light if is_light else col1_dark
    c2 = col2_light if is_light else col2_dark

    def _fmt(v: float) -> str:
        return f"{v * 100.0:.1f}%" if as_pct else f"{v:.3f}"

    dl = imgui.get_window_draw_list()
    avail_w = max(180.0, imgui.get_content_region_avail().x)

    imgui.text(title)
    imgui.same_line()
    imgui.text_disabled("  ")
    imgui.same_line()
    lp = imgui.get_cursor_screen_pos()
    dl.add_circle_filled(imgui.ImVec2(lp.x + 5, lp.y + 8), 4.5, imgui.IM_COL32(*c1))
    imgui.dummy((12, 14))
    imgui.same_line(0, 3)
    imgui.text(f"{lbl1}: {_fmt(s1[-1]) if s1 else '-'}")
    imgui.same_line()
    lp2 = imgui.get_cursor_screen_pos()
    dl.add_circle_filled(imgui.ImVec2(lp2.x + 8, lp2.y + 8), 4.5, imgui.IM_COL32(*c2))
    imgui.dummy((15, 14))
    imgui.same_line(0, 3)
    imgui.text(f"{lbl2}: {_fmt(s2[-1]) if s2 else '-'}")

    p0 = imgui.get_cursor_screen_pos()
    imgui.dummy((avail_w, height))
    p1 = imgui.ImVec2(p0.x + avail_w, p0.y + height)

    bg_col = imgui.IM_COL32(250, 249, 246, 255) if is_light else imgui.IM_COL32(26, 29, 36, 235)
    brd_col = imgui.IM_COL32(205, 200, 190, 255) if is_light else imgui.IM_COL32(70, 76, 90, 220)
    grid_col = imgui.IM_COL32(226, 222, 214, 255) if is_light else imgui.IM_COL32(55, 60, 72, 160)
    txt_col = imgui.IM_COL32(95, 98, 108, 255) if is_light else imgui.IM_COL32(165, 172, 185, 255)

    dl.add_rect_filled(p0, p1, bg_col, 6.0)
    dl.add_rect(p0, p1, brd_col, 6.0)

    pad_l, pad_r, pad_t, pad_b = 44.0, 10.0, 8.0, 18.0
    gx0, gy0 = p0.x + pad_l, p0.y + pad_t
    gx1, gy1 = p1.x - pad_r, p1.y - pad_b
    gw, gh = max(20.0, gx1 - gx0), max(20.0, gy1 - gy0)

    vals = [v for v in (s1 + s2) if v == v]
    lo = (min(vals) if vals else 0.0) if y_min is None else y_min
    hi = (max(vals) if vals else 1.0) if y_max is None else y_max
    if hi - lo < 1e-6:
        hi = lo + 1.0

    for frac in (0.0, 0.5, 1.0):
        yy = gy1 - frac * gh
        dl.add_line(imgui.ImVec2(gx0, yy), imgui.ImVec2(gx1, yy), grid_col, 1.0)
        lbl = f"{(lo + frac * (hi - lo)) * 100:.0f}%" if as_pct else f"{lo + frac * (hi - lo):.2f}"
        dl.add_text(imgui.ImVec2(p0.x + 5.0, yy - 7.0), txt_col, lbl)

    n_max = max(len(s1), len(s2))
    if n_max >= 1:
        dl.add_text(imgui.ImVec2(gx0, gy1 + 2.0), txt_col, "E1")
        if n_max > 1:
            end_lbl = f"E{n_max}"
            dl.add_text(imgui.ImVec2(gx1 - len(end_lbl) * 7.0, gy1 + 2.0), txt_col, end_lbl)

    if len(vals) < 1:
        return

    def _plot(series: list[float], c_rgba: tuple[int, int, int, int]) -> list[imgui.ImVec2]:
        n = len(series)
        if n == 0:
            return []
        u32 = imgui.IM_COL32(*c_rgba)
        pts: list[imgui.ImVec2] = []
        for i, val in enumerate(series):
            x = gx0 + (gw * (i / float(max(1, n_max - 1))) if n_max > 1 else 0.0)
            t = max(0.0, min(1.0, (val - lo) / (hi - lo)))
            y = gy1 - t * gh
            pts.append(imgui.ImVec2(x, y))
        for i in range(len(pts) - 1):
            dl.add_line(pts[i], pts[i + 1], u32, 2.2)
        if n <= 35:
            for pt in pts:
                dl.add_circle_filled(pt, 2.5, u32)
        return pts

    pts1 = _plot(s1, c1)
    pts2 = _plot(s2, c2)

    if imgui.is_item_hovered() and n_max >= 1:
        mp = imgui.get_mouse_pos()
        if gx0 <= mp.x <= gx1 and gy0 <= mp.y <= gy1:
            rel = (mp.x - gx0) / gw if n_max > 1 else 0.0
            idx = min(n_max - 1, max(0, int(round(rel * (n_max - 1)))))
            hx = gx0 + (gw * (idx / float(max(1, n_max - 1))) if n_max > 1 else 0.0)
            dl.add_line(imgui.ImVec2(hx, gy0), imgui.ImVec2(hx, gy1), brd_col, 1.0)
            if idx < len(pts1):
                dl.add_circle_filled(pts1[idx], 4.5, imgui.IM_COL32(*c1))
            if idx < len(pts2):
                dl.add_circle_filled(pts2[idx], 4.5, imgui.IM_COL32(*c2))
            t1 = _fmt(s1[idx]) if idx < len(s1) else "-"
            t2 = _fmt(s2[idx]) if idx < len(s2) else "-"
            imgui.set_tooltip(f"Epoch {idx + 1}\n{lbl1}: {t1}\n{lbl2}: {t2}")


def _draw_confusion_matrix(
    cm: list[list[int]],
    classes: list[str],
    *,
    table_id: str = "##CMTable",
    stretch: bool = False,
) -> None:
    """Shared confusion matrix table renderer used by both Training Graphs and ONNX Tester."""
    if not cm or not classes:
        return
    n = len(classes)
    flags = imgui.TableFlags_.borders | (
        imgui.TableFlags_.sizing_stretch_same if stretch else imgui.TableFlags_.sizing_fixed_fit
    )
    if imgui.begin_table(table_id, n + 1, flags):
        imgui.table_setup_column("True \\ Pred")
        for c in classes:
            imgui.table_setup_column(c[:9 if stretch else 6])
        imgui.table_headers_row()
        for r_i, cname in enumerate(classes):
            imgui.table_next_row()
            imgui.table_set_column_index(0)
            imgui.text(cname[:10])
            row_sum = max(1, sum(cm[r_i]))
            for c_i in range(n):
                imgui.table_set_column_index(c_i + 1)
                cnt = cm[r_i][c_i]
                frac = cnt / float(row_sum)
                if r_i == c_i:
                    bg = imgui.IM_COL32(30, int(70 + 130 * frac), 55, 190)
                elif cnt > 0:
                    bg = imgui.IM_COL32(int(90 + 130 * frac), 35, 35, 190)
                else:
                    bg = imgui.IM_COL32(30, 32, 38, 90)
                imgui.table_set_bg_color(imgui.TableBgTarget_.cell_bg, bg)
                imgui.text(str(cnt))
        imgui.end_table()


def _draw_per_class_f1_table(rows: list[dict[str, Any]], *, table_id: str = "##F1Table") -> None:
    """Shared per-class Precision/Recall/F1/Support table renderer."""
    if not rows:
        return
    if imgui.begin_table(table_id, 5, imgui.TableFlags_.borders | imgui.TableFlags_.row_bg):
        for col_name in ("Class", "Prec", "Rec", "F1", "N"):
            imgui.table_setup_column(col_name)
        imgui.table_headers_row()
        for r in rows:
            imgui.table_next_row()
            imgui.table_set_column_index(0); imgui.text(r["class"])
            imgui.table_set_column_index(1); imgui.text(f"{r['precision']*100:.1f}%")
            imgui.table_set_column_index(2); imgui.text(f"{r['recall']*100:.1f}%")
            imgui.table_set_column_index(3); imgui.text(f"{r['f1']*100:.1f}%")
            imgui.table_set_column_index(4); imgui.text(str(r["support"]))
        imgui.end_table()


def draw_cnn_train_config_panel(state: DatasetExplorerState, root_dir: Path) -> None:
    """Render CNN Training configuration, presets, progress, and CM5 deploy."""
    ts = state.train_state
    snap = ts.snapshot()
    tr_presets_dir = root_dir / "models" / "presets"
    _, ts.preset_file = imgui.input_text("Preset##trp", ts.preset_file)
    pb_w = (imgui.get_content_region_avail().x - 16.0) / 3.0

    def _tr_cfg_dict() -> dict[str, Any]:
        return {
            "dataset_dir": ts.dataset_dir, "out_onnx": ts.out_onnx,
            "input_size_idx": ts.input_size_idx, "arch_idx": ts.arch_idx,
            "preprocess_idx": ts.preprocess_idx, "epochs": ts.epochs,
            "batch_size": ts.batch_size, "lr": ts.lr,
            "use_class_weights": ts.use_class_weights,
            "early_stop_patience": ts.early_stop_patience,
            "augment": ts.augment, "real_cam_aug": ts.real_cam_aug,
        }

    def _apply_tr_cfg(cfg: dict[str, Any]) -> None:
        for k, v in cfg.items():
            if hasattr(ts, k):
                setattr(ts, k, v)

    if imgui.button("Save Preset##trp", (pb_w, 24.0)):
        try:
            fn = ts.preset_file.strip() or "train_preset.json"
            if not fn.endswith(".json"):
                fn += ".json"
            tr_presets_dir.mkdir(parents=True, exist_ok=True)
            (tr_presets_dir / fn).write_text(json.dumps(_tr_cfg_dict(), indent=2), encoding="utf-8")
            with ts._lock:
                ts.status_msg = f"Saved preset: {fn}"
        except Exception as exc:
            with ts._lock:
                ts.status_msg = f"Preset save err: {exc}"
    imgui.same_line()
    if imgui.button("Load Preset##trp", (pb_w, 24.0)):
        try:
            fn_l = ts.preset_file.strip()
            if not fn_l.endswith(".json"):
                fn_l += ".json"
            _apply_tr_cfg(json.loads((tr_presets_dir / fn_l).read_text(encoding="utf-8")))
            with ts._lock:
                ts.status_msg = f"Loaded preset: {fn_l}"
        except Exception as exc:
            with ts._lock:
                ts.status_msg = f"Preset load err: {exc}"
    imgui.same_line()
    if imgui.button("Browse...##trp", (pb_w, 24.0)):
        tr_presets_dir.mkdir(parents=True, exist_ok=True)

        def _pick_tr_preset(rel_p: str) -> None:
            sel = root_dir / rel_p
            ts.preset_file = sel.name
            try:
                _apply_tr_cfg(json.loads(sel.read_text(encoding="utf-8")))
                with ts._lock:
                    ts.status_msg = f"Loaded preset: {sel.name}"
            except Exception as exc:
                with ts._lock:
                    ts.status_msg = f"Preset load err: {exc}"

        open_file_browser(
            state.file_browser, title="Browse Training Presets",
            base_dir=tr_presets_dir, root_dir=root_dir, extensions=(".json",),
            on_select=_pick_tr_preset,
        )

    imgui.separator()
    bw_sm = 74.0
    imgui.set_next_item_width(max(120.0, imgui.get_content_region_avail().x - bw_sm - 88.0))
    _, ts.dataset_dir = imgui.input_text("Dataset Dir##tr", ts.dataset_dir)
    imgui.same_line()
    if imgui.button("Browse##trds", (bw_sm, 0.0)):
        ds_base = root_dir / "datasets"
        ds_base.mkdir(parents=True, exist_ok=True)
        open_file_browser(
            state.file_browser, title="Select Training Dataset",
            base_dir=ds_base, root_dir=root_dir, pick_dirs=True,
            on_select=lambda rp: setattr(ts, "dataset_dir", rp),
        )

    imgui.set_next_item_width(max(120.0, imgui.get_content_region_avail().x - bw_sm - 88.0))
    _, ts.out_onnx = imgui.input_text("Out ONNX##tr", ts.out_onnx)
    imgui.same_line()
    if imgui.button("Browse##trox", (bw_sm, 0.0)):
        m_base = root_dir / "models"
        m_base.mkdir(parents=True, exist_ok=True)
        open_file_browser(
            state.file_browser, title="Select ONNX Output",
            base_dir=m_base, root_dir=root_dir, extensions=(".onnx",),
            on_select=lambda rp: setattr(ts, "out_onnx", rp),
        )

    if imgui.button("Auto-Name ONNX##tr"):
        arch_s = get_model_spec(ts.arch_idx).short_name
        prep_s = "otsu" if ts.preprocess_idx == 1 else "gray"
        ts.out_onnx = f"models/{arch_s}_{ts.input_size}x{ts.input_size}_{prep_s}.onnx"
    imgui.same_line()
    if imgui.button("Load in Tester##tr"):
        state.tester.onnx_path = ts.out_onnx
        state.tester._loaded_key = None

    _, ts.input_size_idx = imgui.combo("Input Size##tr", ts.input_size_idx, ["32 x 32 (Fastest CM5)", "64 x 64 (High Detail)"])
    _, ts.arch_idx = imgui.combo("Architecture##tr", ts.arch_idx, [m.display_name for m in MODEL_REGISTRY])
    _, ts.preprocess_idx = imgui.combo("Preprocess##tr", ts.preprocess_idx, ["Normal Grayscale", "Otsu Threshold"])
    _, ts.epochs = imgui.slider_int("Epochs##tr", ts.epochs, 5, 100)
    _, ts.batch_size = imgui.slider_int("Batch Size##tr", ts.batch_size, 16, 256)
    _, ts.lr = imgui.slider_float("Learn Rate##tr", ts.lr, 1e-4, 5e-3, "%.4f")
    _, ts.use_class_weights = imgui.checkbox("Class-Weighted Loss##tr", ts.use_class_weights)
    imgui.same_line()
    _, ts.early_stop_patience = imgui.input_int("Early Stop (0=off)##tr", ts.early_stop_patience)
    ts.early_stop_patience = max(0, min(50, int(ts.early_stop_patience)))
    _, ts.augment = imgui.checkbox("Safe Augmentations (H-Flip/Shift/Gain)##tr", ts.augment)
    if ts.augment:
        _, ts.real_cam_aug = imgui.checkbox("Real-Cam Aug (Skew/Tilt/Blur/Gamma)##tr", ts.real_cam_aug)

    if snap["training"]:
        imgui.progress_bar(
            snap["progress"],
            (-1, 22.0),
            f"Ep {snap['epoch']}/{snap['epochs']} | Loss:{snap['train_loss']:.3f} | Val:{snap['val_acc']*100:.1f}% | ETA:{snap['eta_s']:.0f}s",
        )
        if imgui.button("Cancel Training##tr", (-1, 26.0)):
            ts.cancel_requested = True
    else:
        imgui.push_style_color(imgui.Col_.button, (0.14, 0.58, 0.34, 1.0))
        imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
        if imgui.button("Train & Export ONNX", (-1, 32.0)):
            start_cnn_training(ts, root_dir)
        imgui.pop_style_color(2)

    imgui.text_wrapped(snap["status_msg"])
    if snap["param_count"] > 0:
        imgui.text_disabled(
            f"Params: {snap['param_count'] / 1000.0:.1f}K | Best Val: {snap['best_val_acc']*100:.1f}% | "
            f"Time: {snap['elapsed_s']:.1f}s"
            + (f" | ONNX: {snap['onnx_size_kb']:.1f} KB" if snap["onnx_size_kb"] > 0 else "")
        )
    if snap["bench_summary"]:
        imgui.text_colored((0.18, 0.78, 0.45, 1.0), snap["bench_summary"])

    imgui.separator()
    imgui.text("Deploy to CM5 (robobert)")
    _, ts.cm5_host = imgui.input_text("Host##trcm5", ts.cm5_host)
    _, ts.cm5_dir = imgui.input_text("Remote Dir##trcm5", ts.cm5_dir)
    if imgui.button("Deploy .onnx to CM5", (-1, 28.0)):
        deploy_onnx_to_cm5(ts, root_dir)


def draw_cnn_train_graphs_panel(state: DatasetExplorerState) -> None:
    """Render live Accuracy/Loss graphs, Per-Class F1 table, and Confusion Matrix."""
    snap = state.train_state.snapshot()
    if not (snap["train_acc_hist"] or snap["train_loss_hist"] or snap["per_class_rows"] or snap["confusion_matrix"]):
        imgui.text_disabled("Start training on the left to see live Accuracy & Loss curves, Per-Class F1, and Confusion Matrix.")
        return

    if snap["param_count"] > 0:
        imgui.text_disabled(
            f"Params: {snap['param_count'] / 1000.0:.1f}K  |  Best Val: {snap['best_val_acc']*100:.1f}%  |  "
            f"Time: {snap['elapsed_s']:.1f}s"
            + (f"  |  ONNX: {snap['onnx_size_kb']:.1f} KB" if snap["onnx_size_kb"] > 0 else "")
        )
    if snap["bench_summary"]:
        imgui.text_colored((0.18, 0.78, 0.45, 1.0), snap["bench_summary"])

    if snap["train_acc_hist"] or snap["train_loss_hist"]:
        _draw_dual_curve_chart(
            "Accuracy",
            snap["train_acc_hist"],
            snap["val_acc_hist"],
            "Train",
            "Val",
            (70, 200, 255, 255),
            (70, 235, 130, 255),
            (28, 118, 215, 255),
            (20, 155, 78, 255),
            y_min=0.0,
            y_max=1.0,
            as_pct=True,
            height=135.0,
        )
        imgui.spacing()
        _draw_dual_curve_chart(
            "Loss",
            snap["train_loss_hist"],
            snap["val_loss_hist"],
            "Train",
            "Val",
            (255, 175, 65, 255),
            (245, 85, 95, 255),
            (210, 110, 15, 255),
            (200, 42, 62, 255),
            y_min=0.0,
            height=135.0,
        )

    if snap["per_class_rows"]:
        imgui.separator()
        _draw_per_class_f1_table(snap["per_class_rows"], table_id="##BenchTable")

    if snap["confusion_matrix"] and imgui.collapsing_header("Confusion Matrix##tr", imgui.TreeNodeFlags_.default_open):
        _draw_confusion_matrix(snap["confusion_matrix"], snap["confusion_classes"], table_id="##TrainCMTable")


def draw_cnn_tester_panel(state: DatasetExplorerState, root_dir: Path) -> None:
    """Render the ONNX CNN Tester panel with background full-dataset evaluation."""
    state._tasks.poll_completed()
    ts = state.train_state
    tst = state.tester

    def _load_tester_model(raw_path: str) -> None:
        p_onnx = Path(raw_path.strip())
        if not p_onnx.is_absolute():
            p_onnx = root_dir / p_onnx
        try:
            net, classes, in_sz = load_onnx_classifier(p_onnx)
            tst._net = net
            tst.classes = classes
            tst.input_size = in_sz
            tst._loaded_key = (str(p_onnx), p_onnx.stat().st_mtime)
            tst.last_sample_idx = None
            tst.batch_acc = None
            tst.batch_errors.clear()
            tst.cm_labels.clear()
            tst.cm_matrix.clear()
            tst.per_class_rows.clear()
            tst.sample_results.clear()
            tst.status_msg = f"Loaded {p_onnx.name} ({in_sz}x{in_sz}, {len(classes)} classes)"
        except Exception as exc:
            tst._net = None
            tst._loaded_key = None
            tst.status_msg = f"Load err: {exc}"

    imgui.push_item_width(220.0)
    _, tst.onnx_path = imgui.input_text("ONNX##tst", tst.onnx_path)
    imgui.pop_item_width()
    imgui.same_line()
    if imgui.button("Load##tst"):
        _load_tester_model(tst.onnx_path)
    imgui.same_line()
    if imgui.button("Use Trained##tst"):
        tst.onnx_path = ts.out_onnx
        _load_tester_model(tst.onnx_path)
    imgui.same_line()
    if imgui.button("Browse...##tst"):
        m_root = root_dir / "models"
        m_root.mkdir(parents=True, exist_ok=True)

        def _on_pick_onnx(rel_p: str) -> None:
            tst.onnx_path = rel_p
            _load_tester_model(rel_p)

        open_file_browser(
            state.file_browser,
            title="Browse ONNX Models",
            base_dir=m_root,
            root_dir=root_dir,
            extensions=(".onnx",),
            on_select=_on_pick_onnx,
        )
    _, tst.conf_thresh = imgui.slider_float("Conf Thresh (Unknown Fallback)##tst", tst.conf_thresh, 0.10, 0.99, "%.2f")
    imgui.text_wrapped(tst.status_msg)
    imgui.separator()

    if tst._net is not None and imgui.begin_tab_bar("##TesterTabs"):
        if imgui.begin_tab_item("Live Test Pad")[0]:
            if state.samples and imgui.button("Pick Random Sample##tst"):
                r_idx = _rnd.randrange(len(state.samples))
                state.selected_sample_idx = state.samples[r_idx].idx
                state.relabel_text = state.samples[r_idx].label

            if state.selected_sample_idx is not None and 0 <= state.selected_sample_idx < len(state.samples):
                sel = state.samples[state.selected_sample_idx]
                pkey = (tst.noise_sigma, tst.brightness_delta, tst.blur_k, tst.rot_deg, tst.h_flip)
                if (
                    tst.last_sample_idx != sel.idx
                    or tst.last_model_key != tst._loaded_key
                    or tst.last_perturb_key != pkey
                ):
                    pert = perturb_image_for_test(
                        sel.image_u8,
                        noise_sigma=tst.noise_sigma,
                        brightness_delta=tst.brightness_delta,
                        blur_k=tst.blur_k,
                        h_flip=tst.h_flip,
                        rot_deg=tst.rot_deg,
                    )
                    tst._last_perturbed_u8 = pert
                    pred, conf, probs, dt_ms = predict_onnx_sample(
                        tst._net, pert, tst.classes, tst.input_size
                    )
                    tst.last_sample_idx = sel.idx
                    tst.last_model_key = tst._loaded_key
                    tst.last_perturb_key = pkey
                    tst.last_pred = pred
                    tst.last_conf = conf
                    tst.last_probs = probs
                    tst.last_ms = dt_ms

                if tst.test_preview_glo != 0:
                    imgui.image(imgui.ImTextureRef(tst.test_preview_glo), (84.0, 84.0), uv0=(0, 1), uv1=(1, 0))
                    imgui.same_line(spacing=12.0)
                imgui.begin_group()
                eff_pred = tst.last_pred if tst.last_conf >= tst.conf_thresh else "unknown (low conf)"
                match = tst.last_pred == sel.label and tst.last_conf >= tst.conf_thresh
                col = (0.18, 0.82, 0.42, 1.0) if match else ((0.95, 0.72, 0.20, 1.0) if tst.last_conf < tst.conf_thresh else (0.95, 0.28, 0.25, 1.0))
                imgui.text(f"Sample #{sel.idx} | True: {sel.label}")
                imgui.text_colored(col, f"Pred: {eff_pred} ({tst.last_conf * 100:.1f}%)")
                imgui.text_disabled(f"Latency: {tst.last_ms:.2f} ms")
                imgui.end_group()

                for cname, prob in tst.last_probs:
                    imgui.progress_bar(float(prob), (-1, 15.0), f"{cname}: {prob * 100:.1f}%")

                imgui.separator()
                imgui.text("Perturbation Stress-Test:")
                imgui.push_item_width(140.0)
                _, tst.noise_sigma = imgui.slider_float("Noise##tstp", tst.noise_sigma, 0.0, 35.0, "%.1f")
                imgui.same_line()
                _, tst.brightness_delta = imgui.slider_float("Bright##tstp", tst.brightness_delta, -80.0, 80.0, "%.0f")
                _, tst.rot_deg = imgui.slider_float("Rot##tstp", tst.rot_deg, -180.0, 180.0, "%.0f deg")
                imgui.same_line()
                _, tst.blur_k = imgui.slider_int("Blur##tstp", tst.blur_k, 0, 7)
                imgui.pop_item_width()
                _, tst.h_flip = imgui.checkbox("H-Flip##tstp", tst.h_flip)
                imgui.same_line()
                if imgui.button("Reset Perturb##tstp"):
                    tst.noise_sigma = 0.0
                    tst.brightness_delta = 0.0
                    tst.blur_k = 0
                    tst.rot_deg = 0.0
                    tst.h_flip = False
            else:
                imgui.text_disabled("Select a sample in Dataset Grid or click 'Pick Random Sample'.")
            imgui.end_tab_item()

        if imgui.begin_tab_item("Dataset Eval & Errors")[0]:
            eval_running = state._tasks.is_running("onnx_eval")
            btn_lbl = "Evaluating dataset..." if eval_running else f"Run Full Dataset Test ({len(state.samples)})##tst"
            if imgui.button(btn_lbl, (-1, 28.0)) and state.samples and not eval_running:
                net_ref = tst._net
                samples_snap = list(state.samples)
                classes_snap = list(tst.classes)
                in_sz = int(tst.input_size)
                cth = float(tst.conf_thresh)
                tst.status_msg = f"Evaluating {len(samples_snap)} samples..."

                def _on_eval_done(ev: dict[str, Any]) -> None:
                    tst.batch_acc = ev["accuracy"]
                    tst.batch_ms = ev["avg_ms"]
                    tst.batch_total = ev["total"]
                    tst.low_conf_count = ev["low_conf_count"]
                    tst.batch_errors = ev["errors"]
                    tst.cm_labels = ev["cm_labels"]
                    tst.cm_matrix = ev["cm_matrix"]
                    tst.per_class_rows = ev["per_class"]
                    tst.sample_results = ev["sample_results"]
                    state._tex_dirty = True
                    tst.status_msg = f"Evaluated {ev['total']} samples ({ev['accuracy'] * 100:.1f}%)"

                def _on_eval_err(exc: Exception) -> None:
                    tst.status_msg = f"Eval err: {exc}"

                state._tasks.submit(
                    "onnx_eval",
                    lambda: evaluate_onnx_detailed(net_ref, samples_snap, classes_snap, in_sz, conf_thresh=cth),
                    on_done=_on_eval_done,
                    on_error=_on_eval_err,
                )

            if tst.batch_acc is not None:
                n_ok = tst.batch_total - len(tst.batch_errors)
                acc_col = (0.18, 0.82, 0.42, 1.0) if tst.batch_acc >= 0.9 else (0.95, 0.72, 0.20, 1.0)
                imgui.text_colored(
                    acc_col,
                    f"Acc: {n_ok}/{tst.batch_total} ({tst.batch_acc * 100:.1f}%) | {tst.batch_ms:.2f} ms/ROI | LowConf: {tst.low_conf_count}",
                )
                if tst.batch_errors:
                    imgui.text(f"Misclassified ({len(tst.batch_errors)}) - click to inspect:")
                    if imgui.begin_child("##TstErrList", (0.0, 180.0), imgui.ChildFlags_.borders):
                        for err_idx, true_l, pred_l, conf in tst.batch_errors[:300]:
                            if imgui.selectable(f"#{err_idx}: {true_l} -> {pred_l} ({conf * 100:.0f}%)", state.selected_sample_idx == err_idx)[0]:
                                state.selected_sample_idx = err_idx
                                state.relabel_text = true_l
                    imgui.end_child()
                else:
                    imgui.text_colored((0.18, 0.82, 0.42, 1.0), "Zero misclassifications!")
            imgui.end_tab_item()

        if imgui.begin_tab_item("Confusion Matrix & F1")[0]:
            if tst.cm_labels and tst.cm_matrix:
                _draw_confusion_matrix(tst.cm_matrix, tst.cm_labels, table_id="##TstCMTable", stretch=True)
                imgui.separator()
                _draw_per_class_f1_table(tst.per_class_rows, table_id="##TstF1Table")
            else:
                imgui.text_disabled("Run 'Dataset Eval & Errors -> Run Full Dataset Test' first.")
            imgui.end_tab_item()

        imgui.end_tab_bar()
