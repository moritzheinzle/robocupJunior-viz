"""Dataset Explorer tab & Sample Inspector for exported 32x32 datasets."""

from __future__ import annotations
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import cv2
from imgui_bundle import imgui
import moderngl
import numpy as np

from .cnn_trainer import (
    TrainState,
    deploy_onnx_to_cm5,
    evaluate_onnx_detailed,
    load_onnx_classifier,
    perturb_image_for_test,
    predict_onnx_sample,
    start_cnn_training,
)
from .file_browser import FileBrowserState, draw_file_browser_modal, open_file_browser
from .vision_pipeline import upload_bgr_to_gl_texture


@dataclass
class DatasetSample:
    idx: int
    rel_file: str
    label: str
    image_u8: np.ndarray  # (32, 32) uint8
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class CnnTesterState:
    onnx_path: str = "models/smiley_32x32.onnx"
    classes: list[str] = field(default_factory=list)
    input_size: int = 32
    _net: Any = None
    _loaded_key: tuple[str, float] | None = None
    status_msg: str = "Click 'Load Model' to test an .onnx classifier."
    last_sample_idx: int | None = None
    last_model_key: tuple[str, float] | None = None
    last_pred: str = ""
    last_conf: float = 0.0
    last_probs: list[tuple[str, float]] = field(default_factory=list)
    last_ms: float = 0.0
    batch_acc: float | None = None
    batch_ms: float = 0.0
    batch_total: int = 0
    low_conf_count: int = 0
    batch_errors: list[tuple[int, str, str, float]] = field(default_factory=list)
    cm_labels: list[str] = field(default_factory=list)
    cm_matrix: list[list[int]] = field(default_factory=list)
    per_class_rows: list[dict[str, Any]] = field(default_factory=list)
    sample_results: dict[int, tuple[str, float, bool]] = field(default_factory=dict)
    conf_thresh: float = 0.55
    test_filter_idx: int = 0  # 0=All, 1=Misclassified, 2=Low Conf, 3=Correct
    noise_sigma: float = 0.0
    brightness_delta: float = 0.0
    blur_k: int = 0
    rot_deg: float = 0.0
    h_flip: bool = False
    last_perturb_key: tuple[float, float, int, float, bool] = (0.0, 0.0, 0, 0.0, False)
    test_preview_glo: int = 0
    _test_preview_tex: moderngl.Texture | None = None
    _last_perturbed_u8: np.ndarray | None = None


@dataclass
class DatasetExplorerState:
    dataset_dir: str = "datasets/smiley_32x32"
    samples: list[DatasetSample] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)
    filter_class_idx: int = 0
    page: int = 0
    page_size: int = 48
    selected_sample_idx: int | None = None
    relabel_text: str = ""
    status_msg: str = "Click 'Load Dataset' to inspect an exported 32x32 dataset."
    thumb_glos: list[int] = field(default_factory=list)
    preview_glo: int = 0
    _gl_textures: list[moderngl.Texture] = field(default_factory=list)
    _preview_tex: moderngl.Texture | None = None
    _tex_dirty: bool = True
    _last_page_key: tuple[int, int, int] | None = None
    train_state: TrainState = field(default_factory=TrainState)
    tester: CnnTesterState = field(default_factory=CnnTesterState)
    file_browser: FileBrowserState = field(default_factory=FileBrowserState)


def _recompute_counts(state: DatasetExplorerState) -> None:
    counts: dict[str, int] = {}
    for s in state.samples:
        counts[s.label] = counts.get(s.label, 0) + 1
    state.class_counts = dict(sorted(counts.items()))


def load_dataset(state: DatasetExplorerState, root_dir: Path) -> None:
    """Load 32x32 samples from metadata.jsonl + PNGs (or fallback to dataset.npz)."""
    ds_path = Path(state.dataset_dir.strip())
    if not ds_path.is_absolute():
        ds_path = root_dir / ds_path
    state.samples.clear()
    state.class_counts.clear()
    state.filter_class_idx = 0
    state.page = 0
    state.selected_sample_idx = None
    state._tex_dirty = True

    if not ds_path.exists():
        state.status_msg = f"Not found: {ds_path}"
        return

    meta_file = ds_path / "metadata.jsonl"
    npz_file = ds_path / "dataset.npz"

    if meta_file.exists():
        lines = [ln for ln in meta_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            m = json.loads(ln)
            img_p = ds_path / m["file"]
            img = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (32, 32):
                img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
            state.samples.append(DatasetSample(idx=i, rel_file=m["file"], label=m["label"], image_u8=img, meta=m))
    elif npz_file.exists():
        npz = np.load(npz_file)
        imgs = npz["images"]
        lbls = npz["labels"]
        for i in range(len(imgs)):
            lbl = str(lbls[i])
            state.samples.append(DatasetSample(idx=i, rel_file=f"npz#{i}", label=lbl, image_u8=imgs[i], meta={"label": lbl}))
    else:
        state.status_msg = f"No metadata.jsonl or dataset.npz in {ds_path}"
        return

    _recompute_counts(state)
    if state.samples:
        state.selected_sample_idx = 0
        state.relabel_text = state.samples[0].label
    state.status_msg = f"Loaded {len(state.samples)} samples ({len(state.class_counts)} classes)"


def filtered_samples(state: DatasetExplorerState) -> list[DatasetSample]:
    items = state.samples
    if state.filter_class_idx > 0:
        classes = list(state.class_counts.keys())
        if state.filter_class_idx - 1 < len(classes):
            target = classes[state.filter_class_idx - 1]
            items = [s for s in items if s.label == target]
    tf = state.tester.test_filter_idx
    sr = state.tester.sample_results
    if tf > 0 and sr:
        cth = state.tester.conf_thresh
        if tf == 1:
            items = [s for s in items if s.idx in sr and not sr[s.idx][2]]
        elif tf == 2:
            items = [s for s in items if s.idx in sr and sr[s.idx][1] < cth]
        elif tf == 3:
            items = [s for s in items if s.idx in sr and sr[s.idx][2]]
    return items


def _persist_dataset(state: DatasetExplorerState, ds_path: Path) -> None:
    if not ds_path.exists():
        return
    meta_lines = []
    images = []
    labels = []
    for i, s in enumerate(state.samples):
        s.idx = i
        s.meta["file"] = s.rel_file
        s.meta["label"] = s.label
        meta_lines.append(json.dumps(s.meta))
        images.append(s.image_u8)
        labels.append(s.label)
    (ds_path / "metadata.jsonl").write_text("\n".join(meta_lines) + ("\n" if meta_lines else ""), encoding="utf-8")
    if images:
        np.savez_compressed(ds_path / "dataset.npz", images=np.stack(images, axis=0), labels=np.array(labels))


def relabel_selected_sample(state: DatasetExplorerState, root_dir: Path, new_label: str) -> None:
    new_lbl = new_label.strip()
    if state.selected_sample_idx is None or not new_lbl:
        return
    if not (0 <= state.selected_sample_idx < len(state.samples)):
        return
    ds_path = Path(state.dataset_dir.strip())
    if not ds_path.is_absolute():
        ds_path = root_dir / ds_path
    s = state.samples[state.selected_sample_idx]
    old_p = ds_path / s.rel_file
    new_rel = f"{new_lbl}/{Path(s.rel_file).name}"
    new_p = ds_path / new_rel
    if old_p.exists() and old_p != new_p:
        new_p.parent.mkdir(parents=True, exist_ok=True)
        old_p.replace(new_p)
        s.rel_file = new_rel
    s.label = new_lbl
    _recompute_counts(state)
    _persist_dataset(state, ds_path)
    state._tex_dirty = True
    state.status_msg = f"Relabeled sample #{s.idx} -> {new_lbl}"


def delete_selected_sample(state: DatasetExplorerState, root_dir: Path) -> None:
    if state.selected_sample_idx is None or not (0 <= state.selected_sample_idx < len(state.samples)):
        return
    ds_path = Path(state.dataset_dir.strip())
    if not ds_path.is_absolute():
        ds_path = root_dir / ds_path
    s = state.samples.pop(state.selected_sample_idx)
    img_p = ds_path / s.rel_file
    if img_p.exists():
        img_p.unlink()
    _recompute_counts(state)
    _persist_dataset(state, ds_path)
    if state.samples:
        state.selected_sample_idx = min(state.selected_sample_idx, len(state.samples) - 1)
        state.relabel_text = state.samples[state.selected_sample_idx].label
    else:
        state.selected_sample_idx = None
        state.relabel_text = ""
    state._tex_dirty = True
    state.status_msg = f"Deleted sample ({len(state.samples)} remaining)"


def sync_dataset_textures(ctx: moderngl.Context, state: DatasetExplorerState) -> None:
    """Upload visible page 32x32 thumbnails + selected preview into NEAREST-filtered GL textures."""
    vis = filtered_samples(state)
    start = state.page * state.page_size
    page_items = vis[start : start + state.page_size]
    page_key = (state.filter_class_idx, state.tester.test_filter_idx, state.page, len(vis))

    if state._tex_dirty or state._last_page_key != page_key:
        state._last_page_key = page_key
        state._tex_dirty = False
        state.thumb_glos.clear()
        for idx, s in enumerate(page_items):
            cur = state._gl_textures[idx] if idx < len(state._gl_textures) else None
            tex = upload_bgr_to_gl_texture(ctx, cur, s.image_u8)
            if idx < len(state._gl_textures):
                state._gl_textures[idx] = tex
            else:
                state._gl_textures.append(tex)
            state.thumb_glos.append(tex.glo)

    if state.selected_sample_idx is not None and 0 <= state.selected_sample_idx < len(state.samples):
        sel = state.samples[state.selected_sample_idx]
        state._preview_tex = upload_bgr_to_gl_texture(ctx, state._preview_tex, sel.image_u8)
        state.preview_glo = state._preview_tex.glo
        if state.tester._last_perturbed_u8 is not None:
            state.tester._test_preview_tex = upload_bgr_to_gl_texture(
                ctx, state.tester._test_preview_tex, state.tester._last_perturbed_u8
            )
            state.tester.test_preview_glo = state.tester._test_preview_tex.glo
        else:
            state.tester.test_preview_glo = state.preview_glo
    else:
        state.preview_glo = 0
        state.tester.test_preview_glo = 0


def _draw_dual_curve_chart(
    title: str,
    s1: list[float],
    s2: list[float],
    lbl1: str,
    lbl2: str,
    col1: tuple[int, int, int, int],
    col2: tuple[int, int, int, int],
    y_min: float | None = None,
    y_max: float | None = None,
    height: float = 88.0,
) -> None:
    """Draw a compact multi-curve training chart with gridlines and live values."""
    w = max(120.0, imgui.get_content_region_avail().x)
    v1 = f"{s1[-1]:.3f}" if s1 else "-"
    v2 = f"{s2[-1]:.3f}" if s2 else "-"
    imgui.text(f"{title}  ({lbl1}: {v1} | {lbl2}: {v2})")

    p0 = imgui.get_cursor_screen_pos()
    imgui.dummy((w, height))
    dl = imgui.get_window_draw_list()
    p1 = imgui.ImVec2(p0.x + w, p0.y + height)
    dl.add_rect_filled(p0, p1, imgui.IM_COL32(28, 31, 38, 220), 4.0)
    dl.add_rect(p0, p1, imgui.IM_COL32(75, 82, 95, 200), 4.0)

    for g in (0.25, 0.5, 0.75):
        gy = p0.y + height * g
        dl.add_line(imgui.ImVec2(p0.x + 2, gy), imgui.ImVec2(p1.x - 2, gy), imgui.IM_COL32(60, 66, 78, 130), 1.0)

    vals = [v for v in (s1 + s2) if v == v]
    if len(vals) < 1:
        return
    lo = min(vals) if y_min is None else y_min
    hi = max(vals) if y_max is None else y_max
    if hi - lo < 1e-6:
        hi = lo + 1.0

    def _plot(series: list[float], c_rgba: tuple[int, int, int, int]) -> None:
        n = len(series)
        if n == 0:
            return
        u32 = imgui.IM_COL32(*c_rgba)
        if n == 1:
            t = max(0.0, min(1.0, (series[0] - lo) / (hi - lo)))
            cy = p1.y - 4.0 - t * (height - 8.0)
            dl.add_circle_filled(imgui.ImVec2(p0.x + 6.0, cy), 3.0, u32)
            return
        pts = []
        for i, val in enumerate(series):
            x = p0.x + 4.0 + (w - 8.0) * (i / float(max(1, n - 1)))
            t = max(0.0, min(1.0, (val - lo) / (hi - lo)))
            y = p1.y - 4.0 - t * (height - 8.0)
            pts.append(imgui.ImVec2(x, y))
        for i in range(len(pts) - 1):
            dl.add_line(pts[i], pts[i + 1], u32, 2.0)

    _plot(s1, col1)
    _plot(s2, col2)


def _draw_confusion_matrix(cm: list[list[int]], classes: list[str]) -> None:
    if not cm or not classes:
        return
    n = len(classes)
    if imgui.begin_table("##CMTable", n + 1, imgui.TableFlags_.borders | imgui.TableFlags_.sizing_fixed_fit):
        imgui.table_setup_column("True \\ Pred")
        for c in classes:
            imgui.table_setup_column(c[:6])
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


def draw_dataset_explorer_tab(state: DatasetExplorerState, root_dir: Path) -> None:
    """Draw the dockable Dataset Grid and Sample Inspector windows."""
    # ---- WINDOW 1: Dataset Grid ----
    if imgui.begin("Dataset Grid"):
        imgui.push_item_width(240.0)
        _, state.dataset_dir = imgui.input_text("##DsDir", state.dataset_dir)
        imgui.pop_item_width()
        imgui.same_line()
        if imgui.button("Load Dataset"):
            state.train_state.dataset_dir = state.dataset_dir
            load_dataset(state, root_dir)
        imgui.same_line()
        if imgui.button("Browse...##ds"):
            ds_root = root_dir / "datasets"
            ds_root.mkdir(parents=True, exist_ok=True)
            def _on_pick_ds(rel_p: str) -> None:
                state.dataset_dir = rel_p
                state.train_state.dataset_dir = rel_p
                load_dataset(state, root_dir)
            open_file_browser(
                state.file_browser,
                title="Browse Datasets",
                base_dir=ds_root,
                root_dir=root_dir,
                pick_dirs=True,
                on_select=_on_pick_ds,
            )

        classes = list(state.class_counts.keys())
        filter_labels = [f"All ({len(state.samples)})"] + [
            f"{c} ({state.class_counts[c]})" for c in classes
        ]
        state.filter_class_idx = min(state.filter_class_idx, len(filter_labels) - 1)
        imgui.same_line(spacing=12.0)
        imgui.push_item_width(190.0)
        fc, new_f = imgui.combo("Filter##dsf", state.filter_class_idx, filter_labels)
        imgui.pop_item_width()
        if fc:
            state.filter_class_idx = new_f
            state.page = 0

        if state.tester.sample_results:
            imgui.same_line(spacing=8.0)
            imgui.push_item_width(145.0)
            tf_c, new_tf = imgui.combo(
                "Eval##tstf",
                state.tester.test_filter_idx,
                ["All", "Misclassified", "Low Conf", "Correct"],
            )
            imgui.pop_item_width()
            if tf_c:
                state.tester.test_filter_idx = new_tf
                state.page = 0

        vis = filtered_samples(state)
        total_pages = max(1, (len(vis) + state.page_size - 1) // state.page_size)
        state.page = max(0, min(state.page, total_pages - 1))

        imgui.same_line(spacing=12.0)
        if imgui.button("< Prev") and state.page > 0:
            state.page -= 1
        imgui.same_line()
        imgui.text(f"Page {state.page + 1}/{total_pages}")
        imgui.same_line()
        if imgui.button("Next >") and state.page + 1 < total_pages:
            state.page += 1

        imgui.text_disabled(f"{state.status_msg}  |  Showing {len(vis)}/{len(state.samples)}")
        if state.filter_class_idx > 0 or state.tester.test_filter_idx > 0:
            imgui.same_line()
            if imgui.button("Clear Filter##dsf"):
                state.filter_class_idx = 0
                state.tester.test_filter_idx = 0
                state.page = 0
        imgui.separator()

        start = state.page * state.page_size
        page_items = vis[start : start + state.page_size]
        avail_w = imgui.get_content_region_avail().x
        cols = max(4, min(10, int((avail_w - 8.0) // 68.0)))
        if page_items and imgui.begin_table("##DsThumbGrid", cols, imgui.TableFlags_.sizing_stretch_same):
            for i, s in enumerate(page_items):
                if i % cols == 0:
                    imgui.table_next_row()
                imgui.table_set_column_index(i % cols)
                is_sel = state.selected_sample_idx == s.idx
                sr_entry = state.tester.sample_results.get(s.idx)
                if is_sel:
                    imgui.push_style_color(imgui.Col_.button, (0.28, 0.33, 0.40, 1.0))
                elif sr_entry is not None:
                    if not sr_entry[2]:
                        imgui.push_style_color(imgui.Col_.button, (0.76, 0.18, 0.18, 0.85))
                    elif sr_entry[1] < state.tester.conf_thresh:
                        imgui.push_style_color(imgui.Col_.button, (0.82, 0.56, 0.12, 0.85))
                    else:
                        imgui.push_style_color(imgui.Col_.button, (0.14, 0.55, 0.28, 0.65))
                if i < len(state.thumb_glos):
                    if imgui.image_button(f"##ds_thumb_{i}", imgui.ImTextureRef(state.thumb_glos[i]), (56.0, 56.0), uv0=(0, 1), uv1=(1, 0)):
                        state.selected_sample_idx = s.idx
                        state.relabel_text = s.label
                if is_sel or sr_entry is not None:
                    imgui.pop_style_color()
                imgui.text_disabled(s.label[:11])
            imgui.end_table()
        elif not page_items:
            imgui.text_disabled("No samples loaded.")
    imgui.end()

    # ---- WINDOW 2: Sample Inspector ----
    if imgui.begin("Sample Inspector"):
        if state.selected_sample_idx is not None and 0 <= state.selected_sample_idx < len(state.samples):
            sel = state.samples[state.selected_sample_idx]
            imgui.text(f"Sample #{sel.idx}  ({sel.label})")
            if state.preview_glo != 0:
                imgui.image(imgui.ImTextureRef(state.preview_glo), (128.0, 128.0), uv0=(0, 1), uv1=(1, 0))
                imgui.same_line(spacing=12.0)
            imgui.begin_group()
            for k, v in sel.meta.items():
                imgui.text_disabled(f"{k}: {v}")
            imgui.end_group()
            imgui.separator()
            imgui.push_item_width(145.0)
            _, state.relabel_text = imgui.input_text("##relbl", state.relabel_text)
            imgui.pop_item_width()
            imgui.same_line()
            if imgui.button("Relabel"):
                relabel_selected_sample(state, root_dir, state.relabel_text)
            imgui.same_line()
            imgui.push_style_color(imgui.Col_.button, (0.76, 0.20, 0.20, 1.0))
            imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
            if imgui.button("Delete"):
                delete_selected_sample(state, root_dir)
            imgui.pop_style_color(2)
        else:
            imgui.text_disabled("Select a sample thumbnail to inspect.")

        if state.class_counts:
            imgui.separator()
            if imgui.begin_table("##DsClsDist", 2, imgui.TableFlags_.borders | imgui.TableFlags_.row_bg):
                imgui.table_setup_column("Class")
                imgui.table_setup_column("Count")
                imgui.table_headers_row()
                for c, cnt in state.class_counts.items():
                    imgui.table_next_row()
                    imgui.table_set_column_index(0); imgui.text(c)
                    imgui.table_set_column_index(1); imgui.text(str(cnt))
                imgui.end_table()
    imgui.end()

    # ---- WINDOW 3: Train CM5 Tiny-CNN & ONNX Benchmark ----
    if imgui.begin("Train CNN & Export ONNX"):
        ts = state.train_state
        p3_w = (imgui.get_content_region_avail().x - 16.0) / 3.0
        if imgui.button("64x64 ResNet##trp", (p3_w, 22.0)):
            ts.input_size_idx, ts.arch_idx, ts.preprocess_idx = 1, 1, 0
            ts.epochs, ts.lr, ts.out_onnx = 25, 1.5e-3, "models/resnet_64x64_gray.onnx"
        imgui.same_line()
        if imgui.button("64x64 Otsu##trp", (p3_w, 22.0)):
            ts.input_size_idx, ts.arch_idx, ts.preprocess_idx = 1, 1, 1
            ts.epochs, ts.lr, ts.out_onnx = 25, 1.5e-3, "models/resnet_64x64_otsu.onnx"
        imgui.same_line()
        if imgui.button("32x32 Tiny##trp", (p3_w, 22.0)):
            ts.input_size_idx, ts.arch_idx, ts.preprocess_idx = 0, 0, 0
            ts.epochs, ts.lr, ts.out_onnx = 25, 1.5e-3, "models/smiley_32x32.onnx"

        _, ts.dataset_dir = imgui.input_text("Dataset Dir##tr", ts.dataset_dir)
        _, ts.out_onnx = imgui.input_text("Out ONNX##tr", ts.out_onnx)
        if imgui.button("Auto-Name ONNX##tr"):
            arch_s = "resnet" if ts.arch_idx == 1 else "tiny"
            prep_s = "otsu" if ts.preprocess_idx == 1 else "gray"
            ts.out_onnx = f"models/{arch_s}_{ts.input_size}x{ts.input_size}_{prep_s}.onnx"
        imgui.same_line()
        if imgui.button("Load in Tester##tr"):
            state.tester.onnx_path = ts.out_onnx
            state.tester._loaded_key = None

        _, ts.input_size_idx = imgui.combo("Input Size##tr", ts.input_size_idx, ["32 x 32 (Fastest CM5)", "64 x 64 (High Detail)"])
        _, ts.arch_idx = imgui.combo("Architecture##tr", ts.arch_idx, ["TinySmileyCNN (Fastest)", "ResNetTinyCNN (Residual, Best)"])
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

        if ts.training:
            imgui.progress_bar(
                ts.progress,
                (-1, 22.0),
                f"Ep {ts.epoch}/{ts.epochs} | Loss:{ts.train_loss:.3f} | Val:{ts.val_acc*100:.1f}% | ETA:{ts.eta_s:.0f}s",
            )
            if imgui.button("Cancel Training##tr", (-1, 26.0)):
                ts.cancel_requested = True
        else:
            imgui.push_style_color(imgui.Col_.button, (0.14, 0.58, 0.34, 1.0))
            imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
            if imgui.button("Train & Export ONNX", (-1, 32.0)):
                start_cnn_training(ts, root_dir)
            imgui.pop_style_color(2)

        imgui.text_wrapped(ts.status_msg)
        if ts.param_count > 0:
            imgui.text_disabled(
                f"Params: {ts.param_count / 1000.0:.1f}K | Best Val: {ts.best_val_acc*100:.1f}% | "
                f"Time: {ts.elapsed_s:.1f}s" + (f" | ONNX: {ts.onnx_size_kb:.1f} KB" if ts.onnx_size_kb > 0 else "")
            )
        if ts.bench_summary:
            imgui.text_colored((0.18, 0.78, 0.45, 1.0), ts.bench_summary)

        if ts.train_acc_hist or ts.train_loss_hist:
            imgui.separator()
            _draw_dual_curve_chart(
                "Accuracy",
                ts.train_acc_hist,
                ts.val_acc_hist,
                "Train",
                "Val",
                (70, 200, 255, 255),
                (70, 235, 130, 255),
                y_min=0.0,
                y_max=1.0,
            )
            _draw_dual_curve_chart(
                "Loss",
                ts.train_loss_hist,
                ts.val_loss_hist,
                "Train",
                "Val",
                (255, 175, 65, 255),
                (245, 85, 95, 255),
                y_min=0.0,
            )

        if ts.per_class_rows and imgui.begin_table("##BenchTable", 5, imgui.TableFlags_.borders | imgui.TableFlags_.row_bg):
            for col_name in ("Class", "Prec", "Rec", "F1", "N"):
                imgui.table_setup_column(col_name)
            imgui.table_headers_row()
            for r in ts.per_class_rows:
                imgui.table_next_row()
                imgui.table_set_column_index(0); imgui.text(r["class"])
                imgui.table_set_column_index(1); imgui.text(f"{r['precision']*100:.1f}%")
                imgui.table_set_column_index(2); imgui.text(f"{r['recall']*100:.1f}%")
                imgui.table_set_column_index(3); imgui.text(f"{r['f1']*100:.1f}%")
                imgui.table_set_column_index(4); imgui.text(str(r["support"]))
            imgui.end_table()

        if ts.confusion_matrix and imgui.collapsing_header("Confusion Matrix##tr", imgui.TreeNodeFlags_.default_open):
            _draw_confusion_matrix(ts.confusion_matrix, ts.confusion_classes)

        imgui.separator()
        imgui.text("Deploy to CM5 (robobert)")
        _, ts.cm5_host = imgui.input_text("Host##trcm5", ts.cm5_host)
        _, ts.cm5_dir = imgui.input_text("Remote Dir##trcm5", ts.cm5_dir)
        if imgui.button("Deploy .onnx to CM5", (-1, 28.0)):
            deploy_onnx_to_cm5(ts, root_dir)
    imgui.end()

    # ---- WINDOW 4: CNN Tester (ONNX) ----
    if imgui.begin("CNN Tester (ONNX)"):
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
                    import random as _rnd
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
                if imgui.button(f"Run Full Dataset Test ({len(state.samples)})##tst", (-1, 28.0)) and state.samples:
                    ev = evaluate_onnx_detailed(
                        tst._net, state.samples, tst.classes, tst.input_size, conf_thresh=tst.conf_thresh
                    )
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
                    n_cm = len(tst.cm_labels)
                    if imgui.begin_table("##CMTable", n_cm + 1, imgui.TableFlags_.borders | imgui.TableFlags_.sizing_stretch_same):
                        imgui.table_setup_column("True \\ Pred")
                        for cl in tst.cm_labels:
                            imgui.table_setup_column(cl[:9])
                        imgui.table_headers_row()
                        for r_i, r_lbl in enumerate(tst.cm_labels):
                            imgui.table_next_row()
                            imgui.table_set_column_index(0)
                            imgui.text_disabled(r_lbl[:9])
                            for c_i in range(n_cm):
                                imgui.table_set_column_index(c_i + 1)
                                val = tst.cm_matrix[r_i][c_i]
                                if r_i == c_i and val > 0:
                                    imgui.text_colored((0.18, 0.85, 0.42, 1.0), str(val))
                                elif r_i != c_i and val > 0:
                                    imgui.text_colored((0.95, 0.30, 0.25, 1.0), str(val))
                                else:
                                    imgui.text_disabled("0")
                        imgui.end_table()

                    imgui.separator()
                    if tst.per_class_rows and imgui.begin_table("##TstF1Table", 5, imgui.TableFlags_.borders | imgui.TableFlags_.row_bg):
                        for col_name in ("Class", "Prec", "Rec", "F1", "N"):
                            imgui.table_setup_column(col_name)
                        imgui.table_headers_row()
                        for r in tst.per_class_rows:
                            imgui.table_next_row()
                            imgui.table_set_column_index(0); imgui.text(r["class"])
                            imgui.table_set_column_index(1); imgui.text(f"{r['precision']*100:.1f}%")
                            imgui.table_set_column_index(2); imgui.text(f"{r['recall']*100:.1f}%")
                            imgui.table_set_column_index(3); imgui.text(f"{r['f1']*100:.1f}%")
                            imgui.table_set_column_index(4); imgui.text(str(r["support"]))
                        imgui.end_table()
                else:
                    imgui.text_disabled("Run 'Dataset Eval & Errors -> Run Full Dataset Test' first.")
                imgui.end_tab_item()

            imgui.end_tab_bar()
    imgui.end()
    draw_file_browser_modal(state.file_browser)
