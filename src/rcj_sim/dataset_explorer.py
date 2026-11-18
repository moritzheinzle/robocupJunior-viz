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
    evaluate_onnx_on_samples,
    load_onnx_classifier,
    predict_onnx_sample,
    start_cnn_training,
)
from .dataset_exporter import generate_grayscale_fakes_into_dataset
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
    batch_errors: list[tuple[int, str, str, float]] = field(default_factory=list)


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
    fake_gen_count: int = 300
    fake_gen_size_idx: int = 0
    fake_gen_seed: int = 12345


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
    if state.filter_class_idx <= 0:
        return state.samples
    classes = list(state.class_counts.keys())
    if state.filter_class_idx - 1 >= len(classes):
        return state.samples
    target = classes[state.filter_class_idx - 1]
    return [s for s in state.samples if s.label == target]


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
    page_key = (state.filter_class_idx, state.page, len(vis))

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
    else:
        state.preview_glo = 0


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

        imgui.text_disabled(state.status_msg)
        if imgui.collapsing_header("Generate Direct Grayscale Fakes (unknown)##dsfg"):
            imgui.push_item_width(90.0)
            _, state.fake_gen_count = imgui.input_int("Count##dsfg", state.fake_gen_count)
            state.fake_gen_count = max(1, min(10000, state.fake_gen_count))
            imgui.same_line()
            _, state.fake_gen_size_idx = imgui.combo("Size##dsfg", state.fake_gen_size_idx, ["32x32", "64x64"])
            imgui.same_line()
            _, state.fake_gen_seed = imgui.input_int("Seed##dsfg", state.fake_gen_seed)
            imgui.pop_item_width()
            imgui.same_line()
            if imgui.button("+ Generate Fakes##dsfg"):
                ds_p = Path(state.dataset_dir.strip())
                if not ds_p.is_absolute():
                    ds_p = root_dir / ds_p
                sz = 32 if state.fake_gen_size_idx == 0 else 64
                res = generate_grayscale_fakes_into_dataset(
                    ds_p, count=state.fake_gen_count, size=sz, seed=state.fake_gen_seed, label="unknown"
                )
                state.train_state.dataset_dir = state.dataset_dir
                load_dataset(state, root_dir)
                state.status_msg = f"Added {res['added']} {sz}x{sz} grayscale fakes -> {res['total']} total"
        imgui.separator()

        start = state.page * state.page_size
        page_items = vis[start : start + state.page_size]
        cols = 8
        if page_items and imgui.begin_table("##DsThumbGrid", cols, imgui.TableFlags_.sizing_stretch_same):
            for i, s in enumerate(page_items):
                if i % cols == 0:
                    imgui.table_next_row()
                imgui.table_set_column_index(i % cols)
                is_sel = state.selected_sample_idx == s.idx
                if is_sel:
                    imgui.push_style_color(imgui.Col_.button, (0.01, 0.52, 0.78, 1.0))
                if i < len(state.thumb_glos):
                    if imgui.image_button(f"##ds_thumb_{i}", imgui.ImTextureRef(state.thumb_glos[i]), (56.0, 56.0), uv0=(0, 1), uv1=(1, 0)):
                        state.selected_sample_idx = s.idx
                        state.relabel_text = s.label
                if is_sel:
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
                imgui.image(imgui.ImTextureRef(state.preview_glo), (192.0, 192.0), uv0=(0, 1), uv1=(1, 0))
            imgui.separator()
            for k, v in sel.meta.items():
                imgui.text(f"{k}: {v}")
            imgui.separator()
            imgui.push_item_width(160.0)
            _, state.relabel_text = imgui.input_text("Label##relbl", state.relabel_text)
            imgui.pop_item_width()
            imgui.same_line()
            if imgui.button("Relabel"):
                relabel_selected_sample(state, root_dir, state.relabel_text)
            imgui.spacing()
            imgui.push_style_color(imgui.Col_.button, (0.72, 0.20, 0.20, 1.0))
            if imgui.button("Delete Sample", (-1, 28.0)):
                delete_selected_sample(state, root_dir)
            imgui.pop_style_color()
        else:
            imgui.text_disabled("Select a sample thumbnail to inspect.")

        if state.class_counts:
            imgui.separator()
            imgui.text("Class Distribution:")
            for c, cnt in state.class_counts.items():
                imgui.text_disabled(f"  {c}: {cnt}")
    imgui.end()

    # ---- WINDOW 3: Train CM5 Tiny-CNN & ONNX Benchmark ----
    if imgui.begin("Train CNN & Export ONNX"):
        ts = state.train_state
        _, ts.dataset_dir = imgui.input_text("Dataset Dir##tr", ts.dataset_dir)
        _, ts.out_onnx = imgui.input_text("Out ONNX##tr", ts.out_onnx)
        _, ts.input_size_idx = imgui.combo("Input Size##tr", ts.input_size_idx, ["32 x 32 (Fastest CM5)", "64 x 64 (High Detail)"])
        _, ts.epochs = imgui.slider_int("Epochs##tr", ts.epochs, 5, 100)
        _, ts.batch_size = imgui.slider_int("Batch Size##tr", ts.batch_size, 16, 256)
        _, ts.lr = imgui.slider_float("Learn Rate##tr", ts.lr, 1e-4, 5e-3, "%.4f")
        _, ts.augment = imgui.checkbox("Safe Augmentations (H-Flip/Shift/Gain)##tr", ts.augment)

        if ts.training:
            imgui.progress_bar(ts.progress, (-1, 22.0), f"Epoch {ts.epoch}/{ts.epochs} | Loss:{ts.train_loss:.3f} | Val:{ts.val_acc*100:.1f}%")
            if imgui.button("Cancel Training##tr", (-1, 26.0)):
                ts.cancel_requested = True
        else:
            imgui.push_style_color(imgui.Col_.button, (0.01, 0.52, 0.78, 1.0))
            if imgui.button("Train & Export ONNX", (-1, 32.0)):
                start_cnn_training(ts, root_dir)
            imgui.pop_style_color()

        imgui.text_wrapped(ts.status_msg)
        if ts.bench_summary:
            imgui.text_colored((0.18, 0.78, 0.45, 1.0), ts.bench_summary)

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
        _, tst.onnx_path = imgui.input_text("ONNX Model##tst", tst.onnx_path)
        if imgui.button("Load Model##tst"):
            p_onnx = Path(tst.onnx_path.strip())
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
                tst.status_msg = f"Loaded {p_onnx.name} ({in_sz}x{in_sz}, {len(classes)} classes)"
            except Exception as exc:
                tst._net = None
                tst._loaded_key = None
                tst.status_msg = f"Load err: {exc}"
        imgui.same_line()
        if imgui.button("Use Trained##tst"):
            tst.onnx_path = ts.out_onnx
            p_onnx = Path(tst.onnx_path.strip())
            if not p_onnx.is_absolute():
                p_onnx = root_dir / p_onnx
            if p_onnx.is_file():
                try:
                    net, classes, in_sz = load_onnx_classifier(p_onnx)
                    tst._net = net
                    tst.classes = classes
                    tst.input_size = in_sz
                    tst._loaded_key = (str(p_onnx), p_onnx.stat().st_mtime)
                    tst.last_sample_idx = None
                    tst.batch_acc = None
                    tst.batch_errors.clear()
                    tst.status_msg = f"Loaded {p_onnx.name} ({in_sz}x{in_sz}, {len(classes)} classes)"
                except Exception as exc:
                    tst.status_msg = f"Load err: {exc}"
        imgui.text_wrapped(tst.status_msg)
        imgui.separator()

        if tst._net is not None:
            if state.selected_sample_idx is not None and 0 <= state.selected_sample_idx < len(state.samples):
                sel = state.samples[state.selected_sample_idx]
                if tst.last_sample_idx != sel.idx or tst.last_model_key != tst._loaded_key:
                    pred, conf, probs, dt_ms = predict_onnx_sample(
                        tst._net, sel.image_u8, tst.classes, tst.input_size
                    )
                    tst.last_sample_idx = sel.idx
                    tst.last_model_key = tst._loaded_key
                    tst.last_pred = pred
                    tst.last_conf = conf
                    tst.last_probs = probs
                    tst.last_ms = dt_ms

                match = tst.last_pred == sel.label
                col = (0.18, 0.82, 0.42, 1.0) if match else (0.95, 0.28, 0.25, 1.0)
                imgui.text(f"Selected #{sel.idx} | True: {sel.label}")
                imgui.text_colored(col, f"Pred: {tst.last_pred} ({tst.last_conf * 100:.1f}%)  [{tst.last_ms:.2f} ms]")
                for cname, prob in tst.last_probs:
                    imgui.progress_bar(float(prob), (-1, 16.0), f"{cname}: {prob * 100:.1f}%")
            else:
                imgui.text_disabled("Select a sample in Dataset Grid to test live.")

            imgui.separator()
            if imgui.button(f"Test All Loaded Samples ({len(state.samples)})##tst", (-1, 28.0)) and state.samples:
                acc, avg_ms, errs = evaluate_onnx_on_samples(
                    tst._net, state.samples, tst.classes, tst.input_size
                )
                tst.batch_acc = acc
                tst.batch_ms = avg_ms
                tst.batch_total = len(state.samples)
                tst.batch_errors = errs

            if tst.batch_acc is not None:
                n_ok = tst.batch_total - len(tst.batch_errors)
                acc_col = (0.18, 0.82, 0.42, 1.0) if tst.batch_acc >= 0.9 else (0.95, 0.72, 0.20, 1.0)
                imgui.text_colored(
                    acc_col,
                    f"Dataset Acc: {n_ok}/{tst.batch_total} ({tst.batch_acc * 100:.1f}%) | {tst.batch_ms:.2f} ms/ROI",
                )
                if tst.batch_errors:
                    imgui.text(f"Misclassified ({len(tst.batch_errors)}):")
                    if imgui.begin_child("##TstErrList", (0.0, 140.0), imgui.ChildFlags_.borders):
                        for err_idx, true_l, pred_l, conf in tst.batch_errors[:200]:
                            if imgui.selectable(f"#{err_idx}: {true_l} -> {pred_l} ({conf * 100:.0f}%)", state.selected_sample_idx == err_idx)[0]:
                                state.selected_sample_idx = err_idx
                                state.relabel_text = true_l
                    imgui.end_child()
                else:
                    imgui.text_colored((0.18, 0.82, 0.42, 1.0), "Zero misclassifications!")
    imgui.end()
