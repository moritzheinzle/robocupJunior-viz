"""Dataset Explorer state, cached filtering, async loading/persistence, GL textures & Studio tabs."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import cv2
from imgui_bundle import imgui
import moderngl
import numpy as np

from ...dataset.cnn_trainer import TrainState
from ...vision_pipeline import upload_bgr_to_gl_texture
from ..tasks import BackgroundTaskManager
from .file_browser import FileBrowserState, draw_file_browser_modal, open_file_browser


@dataclass
class DatasetSample:
    idx: int
    rel_file: str
    label: str
    image_u8: np.ndarray  # (32, 32) or (64, 64) uint8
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
    _last_page_key: tuple[int, int, int, int] | None = None
    _last_preview_key: tuple[int, str, int] | None = None
    _last_test_prev_key: tuple[int, tuple[int, ...]] | None = None
    _samples_version: int = 0
    _filter_cache_key: tuple[Any, ...] | None = None
    _filter_cache_items: list[DatasetSample] = field(default_factory=list, repr=False)
    _tasks: BackgroundTaskManager = field(default_factory=BackgroundTaskManager, repr=False)
    train_state: TrainState = field(default_factory=TrainState)
    tester: CnnTesterState = field(default_factory=CnnTesterState)
    file_browser: FileBrowserState = field(default_factory=FileBrowserState)


def _recompute_counts(state: DatasetExplorerState) -> None:
    counts: dict[str, int] = {}
    for s in state.samples:
        counts[s.label] = counts.get(s.label, 0) + 1
    state.class_counts = dict(sorted(counts.items()))


def _read_dataset_from_disk(ds_path: Path) -> tuple[list[DatasetSample], dict[str, int], str]:
    """Pure I/O worker: read samples from metadata.jsonl + PNGs or dataset.npz."""
    if not ds_path.exists():
        return [], {}, f"Not found: {ds_path}"

    samples: list[DatasetSample] = []
    meta_file = ds_path / "metadata.jsonl"
    npz_file = ds_path / "dataset.npz"

    if meta_file.exists():
        lines = [ln for ln in meta_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ln in lines:
            m = json.loads(ln)
            img = cv2.imread(str(ds_path / m["file"]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            samples.append(DatasetSample(idx=len(samples), rel_file=m["file"], label=m["label"], image_u8=img, meta=m))
    elif npz_file.exists():
        with np.load(npz_file) as npz:
            imgs = npz["images"]
            lbls = npz["labels"]
            for i in range(len(imgs)):
                lbl = str(lbls[i])
                samples.append(DatasetSample(idx=i, rel_file=f"npz#{i}", label=lbl, image_u8=imgs[i], meta={"label": lbl}))
    else:
        return [], {}, f"No metadata.jsonl or dataset.npz in {ds_path}"

    counts: dict[str, int] = {}
    for s in samples:
        counts[s.label] = counts.get(s.label, 0) + 1
    sorted_counts = dict(sorted(counts.items()))
    msg = f"Loaded {len(samples)} samples ({len(sorted_counts)} classes)"
    return samples, sorted_counts, msg


def _apply_loaded_dataset(
    state: DatasetExplorerState,
    samples: list[DatasetSample],
    class_counts: dict[str, int],
    status_msg: str,
) -> None:
    state.samples = samples
    state.class_counts = class_counts
    state.filter_class_idx = 0
    state.page = 0
    state._samples_version += 1
    state._filter_cache_key = None
    state._tex_dirty = True
    state.tester.sample_results.clear()
    state.tester.batch_errors.clear()
    state.tester.batch_acc = None
    if samples:
        state.selected_sample_idx = 0
        state.relabel_text = samples[0].label
    else:
        state.selected_sample_idx = None
        state.relabel_text = ""
    state.status_msg = status_msg


def load_dataset(state: DatasetExplorerState, root_dir: Path) -> None:
    """Synchronously load 32x32/64x64 samples from metadata.jsonl + PNGs (or fallback to dataset.npz)."""
    ds_path = Path(state.dataset_dir.strip())
    if not ds_path.is_absolute():
        ds_path = root_dir / ds_path
    samples, counts, msg = _read_dataset_from_disk(ds_path)
    _apply_loaded_dataset(state, samples, counts, msg)


def load_dataset_async(state: DatasetExplorerState, root_dir: Path) -> bool:
    """Load dataset on a background thread so the ImGui frame never stalls."""
    ds_path = Path(state.dataset_dir.strip())
    if not ds_path.is_absolute():
        ds_path = root_dir / ds_path
    state.status_msg = f"Loading {ds_path.name}..."

    def _on_done(res: tuple[list[DatasetSample], dict[str, int], str]) -> None:
        samples, counts, msg = res
        _apply_loaded_dataset(state, samples, counts, msg)

    def _on_err(exc: Exception) -> None:
        state.status_msg = f"Load err: {exc}"

    return state._tasks.submit(
        "load_dataset",
        lambda p=ds_path: _read_dataset_from_disk(p),
        on_done=_on_done,
        on_error=_on_err,
    )


def filtered_samples(state: DatasetExplorerState) -> list[DatasetSample]:
    """Return filtered samples, cached per filter/samples-version key to avoid redundant per-frame scans."""
    sr = state.tester.sample_results
    cache_key = (
        state._samples_version,
        len(state.samples),
        state.filter_class_idx,
        state.tester.test_filter_idx,
        state.tester.conf_thresh,
        id(sr),
        len(sr),
    )
    if state._filter_cache_key == cache_key:
        return state._filter_cache_items

    items = state.samples
    if state.filter_class_idx > 0:
        classes = list(state.class_counts.keys())
        if state.filter_class_idx - 1 < len(classes):
            target = classes[state.filter_class_idx - 1]
            items = [s for s in items if s.label == target]
    tf = state.tester.test_filter_idx
    if tf > 0 and sr:
        cth = state.tester.conf_thresh
        if tf == 1:
            items = [s for s in items if s.idx in sr and not sr[s.idx][2]]
        elif tf == 2:
            items = [s for s in items if s.idx in sr and sr[s.idx][1] < cth]
        elif tf == 3:
            items = [s for s in items if s.idx in sr and sr[s.idx][2]]

    state._filter_cache_key = cache_key
    state._filter_cache_items = items
    return items


def _prepare_persist_payload(state: DatasetExplorerState) -> tuple[list[str], list[np.ndarray], list[str]]:
    meta_lines: list[str] = []
    images: list[np.ndarray] = []
    labels: list[str] = []
    for i, s in enumerate(state.samples):
        s.idx = i
        s.meta["file"] = s.rel_file
        s.meta["label"] = s.label
        meta_lines.append(json.dumps(s.meta))
        images.append(s.image_u8)
        labels.append(s.label)
    return meta_lines, images, labels


def _write_persist_payload(ds_path: Path, meta_lines: list[str], images: list[np.ndarray], labels: list[str]) -> None:
    if not ds_path.exists():
        return
    (ds_path / "metadata.jsonl").write_text("\n".join(meta_lines) + ("\n" if meta_lines else ""), encoding="utf-8")
    if images:
        np.savez_compressed(ds_path / "dataset.npz", images=np.stack(images, axis=0), labels=np.array(labels))
    else:
        (ds_path / "dataset.npz").unlink(missing_ok=True)


def _persist_dataset(state: DatasetExplorerState, ds_path: Path) -> None:
    """Synchronously persist metadata.jsonl and dataset.npz."""
    if not ds_path.exists():
        return
    meta_lines, images, labels = _prepare_persist_payload(state)
    _write_persist_payload(ds_path, meta_lines, images, labels)


def _persist_dataset_async(state: DatasetExplorerState, ds_path: Path) -> None:
    """Snapshot metadata/images on UI thread and compress dataset.npz on a background thread."""
    if not ds_path.exists():
        return
    meta_lines, images, labels = _prepare_persist_payload(state)
    state._tasks.submit(
        "persist_dataset",
        lambda: _write_persist_payload(ds_path, meta_lines, images, labels),
        on_error=lambda exc: setattr(state, "status_msg", f"Save err: {exc}"),
    )


def relabel_selected_sample(
    state: DatasetExplorerState,
    root_dir: Path,
    new_label: str,
    *,
    async_persist: bool = False,
) -> None:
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
    state._samples_version += 1
    state._filter_cache_key = None
    if async_persist:
        _persist_dataset_async(state, ds_path)
    else:
        _persist_dataset(state, ds_path)
    state._tex_dirty = True
    state.status_msg = f"Relabeled sample #{s.idx} -> {new_lbl}"


def delete_selected_sample(
    state: DatasetExplorerState,
    root_dir: Path,
    *,
    async_persist: bool = False,
) -> None:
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
    state._samples_version += 1
    state._filter_cache_key = None
    if async_persist:
        _persist_dataset_async(state, ds_path)
    else:
        _persist_dataset(state, ds_path)
    state.tester.sample_results.clear()
    state.tester.batch_errors.clear()
    if state.samples:
        state.selected_sample_idx = min(state.selected_sample_idx, len(state.samples) - 1)
        state.relabel_text = state.samples[state.selected_sample_idx].label
    else:
        state.selected_sample_idx = None
        state.relabel_text = ""
    state._tex_dirty = True
    state.status_msg = f"Deleted sample ({len(state.samples)} remaining)"


def sync_dataset_textures(ctx: moderngl.Context, state: DatasetExplorerState) -> None:
    """Upload visible page thumbnails + selected preview into NEAREST-filtered GL textures."""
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
        prev_key = (sel.idx, sel.label, id(sel.image_u8))
        if state._last_preview_key != prev_key or state._preview_tex is None:
            state._last_preview_key = prev_key
            state._preview_tex = upload_bgr_to_gl_texture(ctx, state._preview_tex, sel.image_u8)
        state.preview_glo = state._preview_tex.glo
        pert_u8 = state.tester._last_perturbed_u8
        if pert_u8 is not None:
            pert_key = (id(pert_u8), pert_u8.shape)
            if state._last_test_prev_key != pert_key or state.tester._test_preview_tex is None:
                state._last_test_prev_key = pert_key
                state.tester._test_preview_tex = upload_bgr_to_gl_texture(
                    ctx, state.tester._test_preview_tex, pert_u8
                )
            state.tester.test_preview_glo = state.tester._test_preview_tex.glo
        else:
            state.tester.test_preview_glo = state.preview_glo
    else:
        state.preview_glo = 0
        state.tester.test_preview_glo = 0


def draw_dataset_grid_panel(state: DatasetExplorerState, root_dir: Path) -> None:
    """Render the Dataset Grid panel (inside any window or child)."""
    state._tasks.poll_completed()

    imgui.push_item_width(240.0)
    _, state.dataset_dir = imgui.input_text("##DsDir", state.dataset_dir)
    imgui.pop_item_width()
    imgui.same_line()
    loading = state._tasks.is_running("load_dataset")
    if imgui.button("Loading..." if loading else "Load Dataset") and not loading:
        state.train_state.dataset_dir = state.dataset_dir
        load_dataset_async(state, root_dir)
    imgui.same_line()
    if imgui.button("Browse...##ds"):
        ds_root = root_dir / "datasets"
        ds_root.mkdir(parents=True, exist_ok=True)

        def _on_pick_ds(rel_p: str) -> None:
            state.dataset_dir = rel_p
            state.train_state.dataset_dir = rel_p
            load_dataset_async(state, root_dir)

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


def draw_sample_inspector_panel(state: DatasetExplorerState, root_dir: Path) -> None:
    """Render the Sample Inspector & Class Distribution panel."""
    state._tasks.poll_completed()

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
            relabel_selected_sample(state, root_dir, state.relabel_text, async_persist=True)
        imgui.same_line()
        imgui.push_style_color(imgui.Col_.button, (0.76, 0.20, 0.20, 1.0))
        imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
        if imgui.button("Delete"):
            delete_selected_sample(state, root_dir, async_persist=True)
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


def draw_dataset_studio_tabs(
    ui_state: Any,
    actions: Any,
    root_dir: Path,
    roi_opts: list[tuple[str, str, int | Path | None]],
) -> None:
    """Render the unified 3-step Dataset Studio (1. Generate, 2. Explore, 3. Train & Test)."""
    from .cnn_panel import draw_cnn_tester_panel, draw_cnn_train_config_panel, draw_cnn_train_graphs_panel
    from .dataset_gen_ui import draw_dataset_generator_panel

    state: DatasetExplorerState = ui_state.dataset_explorer
    state._tasks.poll_completed()
    avail = imgui.get_content_region_avail()
    if imgui.begin_tab_bar("##DatasetStudioTabs"):
        if imgui.begin_tab_item("1. Generate Dataset")[0]:
            left_w = min(450.0, max(340.0, avail.x * 0.36))
            imgui.begin_child("##DsGenLeft", (left_w, 0.0), imgui.ChildFlags_.borders)
            draw_dataset_generator_panel(ui_state, actions, root_dir, roi_opts)
            imgui.end_child()
            imgui.same_line()
            imgui.begin_child("##DsGenRight", (0.0, 0.0), imgui.ChildFlags_.borders)
            draw_dataset_grid_panel(state, root_dir)
            imgui.end_child()
            imgui.end_tab_item()

        if imgui.begin_tab_item("2. Explore & Clean")[0]:
            left_w = max(420.0, avail.x * 0.64)
            imgui.begin_child("##DsExpLeft", (left_w, 0.0), imgui.ChildFlags_.borders)
            draw_dataset_grid_panel(state, root_dir)
            imgui.end_child()
            imgui.same_line()
            imgui.begin_child("##DsExpRight", (0.0, 0.0), imgui.ChildFlags_.borders)
            draw_sample_inspector_panel(state, root_dir)
            imgui.end_child()
            imgui.end_tab_item()

        if imgui.begin_tab_item("3. Train & Test CNN")[0]:
            left_w = min(440.0, max(330.0, avail.x * 0.36))
            imgui.begin_child("##DsTrLeft", (left_w, 0.0), imgui.ChildFlags_.borders)
            draw_cnn_train_config_panel(state, root_dir)
            imgui.end_child()
            imgui.same_line()
            imgui.begin_child("##DsTrRight", (0.0, 0.0), imgui.ChildFlags_.borders)
            if imgui.begin_tab_bar("##TrainRightTabs"):
                if imgui.begin_tab_item("Training Graphs & Metrics")[0]:
                    draw_cnn_train_graphs_panel(state)
                    imgui.end_tab_item()
                if imgui.begin_tab_item("CNN Tester (ONNX)")[0]:
                    draw_cnn_tester_panel(state, root_dir)
                    imgui.end_tab_item()
                imgui.end_tab_bar()
            imgui.end_child()
            imgui.end_tab_item()

        imgui.end_tab_bar()
    draw_file_browser_modal(state.file_browser)
