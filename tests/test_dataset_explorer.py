"""Tests for Dataset Explorer loading, filtering, relabeling, deletion, and GL texture sync."""

from __future__ import annotations
import json
from pathlib import Path
import cv2
import moderngl
import numpy as np

from rcj_sim.dataset_explorer import (
    DatasetExplorerState,
    delete_selected_sample,
    filtered_samples,
    load_dataset,
    relabel_selected_sample,
    sync_dataset_textures,
)


def test_dataset_explorer_crud_and_textures(tmp_path: Path, gl_ctx: moderngl.Context) -> None:
    ds_dir = tmp_path / "ds"
    (ds_dir / "happy").mkdir(parents=True)
    (ds_dir / "sad").mkdir(parents=True)
    img = np.full((32, 32), 180, dtype=np.uint8)
    cv2.imwrite(str(ds_dir / "happy" / "00000.png"), img)
    cv2.imwrite(str(ds_dir / "sad" / "00001.png"), img)
    meta = [
        json.dumps({"file": "happy/00000.png", "label": "happy", "dist_cm": 5.0}),
        json.dumps({"file": "sad/00001.png", "label": "sad", "dist_cm": 7.0}),
    ]
    (ds_dir / "metadata.jsonl").write_text("\n".join(meta) + "\n", encoding="utf-8")

    st = DatasetExplorerState(dataset_dir=str(ds_dir))
    load_dataset(st, tmp_path)
    assert len(st.samples) == 2
    assert st.class_counts == {"happy": 1, "sad": 1}

    st.filter_class_idx = 1  # "happy"
    assert len(filtered_samples(st)) == 1
    st.filter_class_idx = 0

    sync_dataset_textures(gl_ctx, st)
    assert len(st.thumb_glos) == 2 and st.preview_glo != 0

    st.selected_sample_idx = 1
    relabel_selected_sample(st, tmp_path, "neutral")
    assert st.class_counts == {"happy": 1, "neutral": 1}
    assert (ds_dir / "neutral" / "00001.png").exists()

    delete_selected_sample(st, tmp_path)
    assert len(st.samples) == 1
    assert st.class_counts == {"happy": 1}


def test_dataset_explorer_cnn_tester(tmp_path: Path) -> None:
    import torch
    from rcj_sim.cnn_trainer import (
        TinySmileyCNN,
        evaluate_onnx_on_samples,
        export_tiny_cnn_onnx,
        load_onnx_classifier,
        predict_onnx_sample,
    )
    from rcj_sim.dataset_explorer import DatasetSample

    model = TinySmileyCNN(num_classes=2)
    out_onnx = tmp_path / "test_model.onnx"
    export_tiny_cnn_onnx(model, out_onnx, ["happy", "sad"], 32)

    net, classes, in_sz = load_onnx_classifier(out_onnx)
    assert classes == ["happy", "sad"]
    assert in_sz == 32

    img = np.full((32, 32), 128, dtype=np.uint8)
    pred, conf, probs, dt_ms = predict_onnx_sample(net, img, classes, in_sz)
    assert pred in ("happy", "sad")
    assert 0.0 <= conf <= 1.0
    assert len(probs) == 2
    assert dt_ms >= 0.0

    samples = [
        DatasetSample(idx=0, rel_file="a.png", label="happy", image_u8=img),
        DatasetSample(idx=1, rel_file="b.png", label="sad", image_u8=img),
    ]
    acc, avg_ms, errs = evaluate_onnx_on_samples(net, samples, classes, in_sz)
    assert 0.0 <= acc <= 1.0
    assert avg_ms >= 0.0
    assert len(errs) in (0, 1, 2)

    from rcj_sim.cnn_trainer import evaluate_onnx_detailed, perturb_image_for_test
    ev = evaluate_onnx_detailed(net, samples, classes, in_sz, conf_thresh=0.55)
    assert ev["total"] == 2
    assert len(ev["cm_matrix"]) == 2 and len(ev["cm_matrix"][0]) == 2
    assert len(ev["per_class"]) == 2
    assert len(ev["sample_results"]) == 2
    pert = perturb_image_for_test(img, noise_sigma=5.0, brightness_delta=10.0, blur_k=3, h_flip=True, rot_deg=15.0)
    assert pert.shape == (32, 32) and pert.dtype == np.uint8


def test_victim_view_presets_roundtrip(tmp_path: Path) -> None:
    from rcj_sim.ui_overlay import UIState
    from rcj_sim.ui.victim_preset_adapter import (
        delete_victim_preset,
        list_victim_presets,
        load_last_victim_preset,
        load_victim_preset,
        save_victim_preset,
    )

    st = UIState()
    st.pose_range.dist_min_cm = 4.5
    st.smiley_var.rot_max_deg = 180.0
    st.dataset_samples = 777
    st.dataset_group_unknown = False

    save_victim_preset(tmp_path, "Hard 360", st)
    assert "Hard_360" in list_victim_presets(tmp_path)

    st2 = UIState()
    assert load_victim_preset(tmp_path, "Hard_360", st2)
    assert st2.pose_range.dist_min_cm == 4.5
    assert st2.smiley_var.rot_max_deg == 180.0
    assert st2.dataset_samples == 777
    assert st2.dataset_group_unknown is False

    st3 = UIState()
    assert load_last_victim_preset(tmp_path, st3)
    assert st3.dataset_samples == 777

    assert delete_victim_preset(tmp_path, "Hard_360")
    assert "Hard_360" not in list_victim_presets(tmp_path)


def test_file_browser_scan_files_and_dirs(tmp_path: Path) -> None:
    from rcj_sim.file_browser import FileBrowserState, open_file_browser

    pdir = tmp_path / "assets" / "vision_pipelines"
    pdir.mkdir(parents=True)
    (pdir / "alpha.json").write_text("{}", encoding="utf-8")
    (pdir / "ignore.txt").write_text("x", encoding="utf-8")

    fb = FileBrowserState()
    open_file_browser(
        fb,
        title="Vision Pipelines",
        base_dir=pdir,
        root_dir=tmp_path,
        extensions=(".json",),
    )
    assert [e.name for e in fb.entries] == ["alpha.json"]
    assert fb.entries[0].rel_path == "assets/vision_pipelines/alpha.json"

    ds_root = tmp_path / "datasets"
    (ds_root / "ds_a").mkdir(parents=True)
    open_file_browser(
        fb,
        title="Datasets",
        base_dir=ds_root,
        root_dir=tmp_path,
        pick_dirs=True,
    )
    assert [e.name for e in fb.entries] == ["ds_a"]


def test_dataset_gen_presets_and_json_roundtrip(tmp_path):
    from rcj_sim.dataset_gen_ui import (
        DATASET_GEN_PRESETS,
        apply_dataset_preset,
        load_dataset_preset_json,
        save_dataset_preset_json,
    )
    from rcj_sim.ui_overlay import UIState

    st = UIState()
    name = apply_dataset_preset(st, 0)
    assert name == DATASET_GEN_PRESETS[0][0]
    assert st.dataset_fast2d_size_idx == 1
    assert st.dataset_samples == 3000

    p = tmp_path / "preset.json"
    save_dataset_preset_json(st, p)
    st2 = UIState()
    st2.dataset_samples = 42
    load_dataset_preset_json(st2, p)
    assert st2.dataset_samples == 3000
    assert st2.dataset_fast2d_size_idx == 1
    assert st2.smiley_var.rot_max_deg == st.smiley_var.rot_max_deg
