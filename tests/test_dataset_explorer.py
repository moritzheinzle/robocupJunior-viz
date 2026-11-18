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
