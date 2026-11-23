"""CNN tester helpers: ONNX export, single/batch evaluation and perturbation."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class DatasetSample:
    """Minimal stand-in for the dataset sample rows the ONNX evaluators read."""

    idx: int
    rel_file: str
    label: str
    image_u8: np.ndarray


def test_cnn_tester_onnx_evaluators(tmp_path: Path) -> None:
    import torch
    from rcj_sim.dataset.cnn_trainer import TinySmileyCNN, evaluate_onnx_on_samples, export_tiny_cnn_onnx, load_onnx_classifier, predict_onnx_sample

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

    from rcj_sim.dataset.cnn_trainer import evaluate_onnx_detailed, perturb_image_for_test
    ev = evaluate_onnx_detailed(net, samples, classes, in_sz, conf_thresh=0.55)
    assert ev["total"] == 2
    assert len(ev["cm_matrix"]) == 2 and len(ev["cm_matrix"][0]) == 2
    assert len(ev["per_class"]) == 2
    assert len(ev["sample_results"]) == 2
    pert = perturb_image_for_test(img, noise_sigma=5.0, brightness_delta=10.0, blur_k=3, h_flip=True, rot_deg=15.0)
    assert pert.shape == (32, 32) and pert.dtype == np.uint8
