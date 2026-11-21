"""Backward-compatible re-export shim for `rcj_sim.dataset.cnn_trainer` (preserves lazy torch import)."""

from __future__ import annotations

from typing import Any

from .dataset import cnn_trainer as _impl
from .dataset.cnn_trainer import (
    MODEL_REGISTRY,
    MODEL_REGISTRY_BY_KEY,
    ModelArchSpec,
    OnnxNetWrapper,
    TrainState,
    _ArrayDataset,
    _stratified_split,
    benchmark_onnx_on_arrays,
    build_model,
    deploy_onnx_to_cm5,
    evaluate_onnx_detailed,
    evaluate_onnx_on_samples,
    export_tiny_cnn_onnx,
    get_model_spec,
    load_dataset_arrays,
    load_onnx_classifier,
    perturb_image_for_test,
    predict_onnx_sample,
    start_cnn_training,
)


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


__all__ = [
    "MODEL_REGISTRY",
    "MODEL_REGISTRY_BY_KEY",
    "ModelArchSpec",
    "OnnxNetWrapper",
    "ResNetTinyCNN",
    "TinySmileyCNN",
    "TrainState",
    "_ArrayDataset",
    "_ResBlock",
    "_stratified_split",
    "benchmark_onnx_on_arrays",
    "build_model",
    "deploy_onnx_to_cm5",
    "evaluate_onnx_detailed",
    "evaluate_onnx_on_samples",
    "export_tiny_cnn_onnx",
    "get_model_spec",
    "load_dataset_arrays",
    "load_onnx_classifier",
    "perturb_image_for_test",
    "predict_onnx_sample",
    "start_cnn_training",
]
