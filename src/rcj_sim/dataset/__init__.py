"""Dataset generation, 3D PBR export, and CNN training/evaluation package."""

from __future__ import annotations

from .cnn_trainer import (
    MODEL_REGISTRY,
    MODEL_REGISTRY_BY_KEY,
    ModelArchSpec,
    OnnxNetWrapper,
    benchmark_onnx_on_arrays,
    build_model,
    evaluate_onnx_detailed,
    evaluate_onnx_on_samples,
    export_tiny_cnn_onnx,
    get_model_spec,
    load_dataset_arrays,
    load_onnx_classifier,
    perturb_image_for_test,
    predict_onnx_sample,
)
from .curriculum import (
    DIFFICULTY_CURRICULA,
    CurriculumPreset,
    apply_curriculum_artifacts,
    bbox_iou,
)
from .exporter_3d import export_32x32_dataset, iter_export_32x32_dataset
from .pose_sampler import (
    SYNTH_CLASS_PRESETS,
    SYNTH_FAKE_SUBTYPES,
    SYNTH_SMILEY_SUBTYPES,
    VictimSamplePose,
    collect_solid_walls,
    randomize_victim_in_place,
    refresh_victim_gpu_material,
    sample_victim_render_pose,
    victim_label,
)
from .studio_scene import (
    STUDIO_CONFIGS,
    build_studio_1wall_maze,
    release_studio_cache,
    render_studio_victim_pose,
)
from .synth_2d import (
    generate_fast_2d_dataset,
    generate_grayscale_fake_patch,
    generate_grayscale_fakes_into_dataset,
    generate_synthetic_2d_cognitive_patch,
    generate_synthetic_2d_smiley_patch,
    iter_generate_fast_2d_dataset,
)

__all__ = [
    "CurriculumPreset",
    "DIFFICULTY_CURRICULA",
    "MODEL_REGISTRY",
    "MODEL_REGISTRY_BY_KEY",
    "ModelArchSpec",
    "OnnxNetWrapper",
    "STUDIO_CONFIGS",
    "SYNTH_CLASS_PRESETS",
    "SYNTH_FAKE_SUBTYPES",
    "SYNTH_SMILEY_SUBTYPES",
    "VictimSamplePose",
    "apply_curriculum_artifacts",
    "bbox_iou",
    "benchmark_onnx_on_arrays",
    "build_model",
    "build_studio_1wall_maze",
    "collect_solid_walls",
    "evaluate_onnx_detailed",
    "evaluate_onnx_on_samples",
    "export_32x32_dataset",
    "export_tiny_cnn_onnx",
    "generate_fast_2d_dataset",
    "generate_grayscale_fake_patch",
    "generate_grayscale_fakes_into_dataset",
    "generate_synthetic_2d_cognitive_patch",
    "generate_synthetic_2d_smiley_patch",
    "get_model_spec",
    "iter_export_32x32_dataset",
    "iter_generate_fast_2d_dataset",
    "load_dataset_arrays",
    "load_onnx_classifier",
    "perturb_image_for_test",
    "predict_onnx_sample",
    "randomize_victim_in_place",
    "refresh_victim_gpu_material",
    "release_studio_cache",
    "render_studio_victim_pose",
    "sample_victim_render_pose",
    "victim_label",
]
