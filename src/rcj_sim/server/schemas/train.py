"""Train section DTOs: the ``train`` settings (ranges/units for the web inspector), architecture list, presets and
the ONNX tester API bodies."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from ...dataset.cnn_trainer import MODEL_REGISTRY
from .arena import _Dto, _ui


class TrainArch(StrEnum):
    tiny = "tiny"
    resnet_tiny = "resnet_tiny"


assert [a.value for a in TrainArch] == [m.key for m in MODEL_REGISTRY]
_ARCH_LABELS = {m.key: m.display_name for m in MODEL_REGISTRY}


class TrainPreprocess(StrEnum):
    gray = "gray"
    otsu = "otsu"


_PREP_LABELS = {"gray": "Normal Grayscale", "otsu": "Otsu Threshold"}


class TrainSettings(_Dto):
    """``train``: one CNN training run. ``dataset`` is a name under ``datasets/``; the ONNX is written to
    ``out_onnx`` (a path under ``models/``) and, with a run, copied into the run's artifacts."""

    dataset: str = Field("smiley_32x32", min_length=1, max_length=128)
    arch: TrainArch = Field(TrainArch.resnet_tiny, json_schema_extra={"enum_labels": _ARCH_LABELS})
    input_size: Literal[32, 64] = Field(64, json_schema_extra={"unit": "px"})
    preprocess: TrainPreprocess = Field(TrainPreprocess.gray, json_schema_extra={"enum_labels": _PREP_LABELS})
    epochs: int = Field(25, ge=1, le=300, json_schema_extra=_ui(1))
    batch_size: int = Field(64, ge=8, le=512, json_schema_extra=_ui(8))
    lr: float = Field(1.5e-3, ge=1e-5, le=5e-2, json_schema_extra=_ui(1e-4))
    class_weighted: bool = True
    patience: int = Field(0, ge=0, le=50, json_schema_extra=_ui(1, "epochs"))  # early stop, 0 = off
    augment: bool = True
    real_cam_aug: bool = True  # skew/tilt/blur/gamma, only with ``augment``
    out_onnx: str = Field("models/smiley_64x64.onnx", min_length=1, max_length=256)
    auto_name: bool = False  # ignore ``out_onnx``: models/<arch>_<size>x<size>_<preprocess>.onnx


class ArchInfo(BaseModel):
    key: TrainArch
    short_name: str
    label: str
    default_input_size: int


class ArchList(BaseModel):
    archs: list[ArchInfo]


class TrainPresetInfo(BaseModel):
    name: str


class TrainPresets(BaseModel):
    presets: list[TrainPresetInfo]


class TrainPresetSave(BaseModel):
    name: str = Field(min_length=1, max_length=80)


# -- ONNX tester ---------------------------------------------------------------------------------------------------


class TesterModelInfo(BaseModel):
    id: str = Field(description="pass as ``model``: a path relative to the project (``models/x.onnx``) or ``run:<id>``")
    source: Literal["models", "run", "file"]
    name: str
    path: str
    run_id: str | None = None
    size_kb: float
    mtime: float
    classes: list[str] = Field(default_factory=list)
    input_size: int | None = None
    preprocess: str | None = None
    arch: str | None = None
    loaded: bool = False


class TesterModels(BaseModel):
    models: list[TesterModelInfo]


class TesterLoadBody(BaseModel):
    path: str | None = None
    run_id: str | None = None


class Perturb(BaseModel):
    noise: float = Field(0.0, ge=0.0, le=35.0, description="gaussian sigma, gray levels")
    brightness: float = Field(0.0, ge=-80.0, le=80.0, description="gray-level offset")
    rotation: float = Field(0.0, ge=-180.0, le=180.0, description="degrees")
    blur: int = Field(0, ge=0, le=7, description="gaussian kernel size (0 = off, < 3 = off)")
    hflip: bool = False


class PredictBody(BaseModel):
    model: str
    dataset: str | None = None
    sample_id: int | None = Field(None, ge=0)
    image_b64: str | None = Field(None, description="PNG/JPEG bytes, base64 (alternative to dataset+sample_id)")
    perturb: Perturb = Field(default_factory=Perturb)


class ClassProb(BaseModel):
    label: str
    prob: float


class PredictResponse(BaseModel):
    model: str
    pred: str
    conf: float
    probs: list[ClassProb] = Field(description="one entry per class, in the model's class order")
    infer_ms: float
    true_label: str | None = None
    image_png_b64: str = Field(description="the perturbed input as PNG (native size)")


class EvaluateBody(BaseModel):
    model: str
    dataset: str
    conf_thresh: float = Field(0.55, ge=0.0, le=1.0)
