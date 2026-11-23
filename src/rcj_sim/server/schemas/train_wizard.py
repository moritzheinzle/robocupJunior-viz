"""DTOs of the one-flow train wizard (generate -> train -> evaluate)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class WizardSize(StrEnum):
    small = "small"
    medium = "medium"
    large = "large"


class WizardSettings(BaseModel):
    """What :func:`dataset.auto_train.auto_pick` chose for a dataset size."""

    arch: str
    input_size: int
    preprocess: str
    epochs: int
    batch_size: int
    patience: int


class WizardPlan(BaseModel):
    size: WizardSize
    label: str
    samples: int
    heldout_samples: int
    settings: WizardSettings
    time_estimate: str = Field(description="honest, hardware dependent estimate for the whole flow")


class WizardPlans(BaseModel):
    plans: list[WizardPlan]
    classes: list[str] = Field(description="class names of the generated datasets")


class WizardStart(BaseModel):
    size: WizardSize = WizardSize.small


class WizardClassMetrics(BaseModel):
    class_name: str
    precision: float
    recall: float
    f1: float
    support: int


class WizardResult(BaseModel):
    """Outcome of a finished wizard run. ``evaluated_on`` is always the held-out set, never the training data."""

    run_id: str
    size: WizardSize
    dataset: str
    heldout_dataset: str
    model: str = Field(description="path of the ONNX under models/")
    dataset_run: str | None = None
    train_run: str | None = None
    eval_run: str | None = None
    evaluated_on: str = Field(description="what the accuracy is measured on")
    accuracy: float
    macro_f1: float
    total: int
    classes: list[str]
    confusion: list[list[int]]
    per_class: list[WizardClassMetrics]
    settings: WizardSettings
    epochs_run: int | None = None
    best_val_acc: float | None = None
    n_train: int | None = None
    n_val: int | None = None
    elapsed_s: float
