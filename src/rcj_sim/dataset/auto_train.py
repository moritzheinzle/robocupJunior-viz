"""Auto-picked training settings for the one-flow train wizard (generate -> train -> evaluate).

The user only chooses a dataset size. Everything else comes from :func:`auto_pick`, a pure function of the sample
count, so the choice is documented, deterministic and unit-testable.

Fixed choices: ``resnet_tiny`` at 64 px on the 5-class preset (happy/sad/neutral + cognitive + unknown) is the
repository's shipped training default and the larger of the two registered architectures; 64 px keeps the
cognitive-target rings resolvable. The gray preprocess matches the Fast 2D default format. The tiers scale the
budget with the data:

* small (< 2500 samples): few steps per epoch, so a small batch (32) keeps enough optimizer steps; 15 epochs.
* medium (< 10000): batch 64, 20 epochs.
* large: batch 128 (better GPU use), 30 epochs.

Early stopping is always on (``patience`` epochs without validation improvement). The trainer keeps a separate
20 % validation split (``TrainConfig.val_frac``), which is what early stopping watches.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

ARCH = "resnet_tiny"
INPUT_SIZE = 64
PREPROCESS = "gray"
CLASSES_PRESET = 1  # SYNTH_CLASS_PRESETS[1]: 5-class (happy/sad/neutral + cognitive + unknown)

SIZES: dict[str, int] = {"small": 1500, "medium": 6000, "large": 20000}


@dataclass(frozen=True)
class AutoPlan:
    arch: str
    input_size: int
    preprocess: str
    epochs: int
    batch_size: int
    patience: int

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def auto_pick(samples: int) -> AutoPlan:
    """Architecture, input size, epochs, batch size and patience for a dataset of ``samples`` images."""
    if samples < 2500:
        epochs, batch, patience = 15, 32, 4
    elif samples < 10000:
        epochs, batch, patience = 20, 64, 5
    else:
        epochs, batch, patience = 30, 128, 6
    return AutoPlan(ARCH, INPUT_SIZE, PREPROCESS, epochs, batch, patience)


def heldout_samples(samples: int) -> int:
    """Size of the separately generated evaluation set: 20 % of the training size, between 300 and 2000."""
    return max(300, min(2000, samples // 5))
