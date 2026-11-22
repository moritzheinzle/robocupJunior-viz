"""Fast CM5-oriented Tiny-CNN trainer, ONNX exporter, OpenCV DNN benchmark & CM5 deployer.

PyTorch (`torch`) is imported lazily inside model construction, training, and ONNX export
so importing this module or the simulator UI incurs zero PyTorch startup overhead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Lazy PyTorch model definitions & registry
# ---------------------------------------------------------------------------

_TORCH_CLASSES: dict[str, type] | None = None


def _ensure_torch_classes() -> dict[str, type]:
    """Lazily import torch and define/cache the nn.Module classes."""
    global _TORCH_CLASSES
    if _TORCH_CLASSES is not None:
        return _TORCH_CLASSES

    import torch
    import torch.nn as nn

    class TinySmileyCNN(nn.Module):
        """Lightweight Conv3x3+BN+ReLU+MaxPool+4x4-Spatial-Head CNN optimized for OpenCV cv::dnn on CM5."""

        def __init__(self, num_classes: int, input_size: int = 32) -> None:
            super().__init__()
            self.input_size = int(input_size)
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 48, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(48, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
            )
            # Preserve 4x4 spatial layout (32x32 -> 4x4 directly; 64x64 -> 8x8 -> AvgPool2 -> 4x4)
            self.pool4 = nn.AvgPool2d(2, 2) if self.input_size >= 64 else nn.Identity()
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64 * 4 * 4, 96),
                nn.ReLU(inplace=True),
                nn.Dropout(0.15),
                nn.Linear(96, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.pool4(self.features(x)))

    class _ResBlock(nn.Module):
        """3x3 Residual Conv block with optional stride-2 downsampling."""

        def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_c)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_c)
            if stride != 1 or in_c != out_c:
                self.skip: nn.Module = nn.Sequential(
                    nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_c),
                )
            else:
                self.skip = nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return self.relu(out + self.skip(x))

    class ResNetTinyCNN(nn.Module):
        """24->48->64->96 residual CNN optimized for 64x64 grayscale victim classification on CM5."""

        def __init__(self, num_classes: int, input_size: int = 64) -> None:
            super().__init__()
            self.input_size = int(input_size)
            self.stem = nn.Sequential(
                nn.Conv2d(1, 24, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
            )
            self.stage1 = _ResBlock(24, 48, stride=2)
            self.stage2 = _ResBlock(48, 64, stride=2)
            self.stage3 = _ResBlock(64, 96, stride=2)
            self.stage4 = _ResBlock(96, 96, stride=1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(96, 96),
                nn.ReLU(inplace=True),
                nn.Dropout(0.15),
                nn.Linear(96, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.stem(x)
            x = self.stage1(x)
            x = self.stage2(x)
            x = self.stage3(x)
            x = self.stage4(x)
            return self.head(self.pool(x))

    _TORCH_CLASSES = {
        "TinySmileyCNN": TinySmileyCNN,
        "_ResBlock": _ResBlock,
        "ResNetTinyCNN": ResNetTinyCNN,
    }
    return _TORCH_CLASSES


def __getattr__(name: str) -> Any:
    if name in ("TinySmileyCNN", "ResNetTinyCNN", "_ResBlock"):
        return _ensure_torch_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class ModelArchSpec:
    """Metadata and lazy builder for a registered CNN architecture."""

    key: str
    short_name: str
    display_name: str
    default_input_size: int
    builder: Callable[[int, int], Any]


def _build_tiny_smiley(num_classes: int, input_size: int) -> Any:
    return _ensure_torch_classes()["TinySmileyCNN"](num_classes=num_classes, input_size=input_size)


def _build_resnet_tiny(num_classes: int, input_size: int) -> Any:
    return _ensure_torch_classes()["ResNetTinyCNN"](num_classes=num_classes, input_size=input_size)


MODEL_REGISTRY: tuple[ModelArchSpec, ...] = (
    ModelArchSpec(
        key="tiny",
        short_name="tiny",
        display_name="TinySmileyCNN (Fastest)",
        default_input_size=32,
        builder=_build_tiny_smiley,
    ),
    ModelArchSpec(
        key="resnet_tiny",
        short_name="resnet",
        display_name="ResNetTinyCNN (Residual, Best)",
        default_input_size=64,
        builder=_build_resnet_tiny,
    ),
)

MODEL_REGISTRY_BY_KEY: dict[str, ModelArchSpec] = {spec.key: spec for spec in MODEL_REGISTRY}


def get_model_spec(arch_idx_or_key: int | str) -> ModelArchSpec:
    if isinstance(arch_idx_or_key, str):
        if arch_idx_or_key in MODEL_REGISTRY_BY_KEY:
            return MODEL_REGISTRY_BY_KEY[arch_idx_or_key]
        raise KeyError(f"Unknown model architecture key: {arch_idx_or_key!r}")
    idx = max(0, min(len(MODEL_REGISTRY) - 1, int(arch_idx_or_key)))
    return MODEL_REGISTRY[idx]


def build_model(arch_idx_or_key: int | str, num_classes: int, input_size: int) -> Any:
    spec = get_model_spec(arch_idx_or_key)
    return spec.builder(num_classes, input_size)


# ---------------------------------------------------------------------------
# Map-style dataset (torch-free at definition time, pickleable for workers)
# ---------------------------------------------------------------------------

class _ArrayDataset:
    """Map-style dataset returning (1, H, W) float32 numpy arrays; PyTorch default_collate tensors them."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
        real_cam_aug: bool = True,
        seed: int = 42,
    ) -> None:
        self.x = x
        self.y = y
        self.augment = augment
        self.real_cam_aug = real_cam_aug
        self.seed = int(seed)
        self._rng: np.random.Generator | None = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            self._rng = np.random.default_rng(self.seed + (os.getpid() & 0xFFFF))
        return self._rng

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        img = self.x[idx].copy()  # (H, W) float32 in [0, 1]
        h, w = img.shape[:2]
        if self.augment:
            rng = self._get_rng()
            # Horizontal flip only (vertical flip would invert happy <-> sad!)
            if rng.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
            if self.real_cam_aug:
                ang = float(rng.uniform(-15.0, 15.0))
                scale = float(rng.uniform(0.90, 1.08))
                sx_sh = float(rng.uniform(-0.08, 0.08))
                M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, scale)
                M[0, 1] += sx_sh
                M[0, 2] += float(rng.uniform(-2.0, 2.0))
                M[1, 2] += float(rng.uniform(-2.0, 2.0))
                img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                if rng.random() < 0.35:
                    img = cv2.GaussianBlur(img, (3, 3), float(rng.uniform(0.4, 1.1)))
                gamma = float(rng.uniform(0.80, 1.25))
                img = np.power(np.clip(img, 0.0, 1.0), gamma)
            else:
                sx = int(rng.integers(-1, 2))
                sy = int(rng.integers(-1, 2))
                if sx != 0 or sy != 0:
                    img = np.roll(img, shift=(sy, sx), axis=(0, 1))
            alpha = float(rng.uniform(0.85, 1.15))
            beta = float(rng.uniform(-0.08, 0.08))
            img = np.clip(img * alpha + beta, 0.0, 1.0)
            if rng.random() < 0.5:
                img = np.clip(img + rng.normal(0.0, 0.025, img.shape).astype(np.float32), 0.0, 1.0)
        return np.ascontiguousarray(img[None, :, :], dtype=np.float32), int(self.y[idx])


# ---------------------------------------------------------------------------
# Thread-safe Training State
# ---------------------------------------------------------------------------

@dataclass
class TrainState:
    dataset_dir: str = "datasets/smiley_32x32"
    out_onnx: str = "models/smiley_32x32.onnx"
    input_size_idx: int = 1  # 0=32x32, 1=64x64
    arch_idx: int = 1  # 0=TinySmileyCNN, 1=ResNetTinyCNN
    preprocess_idx: int = 0  # 0=gray, 1=otsu
    epochs: int = 25
    batch_size: int = 64
    lr: float = 1.5e-3
    augment: bool = True
    real_cam_aug: bool = True
    use_class_weights: bool = True
    early_stop_patience: int = 0
    num_workers: int | None = None
    cm5_host: str = "robobert"
    cm5_dir: str = "~/rcj-calib/models"
    preset_file: str = "train_preset.json"

    training: bool = False
    cancel_requested: bool = False
    progress: float = 0.0
    epoch: int = 0
    train_loss: float = 0.0
    val_loss: float = 0.0
    train_acc: float = 0.0
    val_acc: float = 0.0
    best_val_acc: float = 0.0
    elapsed_s: float = 0.0
    eta_s: float = 0.0
    param_count: int = 0
    onnx_size_kb: float = 0.0
    status_msg: str = "Ready to train CNN."
    bench_summary: str = ""
    per_class_rows: list[dict[str, Any]] = field(default_factory=list)
    train_loss_hist: list[float] = field(default_factory=list)
    val_loss_hist: list[float] = field(default_factory=list)
    train_acc_hist: list[float] = field(default_factory=list)
    val_acc_hist: list[float] = field(default_factory=list)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    confusion_classes: list[str] = field(default_factory=list)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def input_size(self) -> int:
        return 32 if self.input_size_idx == 0 else 64

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of live training metrics and histories for UI rendering."""
        with self._lock:
            return {
                "training": self.training,
                "progress": self.progress,
                "epoch": self.epoch,
                "epochs": self.epochs,
                "train_loss": self.train_loss,
                "val_loss": self.val_loss,
                "train_acc": self.train_acc,
                "val_acc": self.val_acc,
                "best_val_acc": self.best_val_acc,
                "elapsed_s": self.elapsed_s,
                "eta_s": self.eta_s,
                "param_count": self.param_count,
                "onnx_size_kb": self.onnx_size_kb,
                "status_msg": self.status_msg,
                "bench_summary": self.bench_summary,
                "per_class_rows": list(self.per_class_rows),
                "train_loss_hist": list(self.train_loss_hist),
                "val_loss_hist": list(self.val_loss_hist),
                "train_acc_hist": list(self.train_acc_hist),
                "val_acc_hist": list(self.val_acc_hist),
                "confusion_matrix": [list(r) for r in self.confusion_matrix],
                "confusion_classes": list(self.confusion_classes),
            }


# ---------------------------------------------------------------------------
# Dataset loading, splitting, ONNX export & batched OpenCV DNN benchmark
# ---------------------------------------------------------------------------

def load_dataset_arrays(
    dataset_dir: Path,
    input_size: int = 32,
    preprocess: str = "gray",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load grayscale images normalized to [0, 1] float32 and integer class indices."""
    npz_file = dataset_dir / "dataset.npz"
    meta_file = dataset_dir / "metadata.jsonl"

    raw_imgs: list[np.ndarray] = []
    raw_lbls: list[str] = []

    if meta_file.exists():
        for ln in meta_file.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            m = json.loads(ln)
            im = cv2.imread(str(dataset_dir / m["file"]), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                raw_imgs.append(im)
                raw_lbls.append(str(m["label"]))
    elif npz_file.exists():
        npz = np.load(npz_file)
        imgs_arr = npz["images"]
        lbls_arr = npz["labels"]
        for i in range(len(imgs_arr)):
            raw_imgs.append(imgs_arr[i])
            raw_lbls.append(str(lbls_arr[i]))
    else:
        for sub in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            for ip in sorted(sub.glob("*.png")):
                im = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    raw_imgs.append(im)
                    raw_lbls.append(sub.name)

    if len(raw_imgs) < 4:
        raise ValueError(f"Need at least 4 samples in {dataset_dir} to train (found {len(raw_imgs)}).")

    classes = sorted(set(raw_lbls))
    cls_to_id = {c: i for i, c in enumerate(classes)}
    x_list: list[np.ndarray] = []
    y_list: list[int] = []
    for im, lb in zip(raw_imgs, raw_lbls):
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if im.shape != (input_size, input_size):
            interp = cv2.INTER_AREA if min(im.shape[:2]) >= input_size else cv2.INTER_LINEAR
            im = cv2.resize(im, (input_size, input_size), interpolation=interp)
        if preprocess == "otsu":
            _, im = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        x_list.append(im.astype(np.float32) * (1.0 / 255.0))
        y_list.append(cls_to_id[lb])

    return np.stack(x_list, axis=0), np.array(y_list, dtype=np.int64), classes


def _stratified_split(y: np.ndarray, val_frac: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr_idx, va_idx = [], []
    for cls_id in np.unique(y):
        idxs = np.where(y == cls_id)[0]
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_frac))) if len(idxs) >= 2 else 0
        va_idx.extend(idxs[:n_val].tolist())
        tr_idx.extend(idxs[n_val:].tolist())
    if not va_idx and len(tr_idx) >= 2:
        va_idx.append(tr_idx.pop())
    return np.array(tr_idx, dtype=np.int64), np.array(va_idx, dtype=np.int64)


def export_tiny_cnn_onnx(
    model: Any,
    out_onnx: Path,
    classes: list[str],
    input_size: int,
    arch: str = "tiny",
    preprocess: str = "gray",
) -> Path:
    """Export trained CNN to ONNX (dynamic batch) and sidecar labels JSON, verified with cv2.dnn.

    The files are built and verified in a hidden staging directory next to ``out_onnx`` and only then moved into place,
    so a failed export or a killed training process never damages an existing model.
    """
    import torch

    model_cpu = model.to("cpu").eval()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, input_size, input_size, dtype=torch.float32)
    stage = Path(tempfile.mkdtemp(prefix=".export-", dir=out_onnx.parent))
    try:
        staged_onnx = stage / out_onnx.name
        torch.onnx.export(
            model_cpu,
            dummy,
            str(staged_onnx),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=13,
            do_constant_folding=True,
            dynamo=False,
        )
        staged_labels = staged_onnx.with_suffix(".labels.json")
        staged_labels.write_text(
            json.dumps(
                {"classes": classes, "input_size": int(input_size), "arch": arch, "preprocess": preprocess},
                indent=2,
            ),
            encoding="utf-8",
        )
        net = cv2.dnn.readNetFromONNX(str(staged_onnx))
        net.setInput(np.zeros((1, 1, input_size, input_size), dtype=np.float32))
        out = net.forward()
        if out.shape[-1] != len(classes):
            raise RuntimeError(f"ONNX output shape mismatch: {out.shape} vs {len(classes)} classes")
        os.replace(staged_onnx, out_onnx)
        os.replace(staged_labels, out_onnx.with_suffix(".labels.json"))
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return out_onnx


def benchmark_onnx_on_arrays(
    onnx_path: Path,
    x_val: np.ndarray,
    y_val: np.ndarray,
    classes: list[str],
    input_size: int,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Benchmark an exported ONNX model with batched OpenCV cv::dnn and compute Precision/Recall/F1."""
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    n = len(x_val)
    preds: list[int] = []
    t0 = time.perf_counter()
    if n > 0:
        bs = max(1, int(batch_size))
        try:
            for start in range(0, n, bs):
                batch = np.ascontiguousarray(x_val[start : start + bs, None, :, :], dtype=np.float32)
                net.setInput(batch)
                logits = net.forward()
                if logits.ndim == 1:
                    logits = logits.reshape(1, -1)
                preds.extend(np.argmax(logits, axis=1).astype(int).tolist())
        except cv2.error:
            # Fallback for fixed-batch-1 ONNX graphs
            preds.clear()
            t0 = time.perf_counter()
            for i in range(n):
                blob = x_val[i][None, None, :, :].astype(np.float32)
                net.setInput(blob)
                logits = net.forward().reshape(-1)
                preds.append(int(np.argmax(logits)))
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(n, 1)
    y_pred = np.array(preds, dtype=np.int64)
    acc = float(np.mean(y_pred == y_val)) if len(y_val) > 0 else 0.0

    rows: list[dict[str, Any]] = []
    for cid, cname in enumerate(classes):
        tp = int(np.sum((y_pred == cid) & (y_val == cid)))
        fp = int(np.sum((y_pred == cid) & (y_val != cid)))
        fn = int(np.sum((y_pred != cid) & (y_val == cid)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append({
            "class": cname,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": int(np.sum(y_val == cid)),
        })
    n_cls = len(classes)
    cm = [[0 for _ in range(n_cls)] for _ in range(n_cls)]
    for yt, yp in zip(y_val.tolist(), y_pred.tolist()):
        if 0 <= yt < n_cls and 0 <= yp < n_cls:
            cm[yt][yp] += 1
    return {
        "accuracy": acc,
        "ms_per_roi": dt_ms,
        "per_class": rows,
        "n": len(y_val),
        "confusion": cm,
        "classes": classes,
    }


# ---------------------------------------------------------------------------
# Pure training core (no UI state, no thread): used by the ImGui adapter and the web process job
# ---------------------------------------------------------------------------

Emit = Callable[..., None]  # emit(kind, payload): kinds progress / log / metric / detail (see server/jobs.py)


@dataclass
class TrainConfig:
    """Everything one training run needs. Plain data, so it pickles into a spawned child process."""

    dataset_dir: str = "datasets/smiley_32x32"
    out_onnx: str = "models/smiley_32x32.onnx"
    input_size: int = 64
    arch: str = "resnet_tiny"  # MODEL_REGISTRY key
    preprocess: str = "gray"  # gray | otsu
    epochs: int = 25
    batch_size: int = 64
    lr: float = 1.5e-3
    augment: bool = True
    real_cam_aug: bool = True
    class_weights: bool = True
    patience: int = 0  # early stop; 0 = off
    num_workers: int | None = None
    val_frac: float = 0.2
    seed: int = 42

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainConfig:
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class TrainResult:
    cancelled: bool = False
    classes: list[str] = field(default_factory=list)
    out_onnx: str = ""
    arch: str = ""
    preprocess: str = "gray"
    input_size: int = 0
    device: str = "cpu"
    n_train: int = 0
    n_val: int = 0
    epochs_run: int = 0
    best_val_acc: float = 0.0
    stop_msg: str = ""
    param_count: int = 0
    onnx_kb: float = 0.0
    accuracy: float = 0.0
    macro_f1: float = 0.0
    ms_per_roi: float = 0.0
    elapsed_s: float = 0.0
    per_class: list[dict[str, Any]] = field(default_factory=list)
    confusion: list[list[int]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """JSON-able run summary (everything but the matrices, which live in artifacts)."""
        d = {k: v for k, v in self.__dict__.items() if k not in ("per_class", "confusion")}
        d["classes"] = list(self.classes)
        return d


def train_cnn(cfg: TrainConfig, emit: Emit, cancel_evt: Any, run_dir: Path | None = None) -> TrainResult:
    """Train, export ONNX to ``cfg.out_onnx`` and benchmark. Pure: progress goes through ``emit``, cancellation is
    polled on ``cancel_evt.is_set()`` (per batch). With ``run_dir`` the artifacts ``model.onnx``, ``labels.json``,
    ``confusion.json``, ``per_class.json`` and ``bench.json`` are written into ``<run_dir>/artifacts``.

    Emitted: ``progress {frac,text}``, ``log {line,level}``, ``detail {phase,epoch,epochs,batch,batches,eta_s,...}``
    and ``metric`` rows ``event=epoch`` (epoch, train/val loss+acc, lr, elapsed_s) and one final ``event=final``
    (accuracy, per-class f1, params, size, latency).
    """
    import multiprocessing

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    arch_spec = get_model_spec(cfg.arch)
    in_sz = int(cfg.input_size)
    prep = "otsu" if str(cfg.preprocess).lower() == "otsu" else "gray"
    epochs = max(1, int(cfg.epochs))
    batch = max(1, int(cfg.batch_size))
    ds_dir, out_onnx = Path(cfg.dataset_dir), Path(cfg.out_onnx)

    def log(line: str, level: str = "info") -> None:
        emit("log", {"line": line, "level": level})

    emit("progress", {"frac": 0.0, "text": "Loading dataset"})
    x, y, classes = load_dataset_arrays(ds_dir, input_size=in_sz, preprocess=prep)
    tr_idx, va_idx = _stratified_split(y, val_frac=cfg.val_frac, seed=cfg.seed)
    tr_ds = _ArrayDataset(x[tr_idx], y[tr_idx], augment=cfg.augment, real_cam_aug=cfg.real_cam_aug, seed=cfg.seed)
    va_ds = _ArrayDataset(x[va_idx], y[va_idx], augment=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.num_workers is not None:
        n_workers = max(0, int(cfg.num_workers))
    else:
        n_workers = min(4, os.cpu_count() or 1) if len(tr_ds) >= 512 else 0
    if multiprocessing.current_process().daemon:
        n_workers = 0  # daemonic processes (the web job child) may not have children
    dl_kwargs: dict[str, Any] = {"batch_size": batch, "num_workers": n_workers, "pin_memory": device.type == "cuda"}
    if n_workers > 0:
        dl_kwargs["multiprocessing_context"] = "spawn"
    tr_loader = DataLoader(tr_ds, shuffle=True, **dl_kwargs)
    va_loader = DataLoader(va_ds, shuffle=False, **dl_kwargs)

    model = arch_spec.builder(len(classes), in_sz).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    weight_t: torch.Tensor | None = None
    if cfg.class_weights and len(classes) > 1:
        counts = np.maximum(np.bincount(y[tr_idx], minlength=len(classes)).astype(np.float32), 1.0)
        w = np.clip(counts.sum() / (len(classes) * counts), 0.3, 4.0)
        weight_t = torch.from_numpy(w).to(device)
    crit = nn.CrossEntropyLoss(weight=weight_t, label_smoothing=0.05)

    res = TrainResult(
        classes=classes, out_onnx=str(out_onnx), arch=arch_spec.key, preprocess=prep, input_size=in_sz,
        device=device.type, n_train=len(tr_idx), n_val=len(va_idx), param_count=param_count,
    )
    log(f"Training {arch_spec.key} on {device.type.upper()} ({len(tr_idx)} train / {len(va_idx)} val, {len(classes)} classes)")

    best_state: dict[str, Any] | None = None
    best_val_acc = 0.0
    no_imp = 0
    t_start = time.perf_counter()
    last_detail = 0.0
    n_batches = max(1, len(tr_loader))

    def detail(phase: str, ep: int, b: int, force: bool = False, **extra: Any) -> None:
        nonlocal last_detail
        now = time.perf_counter()
        if not force and now - last_detail < 0.1:
            return
        last_detail = now
        elapsed = now - t_start
        done = (ep - 1) + b / n_batches
        eta = elapsed / done * (epochs - done) if done > 0 else 0.0
        emit("detail", {"phase": phase, "epoch": ep, "epochs": epochs, "batch": b, "batches": n_batches,
                        "elapsed_s": round(elapsed, 2), "eta_s": round(max(eta, 0.0), 1), **extra})

    for ep in range(1, epochs + 1):
        if cancel_evt.is_set():
            res.cancelled = True
            return res
        model.train()
        loss_sum, tr_corr, n_tr = 0.0, 0, 0
        lr_now = float(opt.param_groups[0]["lr"])
        for bi, (xb, yb) in enumerate(tr_loader, 1):
            if cancel_evt.is_set():
                res.cancelled = True
                return res
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(yb)
            tr_corr += int((logits.argmax(dim=1) == yb).sum().item())
            n_tr += len(yb)
            detail("train", ep, bi, train_loss=loss_sum / max(n_tr, 1))
        sched.step()

        model.eval()
        val_loss_sum, correct, total_v = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                v_logits = model(xb)
                val_loss_sum += float(crit(v_logits, yb).item()) * len(yb)
                correct += int((v_logits.argmax(dim=1) == yb).sum().item())
                total_v += len(yb)
        tr_loss, va_loss = loss_sum / max(n_tr, 1), val_loss_sum / max(total_v, 1)
        tr_acc, va_acc = tr_corr / max(n_tr, 1), correct / max(total_v, 1)
        elapsed = time.perf_counter() - t_start

        stop_msg = ""
        if va_acc > best_val_acc + 1e-4:
            best_val_acc, no_imp = va_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
            if best_state is None:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if cfg.patience > 0 and no_imp >= cfg.patience:
                stop_msg = f"Early-stopped at epoch {ep} (Best Val {best_val_acc * 100:.1f}%)"

        res.epochs_run, res.best_val_acc, res.stop_msg = ep, best_val_acc, stop_msg
        emit("metric", {"event": "epoch", "epoch": ep, "epochs": epochs, "train_loss": tr_loss, "val_loss": va_loss,
                        "train_acc": tr_acc, "val_acc": va_acc, "lr": lr_now, "elapsed_s": round(elapsed, 2)})
        emit("progress", {"frac": ep / epochs, "text": f"epoch {ep}/{epochs}  val {va_acc * 100:.1f}%"})
        detail("val", ep, n_batches, force=True, train_loss=tr_loss, val_loss=va_loss, val_acc=va_acc, best_val_acc=best_val_acc)
        if stop_msg:
            log(stop_msg)
            break

    if cancel_evt.is_set():
        res.cancelled = True
        return res
    emit("detail", {"phase": "export", "epoch": res.epochs_run, "epochs": epochs, "batch": 0, "batches": n_batches,
                    "elapsed_s": round(time.perf_counter() - t_start, 2), "eta_s": 0.0})
    emit("progress", {"frac": 1.0, "text": "Exporting ONNX"})
    if best_state is not None:
        model.load_state_dict(best_state)
    export_tiny_cnn_onnx(model, out_onnx, classes, in_sz, arch=arch_spec.key, preprocess=prep)
    res.onnx_kb = out_onnx.stat().st_size / 1024.0
    bench = benchmark_onnx_on_arrays(out_onnx, x[va_idx], y[va_idx], classes, in_sz)
    res.accuracy, res.ms_per_roi = float(bench["accuracy"]), float(bench["ms_per_roi"])
    res.per_class, res.confusion = bench["per_class"], bench["confusion"]
    res.macro_f1 = float(np.mean([r["f1"] for r in res.per_class])) if res.per_class else 0.0
    res.elapsed_s = round(time.perf_counter() - t_start, 2)
    emit("metric", {"event": "final", "accuracy": res.accuracy, "macro_f1": res.macro_f1, "ms_per_roi": res.ms_per_roi,
                    "params": param_count, "onnx_kb": res.onnx_kb, "best_val_acc": best_val_acc,
                    "f1": {r["class"]: r["f1"] for r in res.per_class}})
    log(f"Exported {out_onnx} (val acc {res.accuracy * 100:.1f}%, {res.ms_per_roi:.2f} ms/ROI, {res.onnx_kb:.1f} KB)")
    if run_dir is not None:
        _write_train_artifacts(Path(run_dir) / "artifacts", out_onnx, res)
    return res


def _write_train_artifacts(art: Path, out_onnx: Path, res: TrainResult) -> None:
    art.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_onnx, art / "model.onnx")
    shutil.copy2(out_onnx.with_suffix(".labels.json"), art / "labels.json")  # classes, input_size, arch, preprocess

    def dump(name: str, obj: Any) -> None:
        (art / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    dump("confusion.json", {"classes": res.classes, "matrix": res.confusion})
    dump("per_class.json", res.per_class)
    dump("bench.json", {
        "params": res.param_count, "onnx_kb": round(res.onnx_kb, 2), "ms_per_roi": res.ms_per_roi, "accuracy": res.accuracy,
        "macro_f1": res.macro_f1, "n_val": res.n_val, "device": res.device, "input_size": res.input_size, "arch": res.arch,
    })


def run_train(params: dict[str, Any], emit: Emit, cancel_evt: Any) -> dict[str, Any]:
    """Process-executor entry (``fn(params, emit, cancel_evt)``): ``params["cfg"]`` is a :class:`TrainConfig` dict,
    ``_run_dir`` is added by the job manager when the job records a run."""
    run_dir = params.get("_run_dir")
    res = train_cnn(TrainConfig.from_dict(params["cfg"]), emit, cancel_evt, Path(run_dir) if run_dir else None)
    return {"cancelled": True} if res.cancelled else res.summary()


class _StateCancel:
    """``cancel_evt`` adapter over ``TrainState.cancel_requested`` for the ImGui path."""

    def __init__(self, state: TrainState) -> None:
        self._s = state

    def is_set(self) -> bool:
        return self._s.cancel_requested


def start_cnn_training(state: TrainState, root_dir: Path) -> None:
    """ImGui adapter: run :func:`train_cnn` on a thread and mirror its events into ``state``."""
    with state._lock:
        if state.training:
            return
        state.training = True
        state.cancel_requested = False
        state.progress = 0.0
        state.epoch = 0
        state.train_loss = state.val_loss = state.train_acc = state.val_acc = state.best_val_acc = 0.0
        state.elapsed_s = state.eta_s = 0.0
        state.param_count = 0
        state.onnx_size_kb = 0.0
        for lst in (state.per_class_rows, state.train_loss_hist, state.val_loss_hist, state.train_acc_hist,
                    state.val_acc_hist, state.confusion_matrix, state.confusion_classes):
            lst.clear()
        state.bench_summary = ""
        state.status_msg = "Loading dataset..."
        ds_dir = Path(state.dataset_dir.strip())
        out_onnx = Path(state.out_onnx.strip())
        cfg = TrainConfig(
            dataset_dir=str(ds_dir if ds_dir.is_absolute() else root_dir / ds_dir),
            out_onnx=str(out_onnx if out_onnx.is_absolute() else root_dir / out_onnx),
            input_size=state.input_size,
            arch=get_model_spec(state.arch_idx).key,
            preprocess="otsu" if state.preprocess_idx == 1 else "gray",
            epochs=max(1, int(state.epochs)),
            batch_size=max(8, int(state.batch_size)),
            lr=float(state.lr),
            augment=bool(state.augment),
            real_cam_aug=bool(state.real_cam_aug),
            class_weights=bool(state.use_class_weights),
            patience=int(state.early_stop_patience),
            num_workers=state.num_workers,
        )

    def emit(kind: str, payload: Any = None) -> None:
        if kind == "log" and payload.get("line", "").startswith("Training "):
            with state._lock:
                state.status_msg = payload["line"]
        elif kind == "metric" and payload.get("event") == "epoch":
            with state._lock:
                ep = int(payload["epoch"])
                state.epoch = ep
                state.train_loss, state.val_loss = payload["train_loss"], payload["val_loss"]
                state.train_acc, state.val_acc = payload["train_acc"], payload["val_acc"]
                state.best_val_acc = max(state.best_val_acc, payload["val_acc"])
                state.elapsed_s = payload["elapsed_s"]
                state.eta_s = (state.elapsed_s / ep) * max(0, cfg.epochs - ep)
                state.progress = ep / float(cfg.epochs)
                state.train_loss_hist.append(payload["train_loss"])
                state.val_loss_hist.append(payload["val_loss"])
                state.train_acc_hist.append(payload["train_acc"])
                state.val_acc_hist.append(payload["val_acc"])

    def _worker() -> None:
        try:
            res = train_cnn(cfg, emit, _StateCancel(state), None)
            with state._lock:
                state.param_count = res.param_count
                if res.cancelled:
                    state.status_msg = "Training cancelled."
                    return
                state.best_val_acc = res.best_val_acc
                state.onnx_size_kb = res.onnx_kb
                state.per_class_rows = res.per_class
                state.confusion_matrix = res.confusion
                state.confusion_classes = res.classes
                state.bench_summary = (
                    f"Val Acc: {res.accuracy * 100:.1f}% ({res.n_val} ROIs) | "
                    f"DNN: {res.ms_per_roi:.2f} ms/ROI | {res.onnx_kb:.1f} KB"
                )
                state.status_msg = res.stop_msg or f"Exported {res.out_onnx} (Best Val Acc {res.best_val_acc * 100:.1f}%)"
        except Exception as exc:
            with state._lock:
                state.status_msg = f"Train err: {exc}"
        finally:
            with state._lock:
                state.training = False

    t = threading.Thread(target=_worker, daemon=True)
    state._thread = t
    t.start()


def deploy_onnx_to_cm5(state: TrainState, root_dir: Path) -> None:
    onnx_p = Path(state.out_onnx.strip())
    if not onnx_p.is_absolute():
        onnx_p = root_dir / onnx_p
    labels_p = onnx_p.with_suffix(".labels.json")
    host = state.cm5_host.strip()
    rdir = state.cm5_dir.strip()

    def _worker() -> None:
        try:
            if not onnx_p.exists():
                with state._lock:
                    state.status_msg = f"Model not found: {onnx_p}"
                return
            with state._lock:
                state.status_msg = f"Deploying {onnx_p.name} to {host}:{rdir}..."
            subprocess.run(
                ["ssh", "-o", "ConnectTimeout=5", "--", host, f"mkdir -p {shlex.quote(rdir)}"],
                check=True, capture_output=True, text=True, timeout=15,
            )
            files = [str(onnx_p)] + ([str(labels_p)] if labels_p.exists() else [])
            subprocess.run(
                ["scp", "-o", "ConnectTimeout=5", "--", *files, f"{host}:{rdir}/"],
                check=True, capture_output=True, text=True, timeout=30,
            )
            with state._lock:
                state.status_msg = f"Deployed {onnx_p.name} to {host}:{rdir}/"
        except Exception as exc:
            with state._lock:
                state.status_msg = f"CM5 deploy err: {exc}"

    threading.Thread(target=_worker, daemon=True).start()


# ---------------------------------------------------------------------------
# Leak-free ONNX wrapper & OpenCV DNN inference helpers
# ---------------------------------------------------------------------------

class OnnxNetWrapper:
    """Thin proxy around cv2.dnn.Net that carries preprocessing metadata without global id() maps."""

    __slots__ = ("net", "preprocess")

    def __init__(self, net: Any, preprocess: str = "gray") -> None:
        self.net = net
        self.preprocess = preprocess

    def __getattr__(self, name: str) -> Any:
        return getattr(self.net, name)


def read_labels_meta(onnx_path: Path) -> dict[str, Any] | None:
    """The sidecar of an ONNX classifier: ``<name>.labels.json`` next to it, else ``labels.json`` (run artifacts store
    ``model.onnx`` + ``labels.json``). Keys: classes, input_size, arch, preprocess. None when there is none."""
    for p in (onnx_path.with_suffix(".labels.json"), onnx_path.with_name("labels.json")):
        if p.is_file():
            try:
                meta = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            return meta if isinstance(meta, dict) else None
    return None


def load_onnx_classifier(onnx_path: Path) -> tuple[OnnxNetWrapper, list[str], int]:
    """Load an exported ONNX classifier + its labels sidecar for OpenCV DNN inference. The wrapper carries the
    sidecar's ``preprocess`` (``gray`` | ``otsu``), which :func:`predict_onnx_sample` applies."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    classes = ["happy", "sad", "neutral", "unknown"]
    input_size = 32
    preprocess = "gray"
    meta = read_labels_meta(onnx_path)
    if meta is not None:
        classes = list(meta.get("classes", classes))
        input_size = int(meta.get("input_size", input_size))
        preprocess = str(meta.get("preprocess", "gray")).lower()
    return OnnxNetWrapper(net, preprocess=preprocess), classes, input_size


def predict_onnx_sample(
    net: Any,
    image_u8: np.ndarray,
    classes: list[str],
    input_size: int,
) -> tuple[str, float, list[tuple[str, float]], float]:
    """Run OpenCV DNN inference on a single uint8 grayscale/BGR image."""
    gray = cv2.cvtColor(image_u8, cv2.COLOR_BGR2GRAY) if image_u8.ndim == 3 else image_u8
    if gray.shape != (input_size, input_size):
        gray = cv2.resize(gray, (input_size, input_size), interpolation=cv2.INTER_AREA)
    if getattr(net, "preprocess", "gray") == "otsu":
        _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    blob = gray.astype(np.float32).reshape(1, 1, input_size, input_size) / 255.0
    t0 = time.perf_counter()
    net.setInput(blob)
    logits = net.forward().reshape(-1).astype(np.float64)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    logits -= float(np.max(logits))
    probs = np.exp(logits)
    probs /= float(np.sum(probs)) + 1e-12
    best_idx = int(np.argmax(probs))
    pred_lbl = classes[best_idx] if best_idx < len(classes) else f"cls{best_idx}"
    pred_conf = float(probs[best_idx])
    per_cls = [(classes[i] if i < len(classes) else f"cls{i}", float(probs[i])) for i in range(len(probs))]
    per_cls.sort(key=lambda kv: kv[1], reverse=True)
    return pred_lbl, pred_conf, per_cls, infer_ms


def evaluate_onnx_on_samples(
    net: Any,
    samples: list[Any],
    classes: list[str],
    input_size: int,
) -> tuple[float, float, list[tuple[int, str, str, float]]]:
    """Evaluate loaded ONNX model across DatasetSample list, returning (acc, avg_ms, errors)."""
    if not samples:
        return 0.0, 0.0, []
    correct = 0
    total_ms = 0.0
    errors: list[tuple[int, str, str, float]] = []
    for s in samples:
        pred_lbl, pred_conf, _probs, dt_ms = predict_onnx_sample(net, s.image_u8, classes, input_size)
        total_ms += dt_ms
        if pred_lbl == s.label:
            correct += 1
        else:
            errors.append((int(s.idx), str(s.label), pred_lbl, pred_conf))
    return correct / len(samples), total_ms / len(samples), errors


def evaluate_onnx_detailed(
    net: Any,
    samples: list[Any],
    classes: list[str],
    input_size: int,
    conf_thresh: float = 0.55,
    on_progress: Callable[[int, int], bool | None] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, ms/ROI, confusion matrix, per-class P/R/F1, and per-sample results.

    ``on_progress(done, total)`` is called after each sample; returning ``False`` stops early (the result then covers
    the samples seen so far and has ``"stopped": True``)."""
    cm_labels = list(classes)
    for s in samples:
        if s.label not in cm_labels:
            cm_labels.append(str(s.label))
    lbl_to_i = {c: i for i, c in enumerate(cm_labels)}
    n_cls = len(cm_labels)
    cm = [[0] * n_cls for _ in range(n_cls)]

    sample_results: dict[int, tuple[str, float, bool]] = {}
    errors: list[tuple[int, str, str, float]] = []
    correct = 0
    low_conf = 0
    total_ms = 0.0

    stopped = False
    seen = 0
    for s in samples:
        if on_progress is not None and on_progress(seen, len(samples)) is False:
            stopped = True
            break
        seen += 1
        pred_lbl, pred_conf, _probs, dt_ms = predict_onnx_sample(net, s.image_u8, classes, input_size)
        total_ms += dt_ms
        is_ok = pred_lbl == s.label
        if is_ok:
            correct += 1
        else:
            errors.append((int(s.idx), str(s.label), pred_lbl, pred_conf))
        if pred_conf < conf_thresh:
            low_conf += 1
        sample_results[int(s.idx)] = (pred_lbl, pred_conf, is_ok)
        ti = lbl_to_i.get(str(s.label))
        pi = lbl_to_i.get(pred_lbl)
        if ti is not None and pi is not None:
            cm[ti][pi] += 1

    per_class: list[dict[str, Any]] = []
    for i, cname in enumerate(cm_labels):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n_cls) if r != i)
        fn = sum(cm[i][c] for c in range(n_cls) if c != i)
        sup = sum(cm[i])
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class.append({
            "class": cname,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": sup,
        })

    n = seen
    return {
        "stopped": stopped,
        "accuracy": (correct / n) if n else 0.0,
        "avg_ms": (total_ms / n) if n else 0.0,
        "total": n,
        "low_conf_count": low_conf,
        "cm_labels": cm_labels,
        "cm_matrix": cm,
        "per_class": per_class,
        "sample_results": sample_results,
        "errors": errors,
    }


def perturb_image_for_test(
    image_u8: np.ndarray,
    noise_sigma: float = 0.0,
    brightness_delta: float = 0.0,
    blur_k: int = 0,
    h_flip: bool = False,
    rot_deg: float = 0.0,
) -> np.ndarray:
    """Apply interactive perturbations to a grayscale uint8 ROI for ONNX robustness testing."""
    out = cv2.cvtColor(image_u8, cv2.COLOR_BGR2GRAY) if image_u8.ndim == 3 else image_u8.copy()
    h, w = out.shape[:2]
    if h_flip:
        out = cv2.flip(out, 1)
    if abs(rot_deg) > 0.5:
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(rot_deg), 1.0)
        out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if blur_k >= 3:
        k = blur_k if blur_k % 2 == 1 else blur_k + 1
        out = cv2.GaussianBlur(out, (k, k), 0.0)
    if abs(brightness_delta) > 0.5 or noise_sigma > 0.1:
        f = out.astype(np.float32) + float(brightness_delta)
        if noise_sigma > 0.1:
            rng = np.random.default_rng(42)
            f = f + rng.normal(0.0, float(noise_sigma), f.shape).astype(np.float32)
        out = np.clip(f, 0.0, 255.0).astype(np.uint8)
    return out
