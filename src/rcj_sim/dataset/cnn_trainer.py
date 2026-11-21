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
import subprocess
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
    """Export trained CNN to ONNX (dynamic batch) and sidecar labels JSON, verified with cv2.dnn."""
    import torch

    model_cpu = model.to("cpu").eval()
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 1, input_size, input_size, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(out_onnx),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )
    labels_path = out_onnx.with_suffix(".labels.json")
    labels_path.write_text(
        json.dumps(
            {"classes": classes, "input_size": int(input_size), "arch": arch, "preprocess": preprocess},
            indent=2,
        ),
        encoding="utf-8",
    )
    net = cv2.dnn.readNetFromONNX(str(out_onnx))
    net.setInput(np.zeros((1, 1, input_size, input_size), dtype=np.float32))
    out = net.forward()
    if out.shape[-1] != len(classes):
        raise RuntimeError(f"ONNX output shape mismatch: {out.shape} vs {len(classes)} classes")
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


def start_cnn_training(state: TrainState, root_dir: Path) -> None:
    with state._lock:
        if state.training:
            return
        state.training = True
        state.cancel_requested = False
        state.progress = 0.0
        state.epoch = 0
        state.train_loss = 0.0
        state.val_loss = 0.0
        state.train_acc = 0.0
        state.val_acc = 0.0
        state.best_val_acc = 0.0
        state.elapsed_s = 0.0
        state.eta_s = 0.0
        state.param_count = 0
        state.onnx_size_kb = 0.0
        state.per_class_rows.clear()
        state.train_loss_hist.clear()
        state.val_loss_hist.clear()
        state.train_acc_hist.clear()
        state.val_acc_hist.clear()
        state.confusion_matrix.clear()
        state.confusion_classes.clear()
        state.bench_summary = ""
        state.status_msg = "Loading dataset..."

        ds_dir = Path(state.dataset_dir.strip())
        if not ds_dir.is_absolute():
            ds_dir = root_dir / ds_dir
        out_onnx = Path(state.out_onnx.strip())
        if not out_onnx.is_absolute():
            out_onnx = root_dir / out_onnx
        in_sz = state.input_size
        arch_spec = get_model_spec(state.arch_idx)
        arch_name = arch_spec.key
        prep_name = "otsu" if state.preprocess_idx == 1 else "gray"
        cfg_epochs = max(1, int(state.epochs))
        cfg_batch = max(8, int(state.batch_size))
        cfg_lr = float(state.lr)
        cfg_aug = bool(state.augment)
        cfg_real_cam_aug = bool(state.real_cam_aug)
        cfg_class_weights = bool(state.use_class_weights)
        cfg_patience = int(state.early_stop_patience)
        cfg_num_workers = state.num_workers

    def _worker() -> None:
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader

            x, y, classes = load_dataset_arrays(ds_dir, input_size=in_sz, preprocess=prep_name)
            tr_idx, va_idx = _stratified_split(y, val_frac=0.2, seed=42)
            tr_ds = _ArrayDataset(
                x[tr_idx], y[tr_idx],
                augment=cfg_aug,
                real_cam_aug=cfg_real_cam_aug,
                seed=42,
            )
            va_ds = _ArrayDataset(x[va_idx], y[va_idx], augment=False)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if cfg_num_workers is not None:
                n_workers = max(0, int(cfg_num_workers))
            else:
                n_workers = min(4, os.cpu_count() or 1) if len(tr_ds) >= 512 else 0

            dl_kwargs: dict[str, Any] = {
                "batch_size": cfg_batch,
                "num_workers": n_workers,
                "pin_memory": device.type == "cuda",
            }
            if n_workers > 0:
                dl_kwargs["multiprocessing_context"] = "spawn"

            tr_loader = DataLoader(tr_ds, shuffle=True, **dl_kwargs)
            va_loader = DataLoader(va_ds, shuffle=False, **dl_kwargs)

            model = arch_spec.builder(len(classes), in_sz).to(device)
            param_count = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=cfg_lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg_epochs)
            weight_t: torch.Tensor | None = None
            if cfg_class_weights and len(classes) > 1:
                counts = np.bincount(y[tr_idx], minlength=len(classes)).astype(np.float32)
                counts = np.maximum(counts, 1.0)
                w = counts.sum() / (len(classes) * counts)
                w = np.clip(w, 0.3, 4.0)
                weight_t = torch.from_numpy(w).to(device)
            crit = nn.CrossEntropyLoss(weight=weight_t, label_smoothing=0.05)

            best_state: dict[str, torch.Tensor] | None = None
            best_val_acc = 0.0
            no_imp = 0
            t_start = time.perf_counter()
            with state._lock:
                state.param_count = param_count
                state.status_msg = f"Training {arch_name} on {device.type.upper()} ({len(tr_idx)} train / {len(va_idx)} val)..."

            for ep in range(1, cfg_epochs + 1):
                if state.cancel_requested:
                    with state._lock:
                        state.status_msg = "Training cancelled."
                    return
                model.train()
                loss_sum = 0.0
                tr_corr = 0
                n_tr = 0
                for xb, yb in tr_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = crit(logits, yb)
                    loss.backward()
                    opt.step()
                    loss_sum += float(loss.item()) * len(yb)
                    tr_corr += int((logits.argmax(dim=1) == yb).sum().item())
                    n_tr += len(yb)
                sched.step()

                model.eval()
                val_loss_sum = 0.0
                correct = 0
                total_v = 0
                with torch.no_grad():
                    for xb, yb in va_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        v_logits = model(xb)
                        val_loss_sum += float(crit(v_logits, yb).item()) * len(yb)
                        correct += int((v_logits.argmax(dim=1) == yb).sum().item())
                        total_v += len(yb)

                tr_loss = loss_sum / max(n_tr, 1)
                va_loss = val_loss_sum / max(total_v, 1)
                tr_acc = tr_corr / max(n_tr, 1)
                va_acc = correct / max(total_v, 1)
                elapsed = time.perf_counter() - t_start

                early_stop_msg: str | None = None
                if va_acc > best_val_acc + 1e-4:
                    best_val_acc = va_acc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if best_state is None:
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if cfg_patience > 0 and no_imp >= cfg_patience:
                        early_stop_msg = f"Early-stopped at epoch {ep} (Best Val {best_val_acc*100:.1f}%)"

                with state._lock:
                    state.epoch = ep
                    state.train_loss = tr_loss
                    state.val_loss = va_loss
                    state.train_acc = tr_acc
                    state.val_acc = va_acc
                    state.best_val_acc = best_val_acc
                    state.elapsed_s = elapsed
                    state.eta_s = (elapsed / ep) * max(0, cfg_epochs - ep)
                    state.progress = ep / float(cfg_epochs)
                    state.train_loss_hist.append(tr_loss)
                    state.val_loss_hist.append(va_loss)
                    state.train_acc_hist.append(tr_acc)
                    state.val_acc_hist.append(va_acc)
                    if early_stop_msg is not None:
                        state.status_msg = early_stop_msg

                if early_stop_msg is not None:
                    break

            if best_state is not None:
                model.load_state_dict(best_state)
            export_tiny_cnn_onnx(model, out_onnx, classes, in_sz, arch=arch_name, preprocess=prep_name)
            onnx_kb = out_onnx.stat().st_size / 1024.0 if out_onnx.exists() else 0.0
            bench = benchmark_onnx_on_arrays(out_onnx, x[va_idx], y[va_idx], classes, in_sz)
            with state._lock:
                state.onnx_size_kb = onnx_kb
                state.per_class_rows = bench["per_class"]
                state.confusion_matrix = bench["confusion"]
                state.confusion_classes = bench["classes"]
                state.bench_summary = (
                    f"Val Acc: {bench['accuracy']*100:.1f}% ({bench['n']} ROIs) | "
                    f"DNN: {bench['ms_per_roi']:.2f} ms/ROI | {onnx_kb:.1f} KB"
                )
                state.status_msg = f"Exported {out_onnx} (Best Val Acc {best_val_acc*100:.1f}%)"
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


def load_onnx_classifier(onnx_path: Path) -> tuple[OnnxNetWrapper, list[str], int]:
    """Load an exported ONNX classifier + sidecar .labels.json for OpenCV DNN inference."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    classes = ["happy", "sad", "neutral", "unknown"]
    input_size = 32
    preprocess = "gray"
    labels_p = onnx_path.with_suffix(".labels.json")
    if labels_p.is_file():
        meta = json.loads(labels_p.read_text(encoding="utf-8"))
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
) -> dict[str, Any]:
    """Compute accuracy, ms/ROI, confusion matrix, per-class P/R/F1, and per-sample results."""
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

    for s in samples:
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

    n = len(samples)
    return {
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
