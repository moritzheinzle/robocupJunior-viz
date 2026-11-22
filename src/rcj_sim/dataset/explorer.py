"""Dataset explorer core (no UI state): load a dataset directory, filter/page its samples, batch relabel/delete.

A dataset directory holds ``metadata.jsonl`` (one JSON object per sample with at least ``file`` and ``label``),
the PNGs it points to (``<label>/<name>.png``) and/or a ``dataset.npz`` (``images`` + ``labels``). Images are read
at their **native** size (a 64x64 dataset stays 64x64; there is no forced resize anywhere). Sample ids are the
positions in ``metadata.jsonl``; they shift after a delete, so every mutation takes an optional ``rev`` that the
caller got from the last read and is refused when the dataset changed in between.

Mutations keep ``metadata.jsonl``, the PNG tree and ``dataset.npz`` consistent (npz rows are in metadata order;
if the images do not share one shape the npz cannot represent them and is removed). Files are written through a
temp file + ``os.replace``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

META_FILE = "metadata.jsonl"
NPZ_FILE = "dataset.npz"
MAX_LABEL_LEN = 64
_BAD_LABEL = re.compile(r"[\\/\x00-\x1f]")


class DatasetError(ValueError):
    """Bad request (unknown sample id, invalid label, ...)."""


class DatasetNotFound(DatasetError):
    pass


class StaleRevision(DatasetError):
    """The dataset changed since the caller read it (the ``rev`` does not match)."""


def validate_label(label: str) -> str:
    lbl = label.strip()
    if not lbl or len(lbl) > MAX_LABEL_LEN or _BAD_LABEL.search(lbl) or lbl.startswith(".") or ".." in lbl:
        raise DatasetError(f"invalid label {label!r}")
    return lbl


def _write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_npz_atomic(path: Path, images: np.ndarray, labels: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, images=images, labels=labels)
    os.replace(tmp, path)


def read_gray(path: Path) -> np.ndarray | None:
    """One PNG as uint8 grayscale at its native size."""
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def stack_or_none(images: list[np.ndarray]) -> np.ndarray | None:
    """``np.stack`` when all images share one shape, else None (a ragged set cannot live in one npz array)."""
    if not images or any(im.shape != images[0].shape for im in images):
        return None
    return np.stack(images, axis=0)


def write_dataset_files(
    ds_path: Path, meta_lines: list[str], images: list[np.ndarray], labels: list[str], *, write_meta: bool = True
) -> None:
    """(Re)write ``metadata.jsonl`` and ``dataset.npz`` (removed when empty or when image shapes differ)."""
    if not ds_path.exists():
        return
    if write_meta:
        _write_text_atomic(ds_path / META_FILE, "\n".join(meta_lines) + ("\n" if meta_lines else ""))
    stacked = stack_or_none(images)
    if stacked is not None:
        _write_npz_atomic(ds_path / NPZ_FILE, stacked, np.array(labels))
    else:
        (ds_path / NPZ_FILE).unlink(missing_ok=True)


def atlas_png(images: list[np.ndarray], cell: int, cols: int) -> tuple[bytes, int, int]:
    """Tile ``images`` (grayscale) into one PNG of ``cols`` columns with ``cell`` x ``cell`` px cells.

    Each image is fitted into its cell keeping the aspect ratio (nearest when enlarging so pixels stay crisp,
    area when shrinking). Returns ``(png bytes, width, height)``."""
    n = len(images)
    cols = max(1, min(cols, max(n, 1)))
    rows = max(1, math.ceil(n / cols))
    sheet = np.zeros((rows * cell, cols * cell), dtype=np.uint8)
    for i, im in enumerate(images):
        h, w = im.shape[:2]
        scale = cell / max(h, w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        interp = cv2.INTER_NEAREST if scale >= 1.0 else cv2.INTER_AREA
        small = im if (nh, nw) == (h, w) else cv2.resize(im, (nw, nh), interpolation=interp)
        r, c = divmod(i, cols)
        y0, x0 = r * cell + (cell - nh) // 2, c * cell + (cell - nw) // 2
        sheet[y0 : y0 + nh, x0 : x0 + nw] = small
    ok, buf = cv2.imencode(".png", sheet)
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes(), sheet.shape[1], sheet.shape[0]


@dataclass
class DatasetSummary:
    name: str
    rev: str
    count: int
    classes: dict[str, int]
    size: tuple[int, int] | None  # (height, width) of the first image
    bytes: int
    has_npz: bool
    has_metadata: bool
    modified: float


@dataclass
class Dataset:
    """In-memory index of one dataset directory (metadata only; images are read on demand)."""

    path: Path
    records: list[dict[str, Any]] = field(default_factory=list)
    npz_only: bool = False
    _npz: tuple[np.ndarray, np.ndarray] | None = None  # (images, labels) cache for npz-only datasets
    _size: tuple[int, int] | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    # -- loading ---------------------------------------------------------------------------------------------

    @classmethod
    def load(cls, path: Path) -> Dataset:
        path = Path(path)
        if not path.is_dir():
            raise DatasetNotFound(f"no dataset {path.name!r}")
        meta, npz = path / META_FILE, path / NPZ_FILE
        if meta.is_file():
            recs: list[dict[str, Any]] = []
            for ln in meta.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    m = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(m, dict) and "file" in m and "label" in m:
                    recs.append(m)
            return cls(path, recs)
        if npz.is_file():
            with np.load(npz) as d:
                labels = [str(x) for x in d["labels"]]
            return cls(path, [{"file": f"npz#{i}", "label": lb} for i, lb in enumerate(labels)], npz_only=True)
        raise DatasetNotFound(f"{path.name!r} has no {META_FILE} or {NPZ_FILE}")

    @property
    def name(self) -> str:
        return self.path.name

    def __len__(self) -> int:
        return len(self.records)

    @property
    def rev(self) -> str:
        """Changes whenever the dataset files are rewritten (metadata, else npz)."""
        f = self.path / (NPZ_FILE if self.npz_only else META_FILE)
        try:
            st = f.stat()
            return f"{st.st_mtime_ns:x}-{st.st_size:x}-{len(self.records)}"
        except OSError:
            return "0"

    def class_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(str(r["label"]) for r in self.records).items()))

    def _npz_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if self._npz is None:
            with np.load(self.path / NPZ_FILE) as d:
                self._npz = (d["images"], d["labels"])
        return self._npz

    # -- reading ---------------------------------------------------------------------------------------------

    def image(self, idx: int) -> np.ndarray:
        """Grayscale uint8 image of sample ``idx`` at its native size."""
        if not 0 <= idx < len(self.records):
            raise DatasetError(f"sample id {idx} out of range")
        if self.npz_only:
            return np.asarray(self._npz_arrays()[0][idx])
        im = read_gray(self.path / str(self.records[idx]["file"]))
        if im is None:
            raise DatasetNotFound(f"image file of sample {idx} is missing")
        return im

    def size(self) -> tuple[int, int] | None:
        if self._size is None:
            for i in range(min(len(self.records), 8)):  # skip over a few missing files
                try:
                    self._size = tuple(int(x) for x in self.image(i).shape[:2])  # type: ignore[assignment]
                    break
                except DatasetError:
                    continue
        return self._size

    def disk_bytes(self) -> int:
        total = 0
        for root, _dirs, files in os.walk(self.path):
            for f in files:
                try:
                    total += os.stat(os.path.join(root, f)).st_size
                except OSError:
                    pass
        return total

    def summary(self) -> DatasetSummary:
        meta = self.path / (NPZ_FILE if self.npz_only else META_FILE)
        try:
            mod = meta.stat().st_mtime
        except OSError:
            mod = 0.0
        return DatasetSummary(
            name=self.name,
            rev=self.rev,
            count=len(self.records),
            classes=self.class_counts(),
            size=self.size(),
            bytes=self.disk_bytes(),
            has_npz=(self.path / NPZ_FILE).is_file(),
            has_metadata=not self.npz_only,
            modified=mod,
        )

    def select(self, classes: list[str] | None = None, q: str | None = None) -> list[int]:
        """Sample ids matching the class filter (any of ``classes``) and the text query (case-insensitive substring of
        label, file, victim id or subtype)."""
        wanted = set(classes) if classes else None
        needle = q.strip().lower() if q else ""
        out: list[int] = []
        for i, r in enumerate(self.records):
            if wanted is not None and str(r["label"]) not in wanted:
                continue
            if needle:
                hay = " ".join(str(r.get(k, "")) for k in ("label", "file", "victim_id", "subtype")).lower()
                if needle not in hay:
                    continue
            out.append(i)
        return out

    # -- mutation --------------------------------------------------------------------------------------------

    def _check(self, ids: list[int], rev: str | None) -> list[int]:
        if rev is not None and rev != self.rev:
            raise StaleRevision("dataset changed since it was read; reload and retry")
        uniq = sorted(set(int(i) for i in ids))
        if not uniq:
            raise DatasetError("no sample ids given")
        if uniq[0] < 0 or uniq[-1] >= len(self.records):
            raise DatasetError(f"sample id out of range (0..{len(self.records) - 1})")
        return uniq

    def relabel(self, ids: list[int], label: str, *, rev: str | None = None) -> int:
        """Set ``label`` on the samples ``ids`` (moves their PNGs to ``<label>/``); returns how many changed."""
        lbl = validate_label(label)
        with self._lock:
            uniq = self._check(ids, rev)
            changed = 0
            for i in uniq:
                r = self.records[i]
                if str(r["label"]) == lbl:
                    continue
                if not self.npz_only:
                    old = self.path / str(r["file"])
                    name = Path(str(r["file"])).name
                    new_rel = f"{lbl}/{name}"
                    new = self.path / new_rel
                    if old.exists() and old != new:
                        new.parent.mkdir(parents=True, exist_ok=True)
                        n = 1
                        while new.exists():  # never overwrite another sample's file
                            new_rel = f"{lbl}/{Path(name).stem}_{n}{Path(name).suffix}"
                            new = self.path / new_rel
                            n += 1
                        old.replace(new)
                        r["file"] = new_rel
                r["label"] = lbl
                changed += 1
            if changed:
                self._persist(deleted=set())
            return changed

    def delete(self, ids: list[int], *, rev: str | None = None) -> int:
        with self._lock:
            uniq = self._check(ids, rev)
            gone = set(uniq)
            if not self.npz_only:
                for i in uniq:
                    (self.path / str(self.records[i]["file"])).unlink(missing_ok=True)
            self._persist(deleted=gone)
            return len(uniq)

    def _persist(self, deleted: set[int]) -> None:
        """Write metadata + npz for the current ``records`` (rows listed in ``deleted`` are dropped first)."""
        old_records = self.records
        keep = [i for i in range(len(old_records)) if i not in deleted]
        labels = [str(old_records[i]["label"]) for i in keep]
        new_records = [old_records[i] for i in keep]
        if self.npz_only:
            imgs_all, _ = self._npz_arrays()
            images = np.asarray(imgs_all)[keep] if keep else imgs_all[:0]
            self._npz = (images, np.array(labels))
            for n, r in enumerate(new_records):
                r["file"] = f"npz#{n}"
            self.records = new_records
            if keep:
                _write_npz_atomic(self.path / NPZ_FILE, images, np.array(labels))
            else:
                (self.path / NPZ_FILE).unlink(missing_ok=True)
            return
        images_list = self._images_for_npz(old_records, keep)
        self.records = new_records
        meta_lines = [json.dumps(r) for r in new_records]
        _write_text_atomic(self.path / META_FILE, "\n".join(meta_lines) + ("\n" if meta_lines else ""))
        stacked = stack_or_none(images_list) if len(images_list) == len(new_records) else None
        if stacked is not None:
            _write_npz_atomic(self.path / NPZ_FILE, stacked, np.array(labels))
        else:
            (self.path / NPZ_FILE).unlink(missing_ok=True)

    def _images_for_npz(self, old_records: list[dict[str, Any]], keep: list[int]) -> list[np.ndarray]:
        """Images (native size) of the kept rows in metadata order: reuse the npz when it matches, else the PNGs."""
        npz = self.path / NPZ_FILE
        if npz.is_file():
            try:
                with np.load(npz) as d:
                    imgs = d["images"]
                if len(imgs) == len(old_records):
                    return [imgs[i] for i in keep]
            except Exception:  # noqa: BLE001 - corrupt npz: rebuild from the PNGs
                pass
        out: list[np.ndarray] = []
        for i in keep:
            r = old_records[i]
            im = read_gray(self.path / str(r["file"]))
            if im is not None:
                out.append(im)
        return out


# -- directory level helpers ---------------------------------------------------------------------------------------


def is_dataset_dir(p: Path) -> bool:
    return p.is_dir() and not p.name.startswith(".") and ((p / META_FILE).is_file() or (p / NPZ_FILE).is_file())


def list_dataset_dirs(root: Path) -> list[Path]:
    """Dataset directories directly under ``root`` (``presets`` and dot-directories are skipped)."""
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir() if is_dataset_dir(p))


def metadata_hash(ds_path: Path) -> str:
    f = ds_path / META_FILE
    if not f.is_file():
        f = ds_path / NPZ_FILE
    if not f.is_file():
        return ""
    h = hashlib.sha1()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def preview_ids(ds: Dataset, n: int = 64) -> list[int]:
    """Up to ``n`` ids spread round-robin over the classes (every class shows up in a small preview)."""
    by: dict[str, list[int]] = {}
    for i, r in enumerate(ds.records):
        by.setdefault(str(r["label"]), []).append(i)
    picks: list[int] = []
    k = 0
    while len(picks) < n and any(k < len(v) for v in by.values()):
        for v in by.values():
            if k < len(v) and len(picks) < n:
                picks.append(v[k])
        k += 1
    return sorted(set(picks))


class DatasetStore:
    """Caches :class:`Dataset` indexes by name for a ``datasets/`` root (thread-safe; reloads on ``rev`` change)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._cache: dict[str, Dataset] = {}
        self._lock = threading.Lock()

    def path(self, name: str) -> Path:
        if not name or name.startswith(".") or "/" in name or "\\" in name or ".." in name:
            raise DatasetNotFound(f"no dataset {name!r}")
        return self.root / name

    def get(self, name: str) -> Dataset:
        p = self.path(name)
        with self._lock:
            ds = self._cache.get(name)
            if ds is not None:
                f = p / (NPZ_FILE if ds.npz_only else META_FILE)
                if f.is_file() and ds.rev == Dataset(p, ds.records, ds.npz_only).rev:
                    return ds
            ds = Dataset.load(p)
            self._cache[name] = ds
            return ds

    def forget(self, name: str | None = None) -> None:
        with self._lock:
            if name is None:
                self._cache.clear()
            else:
                self._cache.pop(name, None)

    def list(self) -> list[DatasetSummary]:
        out: list[DatasetSummary] = []
        for p in list_dataset_dirs(self.root):
            try:
                out.append(self.get(p.name).summary())
            except DatasetError:
                continue
        return out
