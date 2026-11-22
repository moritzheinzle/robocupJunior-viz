"""Read-side helpers for the runs API: artifact listing/resolution, metric scans, compare. Blocking; call off the loop."""

from __future__ import annotations

import copy
import json
import mimetypes
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

MAX_ARTIFACTS = 5000
MAX_METRIC_ROWS = 200_000
X_KEYS = ("epoch", "generation", "step")
DEFAULT_EVENT = "default"  # rows without an ``event`` field (eval rows, demo jobs)

_EXTRA_TYPES = {
    ".onnx": "application/octet-stream",
    ".npz": "application/octet-stream",
    ".jsonl": "application/x-ndjson",
    ".json": "application/json",
    ".log": "text/plain",
    ".hpp": "text/plain",
    ".cpp": "text/plain",
    ".md": "text/plain",
    ".webp": "image/webp",
}
# Types a browser would execute or render with scripting in our origin: always downloaded, never shown inline.
_ACTIVE_TYPES = {"text/html", "application/xhtml+xml", "image/svg+xml", "text/javascript", "application/javascript", "text/xml", "application/xml"}
_ACTIVE_EXT = {".html", ".htm", ".xhtml", ".svg", ".svgz", ".js", ".mjs", ".xml", ".xsl", ".xslt"}


def media_type(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext in _EXTRA_TYPES:
        return _EXTRA_TYPES[ext]
    return mimetypes.guess_type(name)[0] or "application/octet-stream"


def is_active_content(name: str) -> bool:
    return Path(name).suffix.lower() in _ACTIVE_EXT or media_type(name) in _ACTIVE_TYPES


class BadArtifactPath(ValueError):
    pass


def resolve_artifact(artifacts_dir: Path, rel: str) -> Path | None:
    """Existing regular file ``rel`` inside ``artifacts_dir`` (symlinks resolved), or None if not there.

    Raises :class:`BadArtifactPath` for syntactically unsafe paths (``..``, absolute, backslash, NUL, empty parts)."""
    if not rel or "\x00" in rel or "\\" in rel or rel.startswith("/"):
        raise BadArtifactPath("invalid artifact path")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise BadArtifactPath("invalid artifact path")
    root = artifacts_dir.resolve()
    try:
        p = (root / rel).resolve()
    except (OSError, RuntimeError):
        return None
    if not p.is_relative_to(root) or p == root or not p.is_file():
        return None
    return p


def list_artifacts(artifacts_dir: Path, limit: int = MAX_ARTIFACTS) -> tuple[list[dict[str, Any]], bool]:
    """``(items, truncated)`` with name (posix, relative), size and media type; symlinks leaving the directory are skipped."""
    out: list[dict[str, Any]] = []
    if not artifacts_dir.is_dir():
        return out, False
    root = artifacts_dir.resolve()
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            entries = sorted(d.iterdir())
        except OSError:
            continue
        for e in entries:
            try:
                r = e.resolve()
                if not r.is_relative_to(root):
                    continue
                if r.is_dir():
                    if not e.is_symlink():
                        stack.append(e)
                elif r.is_file():
                    if len(out) >= limit:
                        return sorted(out, key=lambda a: a["name"]), True
                    name = e.relative_to(root).as_posix()
                    out.append({"name": name, "size": r.stat().st_size, "media_type": media_type(name)})
            except OSError:
                continue
    return sorted(out, key=lambda a: a["name"]), False


def iter_metric_rows(run_dir: Path, limit: int = MAX_METRIC_ROWS):
    """Complete, valid JSON-object lines of ``metrics.jsonl`` (torn trailing line, corrupt and non-object lines skipped)."""
    path = run_dir / "metrics.jsonl"
    try:
        f = open(path, encoding="utf-8", errors="replace")  # noqa: SIM115
    except OSError:
        return
    n = 0
    with f:
        for raw in f:
            if not raw.endswith("\n"):
                break
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row
                n += 1
                if n >= limit:
                    break


def _event(row: dict[str, Any]) -> str:
    ev = row.get("event")
    return ev if isinstance(ev, str) and ev else DEFAULT_EVENT


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v not in (float("inf"), float("-inf"))


def metrics_info(run_dir: Path) -> dict[str, Any]:
    """Row count, keys and events. Cached on the file's size and mtime: the run detail is polled while a job runs."""
    try:
        st = (run_dir / "metrics.jsonl").stat()
    except OSError:
        return {"rows": 0, "keys": [], "events": {}}
    return copy.deepcopy(_scan_metrics(run_dir, st.st_size, st.st_mtime_ns))


@lru_cache(maxsize=64)
def _scan_metrics(run_dir: Path, _size: int, _mtime_ns: int) -> dict[str, Any]:
    rows = 0
    keys: set[str] = set()
    events: Counter[str] = Counter()
    for row in iter_metric_rows(run_dir):
        rows += 1
        events[_event(row)] += 1
        keys.update(k for k in row if k not in ("t", "event"))
    return {"rows": rows, "keys": sorted(keys), "events": dict(events)}


# -- compare --------------------------------------------------------------------------------------------------------


def flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Nested dicts to ``{"a.b.c": leaf}``; lists and scalars are leaves, empty dicts are leaves too."""
    out: dict[str, Any] = {}
    if isinstance(obj, dict) and obj:
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif prefix:
        out[prefix] = obj
    return out


def config_diff(configs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    flat = {rid: flatten(c) for rid, c in configs.items()}
    paths = sorted({p for f in flat.values() for p in f})
    out = []
    for p in paths:
        present = {rid: p in f for rid, f in flat.items()}
        values = {rid: f.get(p) for rid, f in flat.items()}
        vals = [json.dumps(v, sort_keys=True, default=str) for rid, v in values.items() if present[rid]]
        equal = all(present.values()) and len(set(vals)) == 1
        out.append({"path": p, "equal": equal, "present": present, "values": values})
    return out


def _downsample_idx(n: int, max_points: int) -> list[int]:
    if n <= max_points:
        return list(range(n))
    step = (n - 1) / (max_points - 1)
    return sorted({round(i * step) for i in range(max_points)})


def aligned_metrics(
    run_dirs: dict[str, Path], x: str | None, event: str | None, max_points: int
) -> dict[str, Any]:
    per_run: dict[str, list[dict[str, Any]]] = {}
    events: dict[str, dict[str, int]] = {}
    for rid, d in run_dirs.items():
        rows = list(iter_metric_rows(d))
        per_run[rid] = rows
        events[rid] = dict(Counter(_event(r) for r in rows))
    if event is None:
        score: Counter[str] = Counter()
        for ev_counts in events.values():
            for ev, c in ev_counts.items():
                score[ev] += 1_000_000 + c  # most runs first, then most rows
        event = score.most_common(1)[0][0] if score else DEFAULT_EVENT
    sel = {rid: [r for r in rows if _event(r) == event] for rid, rows in per_run.items()}
    if x is None:
        x = next((k for k in X_KEYS if any(_is_num(r.get(k)) for rows in sel.values() for r in rows)), "index")
    # per run: x value -> row (last write wins on duplicates)
    by_x: dict[str, dict[float, dict[str, Any]]] = {}
    for rid, rows in sel.items():
        m: dict[float, dict[str, Any]] = {}
        for i, r in enumerate(rows):
            xv = i if x == "index" else r.get(x)
            if _is_num(xv):
                m[xv] = r
        by_x[rid] = m
    xs = sorted({xv for m in by_x.values() for xv in m})
    total_points = len(xs)
    xs = [xs[i] for i in _downsample_idx(len(xs), max_points)]
    keys = sorted(
        {k for m in by_x.values() for r in m.values() for k, v in r.items() if _is_num(v) and k not in ("t", x)}
    )
    series = {
        k: {rid: [(m[xv].get(k) if xv in m and _is_num(m[xv].get(k)) else None) for xv in xs] for rid, m in by_x.items()}
        for k in keys
    }
    return {
        "x_key": x,
        "event": event,
        "events": events,
        "x": xs,
        "total_points": total_points,
        "downsampled": total_points > len(xs),
        "series": series,
    }
