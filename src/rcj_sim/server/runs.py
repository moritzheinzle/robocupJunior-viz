"""Runs store: ``runs/<timestamp>_<kind>_<rand4>/`` directories (plan section 1.3).

Layout of one run::

    run.json       RunRecord (rewritten atomically on every change)
    metrics.jsonl  append-only, one JSON object per line (safe to append from any process)
    events.log     job log, one line per entry
    artifacts/     files produced by the run

The store keeps an in-memory index built by scanning ``run.json`` files at startup and updated on every write.
:func:`append_metric` / :func:`append_log` work on a bare run directory so a child process can use them without
a store. (The job manager's pump thread is the single writer for process jobs, see ``jobs.py``.)
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .topics import TopicBus

log = logging.getLogger(__name__)

RunStatus = Literal["running", "succeeded", "failed", "cancelled"]
_ID_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789"


class GitInfo(BaseModel):
    sha: str = "unknown"
    dirty: bool = False


class RunRecord(BaseModel):
    id: str
    kind: str
    name: str = ""
    status: RunStatus = "running"
    created: float
    ended: float | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    parents: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    git: GitInfo = Field(default_factory=GitInfo)
    inputs: dict[str, Any] = Field(default_factory=dict)


REPO_ROOT = Path(__file__).resolve().parents[3]


def git_info(cwd: Path | None = None) -> GitInfo:
    """Git sha/dirty flag of the source checkout (not of the runs dir, which may live outside the repo)."""
    cwd = cwd or REPO_ROOT
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5, check=False
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
        return GitInfo(sha=sha or "unknown", dirty=bool(dirty))
    except Exception:  # noqa: BLE001
        return GitInfo()


def _write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_metric(run_dir: Path, **kv: Any) -> dict[str, Any]:
    """Append one metric line (a single ``write`` on an ``O_APPEND`` file: atomic enough across processes)."""
    entry = {"t": time.time(), **kv}
    line = json.dumps(entry, default=str, separators=(",", ":")) + "\n"
    with open(Path(run_dir) / "metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(line)
    return entry


def append_log(run_dir: Path, line: str, level: str = "info") -> None:
    with open(Path(run_dir) / "events.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {level} {line}\n")


def read_metrics(run_dir: Path, since: int = 0) -> tuple[list[dict[str, Any]], int]:
    """Metric lines ``[since:]`` and the next offset. A torn trailing line is left for the next read."""
    path = Path(run_dir) / "metrics.jsonl"
    if not path.exists():
        return [], since
    out: list[dict[str, Any]] = []
    n = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            if not raw.endswith("\n"):
                break
            n += 1
            if n <= since:
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                log.warning("skipping corrupt metrics line %d in %s", n, path)
                continue
            if isinstance(row, dict):
                out.append(row)
            else:
                log.warning("skipping non-object metrics line %d in %s", n, path)
    return out, max(n, since)


class RunHandle:
    """Write access to one run. Thread-safe."""

    def __init__(self, store: RunStore, run_id: str) -> None:
        self._store = store
        self.id = run_id
        self.dir = store.root / run_id
        self.artifacts_dir = self.dir / "artifacts"

    @property
    def record(self) -> RunRecord:
        return self._store.get(self.id)

    def write_json(self, name: str, obj: Any) -> Path:
        """Write ``obj`` as JSON into ``artifacts/<name>``."""
        p = self._artifact_path(name)
        _write_json_atomic(p, obj)
        return p

    def add_artifact(self, src: Path | str | bytes, name: str | None = None) -> Path:
        """Copy a file (or write bytes, which need ``name``) into ``artifacts/``."""
        if isinstance(src, bytes):
            if not name:
                raise ValueError("name is required when adding bytes")
            p = self._artifact_path(name)
            p.write_bytes(src)
            return p
        src = Path(src)
        p = self._artifact_path(name or src.name)
        shutil.copy2(src, p)
        return p

    def _artifact_path(self, name: str) -> Path:
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise ValueError(f"bad artifact name {name!r}")
        p = self.artifacts_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def metric(self, **kv: Any) -> None:
        entry = append_metric(self.dir, **kv)
        self._store._publish_metric(self.id, entry)

    def log(self, line: str, level: str = "info") -> None:
        append_log(self.dir, line, level)

    def update(self, **fields: Any) -> RunRecord:
        """Merge ``config``/``summary``/``inputs`` dicts or replace other record fields (name, tags, notes...)."""
        return self._store.update(self.id, **fields)

    def finish(self, status: RunStatus, summary: dict[str, Any] | None = None) -> RunRecord:
        return self._store.update(self.id, status=status, ended=time.time(), summary=summary or {})


class RunStore:
    def __init__(self, root: Path, topics: TopicBus | None = None) -> None:
        self.root = Path(root)
        self.topics = topics
        self._lock = threading.RLock()
        self._index: dict[str, RunRecord] = {}
        self.root.mkdir(parents=True, exist_ok=True)
        for p in self.root.glob(".deleting_*"):  # a delete interrupted by a crash
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p, ignore_errors=True)
        self.rescan()

    def rescan(self) -> int:
        """Rebuild the index from disk. Runs still marked ``running`` are left alone (the process may be alive)."""
        index: dict[str, RunRecord] = {}
        for p in self.root.iterdir():
            f = p / "run.json"
            if p.is_symlink() or p.name.startswith(".") or not f.is_file():
                continue
            try:
                rec = RunRecord.model_validate_json(f.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError) as exc:
                rec = self._salvage(p, f)
                if rec is None:
                    log.warning("skipping unreadable run %s: %s", p.name, exc)
                    continue
                log.warning("run %s has an incomplete run.json, showing it with defaults: %s", p.name, exc)
            if rec.id != p.name:
                rec = rec.model_copy(update={"id": p.name})  # the directory name is the identity
            index[p.name] = rec
        with self._lock:
            self._index = index
        return len(index)

    @staticmethod
    def _salvage(run_dir: Path, run_json: Path) -> RunRecord | None:
        """Best-effort record from a ``run.json`` with missing or invalid fields (None if it is not a JSON object)."""
        try:
            raw = json.loads(run_json.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        parts = run_dir.name.split("_")
        data: dict[str, Any] = {"id": run_dir.name}
        data["kind"] = raw["kind"] if isinstance(raw.get("kind"), str) and raw["kind"] else (parts[1] if len(parts) >= 3 else "unknown")
        data["created"] = raw["created"] if isinstance(raw.get("created"), (int, float)) else run_json.stat().st_mtime
        for key, typ in (("name", str), ("notes", str), ("config", dict), ("summary", dict), ("inputs", dict), ("tags", list), ("parents", list)):
            if isinstance(raw.get(key), typ):
                data[key] = raw[key]
        if raw.get("status") in ("running", "succeeded", "failed", "cancelled"):
            data["status"] = raw["status"]
        if isinstance(raw.get("ended"), (int, float)):
            data["ended"] = raw["ended"]
        if isinstance(raw.get("git"), dict):
            data["git"] = {k: v for k, v in raw["git"].items() if k in ("sha", "dirty")}
        for _ in range(3):  # drop whichever field still fails validation
            try:
                return RunRecord.model_validate(data)
            except ValueError as exc:
                bad = {str(e["loc"][0]) for e in getattr(exc, "errors", lambda: [])() if e.get("loc")}
                bad -= {"id", "kind", "created"}
                if not bad:
                    return None
                for k in bad:
                    data.pop(k, None)
        return None

    def mark_interrupted(self) -> list[str]:
        """Runs still ``running`` at server start belong to jobs that died with the previous process."""
        with self._lock:
            ids = [r.id for r in self._index.values() if r.status == "running"]
        for rid in ids:
            self.update(rid, status="failed", ended=time.time(), summary={"error": "interrupted (server restarted)"})
        return ids

    # -- writing -----------------------------------------------------------------------------

    def create(
        self,
        kind: str,
        name: str = "",
        *,
        config: dict[str, Any] | None = None,
        parents: list[str] | None = None,
        tags: list[str] | None = None,
        notes: str = "",
        inputs: dict[str, Any] | None = None,
    ) -> RunHandle:
        if not kind or any(c not in _ID_CHARS + "._-" for c in kind.lower()):
            raise ValueError(f"bad run kind {kind!r}")
        git = git_info()
        now = time.time()
        with self._lock:
            while True:
                rid = f"{time.strftime('%Y-%m-%dT%H-%M-%S', time.localtime(now))}_{kind}_" + "".join(
                    secrets.choice(_ID_CHARS) for _ in range(4)
                )
                if rid not in self._index and not (self.root / rid).exists():
                    break
            rec = RunRecord(
                id=rid,
                kind=kind,
                name=name or kind,
                created=now,
                config=dict(config or {}),
                parents=list(parents or []),
                tags=list(tags or []),
                notes=notes,
                git=git,
                inputs=dict(inputs or {}),
            )
            (self.root / rid / "artifacts").mkdir(parents=True)
            self._save(rec)
            self._index[rid] = rec
        self._changed(rid, "created")
        return RunHandle(self, rid)

    def update(self, run_id: str, **fields: Any) -> RunRecord:
        with self._lock:
            rec = self._index[run_id]
            data = rec.model_dump()
            for k, v in fields.items():
                if k not in data or k in ("id", "kind", "created"):
                    raise ValueError(f"cannot update run field {k!r}")
                if k in ("config", "summary", "inputs") and isinstance(v, dict):
                    data[k] = {**data[k], **v}
                else:
                    data[k] = v
            new = RunRecord.model_validate(data)
            self._save(new)
            self._index[run_id] = new
        self._changed(run_id, "updated")
        return new

    def delete(self, run_id: str) -> None:
        """Remove a run directory. Refuses running runs and never touches anything outside the runs root."""
        trash: Path | None = None
        with self._lock:
            rec = self._index[run_id]
            if rec.status == "running":
                raise RuntimeError("run is still running")
            target = self.root / run_id
            root = self.root.resolve()
            if "/" in run_id or "\\" in run_id or run_id in ("", ".", ".."):
                raise RuntimeError(f"refusing to delete unsafe run id {run_id!r}")
            if target.is_symlink():
                target.unlink()  # drop the link only, never follow it
            elif target.exists():
                if target.resolve().parent != root:
                    raise RuntimeError("refusing to delete a directory outside the runs root")
                # rename first (atomic) so a half-failed rmtree never leaves a run that looks alive
                trash = self.root / f".deleting_{run_id}_{secrets.token_hex(3)}"
                os.replace(target, trash)
            del self._index[run_id]
        if trash is not None:  # outside the lock: a big run must not stall every other store call
            shutil.rmtree(trash, ignore_errors=True)
        self._changed(run_id, "deleted")

    def handle(self, run_id: str) -> RunHandle:
        self.get(run_id)
        return RunHandle(self, run_id)

    def _save(self, rec: RunRecord) -> None:
        _write_json_atomic(self.root / rec.id / "run.json", rec.model_dump(mode="json"))

    def _changed(self, run_id: str, op: str) -> None:
        if self.topics is not None:
            self.topics.publish("events", {"kind": "runs.changed", "id": run_id, "op": op}, retain=False, coalesce=False)

    def _publish_metric(self, run_id: str, entry: dict[str, Any]) -> None:
        name = f"run.metrics:{run_id}"
        if self.topics is not None and self.topics.has_subscribers(name):
            self.topics.publish(name, entry, retain=False, coalesce=False)

    # -- reading -----------------------------------------------------------------------------

    def get(self, run_id: str) -> RunRecord:
        with self._lock:
            return self._index[run_id].model_copy(deep=True)

    def run_dir(self, run_id: str) -> Path:
        self.get(run_id)
        return self.root / run_id

    def list(self, kind: str | None = None, tag: str | None = None, q: str | None = None) -> list[RunRecord]:
        """Newest first. ``q`` is a case-insensitive substring over id, name, notes and tags."""
        with self._lock:
            recs = list(self._index.values())
        needle = q.lower() if q else None
        out = []
        for r in recs:
            if kind and r.kind != kind:
                continue
            if tag and tag not in r.tags:
                continue
            if needle and not any(needle in s.lower() for s in (r.id, r.name, r.notes, *r.tags)):
                continue
            out.append(r.model_copy(deep=True))
        out.sort(key=lambda r: (r.created, r.id), reverse=True)
        return out

    def query(
        self,
        *,
        kind: str | None = None,
        tag: str | None = None,
        status: str | None = None,
        q: str | None = None,
        limit: int = 50,
        cursor: tuple[float, str] | None = None,
    ) -> tuple[list[RunRecord], int, tuple[float, str] | None]:
        """Filtered, newest-first page from the in-memory index (no disk access).

        Returns ``(items, total_matching, next_cursor)``. ``cursor`` is the ``(created, id)`` of the last item of the
        previous page: ordering is the total order ``(created, id)`` descending, so pages stay stable while runs are
        added. Only the returned page is copied."""
        needle = q.lower() if q else None
        with self._lock:
            recs = list(self._index.values())
        hits = []
        for r in recs:
            if kind and r.kind != kind:
                continue
            if status and r.status != status:
                continue
            if tag and tag not in r.tags:
                continue
            if needle and not any(needle in s.lower() for s in (r.id, r.name, r.notes, *r.tags)):
                continue
            hits.append(r)
        hits.sort(key=lambda r: (r.created, r.id), reverse=True)
        total = len(hits)
        if cursor is not None:
            hits = [r for r in hits if (r.created, r.id) < cursor]
        page = hits[:limit]
        nxt = (page[-1].created, page[-1].id) if len(hits) > limit and page else None
        return [r.model_copy(deep=True) for r in page], total, nxt

    def metrics(self, run_id: str, since: int = 0) -> tuple[list[dict[str, Any]], int]:
        return read_metrics(self.run_dir(run_id), since)

    # -- lineage -----------------------------------------------------------------------------

    def parents_of(self, run_id: str) -> list[RunRecord]:
        with self._lock:
            return [self._index[p].model_copy(deep=True) for p in self._index[run_id].parents if p in self._index]

    def children_of(self, run_id: str, kind: str | None = None) -> list[RunRecord]:
        return [r for r in self.list(kind=kind) if run_id in r.parents]

    def latest(
        self, kind: str, *, parent: str | None = None, status: RunStatus | None = None
    ) -> RunRecord | None:
        """Newest run of ``kind`` (optionally having ``parent`` in its parents and the given status)."""
        for r in self.list(kind=kind):
            if parent is not None and parent not in r.parents:
                continue
            if status is not None and r.status != status:
                continue
            return r
        return None
