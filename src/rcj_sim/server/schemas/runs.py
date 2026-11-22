"""Models of the Runs API (list page, detail, compare)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..runs import RunRecord, RunStatus


class RunListItem(BaseModel):
    """One row of the runs table: everything comes from the in-memory index, never from metrics.jsonl."""

    id: str
    kind: str
    name: str
    status: RunStatus
    created: float
    ended: float | None = None
    tags: list[str] = Field(default_factory=list)
    parents: list[str] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class RunPage(BaseModel):
    items: list[RunListItem]
    total: int = Field(description="Runs matching the filters (not just this page).")
    next_cursor: str | None = Field(None, description="Pass as ``cursor`` for the next page; null on the last page.")


class RunRef(BaseModel):
    id: str
    kind: str | None = None
    name: str = ""
    status: RunStatus | None = None
    created: float | None = None
    missing: bool = False


class ArtifactInfo(BaseModel):
    name: str
    size: int
    media_type: str


class MetricsInfo(BaseModel):
    rows: int
    keys: list[str]
    events: dict[str, int] = Field(description="Row count per ``event`` value (``default`` = rows without an event).")


class RunDetail(RunRecord):
    """``RunRecord`` plus artifacts, lineage and a metrics overview (``parents`` stays the id list)."""

    artifacts: list[ArtifactInfo] = Field(default_factory=list)
    artifacts_truncated: bool = False
    parent_runs: list[RunRef] = Field(default_factory=list)
    children: list[RunRef] = Field(default_factory=list)
    metrics_info: MetricsInfo


class CompareRequest(BaseModel):
    ids: list[str]
    x: str | None = Field(None, description="x axis key (default: epoch, generation, step, else row index).")
    event: str | None = Field(None, description="Metric event to align (default: the one most runs have).")
    max_points: int = Field(500, ge=2, le=5000)


class CompareRun(RunRef):
    kind: str
    summary: dict[str, Any] = Field(default_factory=dict)


class ConfigDiffEntry(BaseModel):
    path: str = Field(description="Dotted path into ``config``.")
    equal: bool = Field(description="True when every run has the path and all values are equal.")
    present: dict[str, bool]
    values: dict[str, Any] = Field(description="Value per run id; null when absent (see ``present``).")


class CompareMetrics(BaseModel):
    x_key: str
    event: str
    events: dict[str, dict[str, int]]
    x: list[float]
    total_points: int
    downsampled: bool
    series: dict[str, dict[str, list[float | None]]] = Field(description="metric key -> run id -> values aligned with ``x`` (null = missing).")


class CompareResult(BaseModel):
    runs: list[CompareRun]
    config_diff: list[ConfigDiffEntry]
    metrics: CompareMetrics
