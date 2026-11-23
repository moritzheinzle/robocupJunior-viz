"""Shared response models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ErrorBody(BaseModel):
    """Error shape (``detail`` as in FastAPI's HTTPException; a list of validation errors for 422)."""

    detail: str | list[Any]


class DeleteResult(BaseModel):
    id: str
    deleted: bool = True
    dependents: list[str] = []


class JobLogResponse(BaseModel):
    """``GET /api/jobs/{id}/log``: lines after ``since``; pass ``last_seq`` back as ``since``."""

    id: str
    lines: list[dict[str, Any]]
    last_seq: int


class RunMetricsResponse(BaseModel):
    """``GET /api/runs/{id}/metrics``: pass ``next`` back as ``since`` to poll incrementally."""

    id: str
    metrics: list[dict[str, Any]]
    next: int
