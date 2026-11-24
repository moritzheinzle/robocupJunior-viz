"""Schemas for ``/api/auth/*`` endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AuthStatus(BaseModel):
    required: bool
    authenticated: bool


class LoginRequest(BaseModel):
    token: str = Field(min_length=1)
