"""REST routes for settings (``GET``/``PATCH /api/settings``)."""

from __future__ import annotations

from typing import Any

from fastapi import Body, FastAPI, HTTPException

from .settings import AppSettings, SettingsError, SettingsStore


def register_settings(app: FastAPI, store: SettingsStore) -> None:
    @app.get("/api/settings", response_model=AppSettings)
    def get_settings() -> AppSettings:
        return store.get()

    @app.patch("/api/settings", response_model=AppSettings)
    def patch_settings(patch: dict[str, Any] = Body(...)) -> AppSettings:
        """RFC 7396 JSON merge-patch; ``null`` resets a field to its default."""
        try:
            return store.apply_patch(patch)
        except SettingsError as exc:
            raise HTTPException(422, detail=exc.errors or str(exc)) from None
