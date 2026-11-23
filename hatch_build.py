"""Hatch build hook: ship the built web app (``web/dist``) inside the wheel as ``rcj_sim/web_dist``.

Editable installs (``uv sync``) skip it: in a checkout the server serves ``web/dist`` directly. A regular wheel
build fails when ``web/dist`` is missing, so a wheel without UI cannot be produced by accident
(``npm --prefix web run build`` first; set ``RCJ_ALLOW_NO_WEB=1`` to build an API-only wheel anyway).
"""

from __future__ import annotations

import os
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class WebDistHook(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict) -> None:
        if version != "standard":
            return
        dist = Path(self.root) / "web" / "dist"
        if (dist / "index.html").is_file():
            build_data["force_include"][str(dist)] = "rcj_sim/web_dist"
        elif not os.environ.get("RCJ_ALLOW_NO_WEB"):
            raise RuntimeError(f"{dist}/index.html is missing: run `npm --prefix web run build` before building the wheel")
