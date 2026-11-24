"""Ensure server, CLI, web frontend, and OpenAPI versions stay synchronized."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from rcj_sim import __version__

ROOT = Path(__file__).resolve().parents[1]
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")


def test_versions_synchronized() -> None:
    pyproject_ver = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    web_ver = json.loads((ROOT / "web" / "package.json").read_text(encoding="utf-8"))["version"]
    openapi_ver = json.loads((ROOT / "web" / "src" / "api" / "openapi.json").read_text(encoding="utf-8"))["info"]["version"]

    assert SEMVER_RE.match(__version__), f"Invalid __version__: {__version__!r}"
    assert pyproject_ver == __version__
    assert web_ver == __version__
    assert openapi_ver == __version__


def test_cli_version_flag() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rcj_sim.server.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    assert f"rcj-sim {__version__}" in proc.stdout
