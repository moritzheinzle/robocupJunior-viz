"""Check or bump synchronized server and frontend versions.

Usage:
    uv run python scripts/bump_version.py --check
    uv run python scripts/bump_version.py <patch|minor|major|X.Y.Z>
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
INIT_PY = ROOT / "src" / "rcj_sim" / "__init__.py"
WEB_PKG = ROOT / "web" / "package.json"
WEB_LOCK = ROOT / "web" / "package-lock.json"
OPENAPI = ROOT / "web" / "src" / "api" / "openapi.json"

SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?$")


def read_versions() -> dict[str, str]:
    """Read the version string from all tracked versioned files."""
    pyproject_ver = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["version"]
    init_text = INIT_PY.read_text(encoding="utf-8")
    init_match = re.search(r'^__version__\s*=\s*"([^"]+)"', init_text, re.MULTILINE)
    if not init_match:
        raise RuntimeError(f"Could not find __version__ in {INIT_PY}")
    web_ver = json.loads(WEB_PKG.read_text(encoding="utf-8"))["version"]
    openapi_ver = json.loads(OPENAPI.read_text(encoding="utf-8"))["info"]["version"]
    return {
        "pyproject.toml": pyproject_ver,
        "src/rcj_sim/__init__.py": init_match.group(1),
        "web/package.json": web_ver,
        "web/src/api/openapi.json": openapi_ver,
    }


def check_versions() -> str:
    """Assert all tracked versions are valid SemVer and identical, returning the version."""
    versions = read_versions()
    unique = set(versions.values())
    if len(unique) != 1:
        details = ", ".join(f"{k}={v!r}" for k, v in versions.items())
        raise SystemExit(f"Version mismatch across files: {details}")
    ver = next(iter(unique))
    if not SEMVER_RE.match(ver):
        raise SystemExit(f"Invalid SemVer version: {ver!r}")
    return ver


def compute_next_version(current: str, target: str) -> str:
    """Compute the next version from a bump keyword (patch/minor/major) or explicit SemVer."""
    m = SEMVER_RE.match(current)
    if not m:
        raise SystemExit(f"Current version {current!r} is not valid SemVer")
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if target == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if target == "minor":
        return f"{major}.{minor + 1}.0"
    if target == "major":
        return f"{major + 1}.0.0"
    if not SEMVER_RE.match(target):
        raise SystemExit(f"Invalid target version {target!r}: expected patch, minor, major, or X.Y.Z")
    return target


def write_version(new_version: str) -> None:
    """Update version across pyproject.toml, __init__.py, web/package*.json, and openapi.json."""
    pyproject_text = PYPROJECT.read_text(encoding="utf-8")
    PYPROJECT.write_text(
        re.sub(r'^(version\s*=\s*)"[^"]+"', rf'\1"{new_version}"', pyproject_text, count=1, flags=re.MULTILINE),
        encoding="utf-8",
    )

    init_text = INIT_PY.read_text(encoding="utf-8")
    INIT_PY.write_text(
        re.sub(r'^(__version__\s*=\s*)"[^"]+"', rf'\1"{new_version}"', init_text, count=1, flags=re.MULTILINE),
        encoding="utf-8",
    )

    pkg = json.loads(WEB_PKG.read_text(encoding="utf-8"))
    pkg["version"] = new_version
    WEB_PKG.write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")

    if WEB_LOCK.is_file():
        lock = json.loads(WEB_LOCK.read_text(encoding="utf-8"))
        lock["version"] = new_version
        if "" in lock.get("packages", {}):
            lock["packages"][""]["version"] = new_version
        WEB_LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")

    subprocess.run(
        [sys.executable, "-m", "rcj_sim.server.export_openapi", str(OPENAPI)],
        check=True,
        cwd=ROOT,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check or bump synchronized server/frontend version.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Verify all version files match")
    group.add_argument("target", nargs="?", help="patch | minor | major | X.Y.Z")
    args = parser.parse_args(argv)

    if args.check:
        ver = check_versions()
        print(f"OK: synchronized version {ver}")
        return 0

    current = check_versions()
    next_ver = compute_next_version(current, args.target)
    write_version(next_ver)
    check_versions()
    print(f"Bumped version: {current} -> {next_ver}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
