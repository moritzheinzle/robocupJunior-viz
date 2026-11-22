"""The committed OpenAPI document (source of the generated TS types) must match a fresh export."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "web" / "src" / "api" / "openapi.json"


def _export(tmp_path: Path) -> Path:
    out = tmp_path / "openapi.json"
    subprocess.run([sys.executable, "-m", "rcj_sim.server.export_openapi", str(out)], check=True, cwd=ROOT)
    return out


def test_openapi_matches_committed(tmp_path: Path) -> None:
    fresh = _export(tmp_path).read_text(encoding="utf-8")
    assert COMMITTED.exists(), "web/src/api/openapi.json missing: run `npm --prefix web run gen:api`"
    assert fresh == COMMITTED.read_text(encoding="utf-8"), (
        "web/src/api/openapi.json is stale: run `npm --prefix web run gen:api` and commit the result"
    )


def test_export_is_deterministic(tmp_path: Path) -> None:
    from rcj_sim.server.export_openapi import build_openapi, dumps

    assert dumps(build_openapi()) == dumps(build_openapi())


def test_ws_unions_in_components(tmp_path: Path) -> None:
    doc = json.loads(_export(tmp_path).read_text(encoding="utf-8"))
    comps = doc["components"]["schemas"]
    for name in ("WsSchema", "FrameHeader", "ArenaState", "JobLog", "MetricEntry", "HelloMsg", "PatchMsg", "StreamOkMsg", "ErrorMsg"):
        assert name in comps, name
    ws = comps["WsSchema"]["properties"]
    assert ws["client"]["discriminator"]["propertyName"] == "t"
    assert ws["server"]["discriminator"]["propertyName"] == "t"
    assert "/api/_schema/ws" in doc["paths"]
