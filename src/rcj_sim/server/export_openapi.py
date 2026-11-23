"""Write the app's OpenAPI document deterministically: ``python -m rcj_sim.server.export_openapi out.json``.

Uses a stub engine (no GL, no threads): route registration only needs the engine's topic bus.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .topics import TopicBus


def build_openapi() -> dict[str, Any]:
    from .app import create_app

    stub: Any = SimpleNamespace(
        topics=TopicBus(), vision=SimpleNamespace(attach=lambda *a, **k: None, attach_robot=lambda *a, **k: None), jobs=SimpleNamespace(run_factory=None, finish_listeners=[]), evolve=SimpleNamespace(), wake=lambda: None, root_dir=Path("."), gl_cleanup=[]
    )
    app = create_app(stub)
    return app.openapi()


def dumps(spec: dict[str, Any]) -> str:
    return json.dumps(spec, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m rcj_sim.server.export_openapi <out.json>", file=sys.stderr)
        return 2
    out = Path(args[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps(build_openapi()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
