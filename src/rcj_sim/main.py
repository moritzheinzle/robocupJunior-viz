"""``rcj-sim`` entry point: the web server (see :mod:`rcj_sim.server.cli`)."""

from __future__ import annotations

from .server.cli import main

__all__ = ["main"]

if __name__ == "__main__":
    main()
