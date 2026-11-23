"""Runs the Live Run HTTP API (``core/live_api.py``) under the web server (``rcj-sim-web --live-api``).

Threading: the API's handler threads only touch :class:`LiveRunState`, guarded by its own lock. They never
touch the AppContext, the robot, the renderer or GL, and they never wait on the engine. A POST just stores the
packet and pokes ``Engine.wake`` (a non-blocking ``Event.set``). The engine thread reads the state in its own
tick and applies an external pose inside ``step_sim``. So a slow or stalled client can only occupy its own
handler thread (bounded by the request timeout), never the engine loop.

The bind address is always 127.0.0.1; there is deliberately no host option.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..core.live_api import LiveRunServer

if TYPE_CHECKING:
    from .engine import Engine

log = logging.getLogger(__name__)

DEFAULT_LIVE_API_PORT = 8765
LIVE_API_HOST = "127.0.0.1"
LIVE_API_REQUEST_TIMEOUT_S = 2.0


class LiveApiService:
    def __init__(self, engine: Engine, port: int = DEFAULT_LIVE_API_PORT) -> None:
        self.engine = engine
        self.server = LiveRunServer(
            host=LIVE_API_HOST, port=port, request_timeout=LIVE_API_REQUEST_TIMEOUT_S, on_update=engine.wake
        )
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return self.server.running

    @property
    def port(self) -> int:
        return self.server.port

    def start(self) -> bool:
        """Bind and serve. Returns False (and records ``error``) when the port cannot be bound."""
        if self.server.running:
            return True
        try:
            port = self.server.start()
        except OSError as exc:
            self.error = f"Live API could not bind {LIVE_API_HOST}:{self.server.port}: {exc}"
            log.error("%s; continuing without it", self.error)
            print(f"rcj-sim-web: {self.error}", flush=True)
            return False
        self.error = None
        self.engine.live_state = self.server.state
        log.info("Live API listening on http://%s:%d", LIVE_API_HOST, port)
        print(f"rcj-sim-web live API on http://{LIVE_API_HOST}:{port}", flush=True)
        return True

    def stop(self) -> None:
        self.engine.live_state = None
        self.server.stop()
