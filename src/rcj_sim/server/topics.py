"""Minimal JSON topic bus (latest value per topic, pushed to subscribed clients; P0.3 extends it)."""

from __future__ import annotations

import threading
from typing import Any


class TopicBus:
    """Thread-safe publish/subscribe. Clients must provide ``push_topic(name, data)``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: dict[str, set[Any]] = {}
        self._last: dict[str, Any] = {}

    def subscribe(self, client: Any, name: str) -> None:
        with self._lock:
            self._subs.setdefault(name, set()).add(client)
            last = self._last.get(name)
        if last is not None:
            client.push_topic(name, last)

    def unsubscribe(self, client: Any, name: str) -> None:
        with self._lock:
            self._subs.get(name, set()).discard(client)

    def unsubscribe_client(self, client: Any) -> None:
        with self._lock:
            for subs in self._subs.values():
                subs.discard(client)

    def has_subscribers(self, name: str) -> bool:
        with self._lock:
            return bool(self._subs.get(name))

    def publish(self, name: str, data: Any) -> None:
        with self._lock:
            self._last[name] = data
            targets = list(self._subs.get(name, ()))
        for c in targets:
            c.push_topic(name, data)
