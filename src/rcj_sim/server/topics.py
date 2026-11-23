"""Minimal JSON topic bus (latest value per topic, pushed to subscribed clients; P0.3 extends it)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any


class TopicBus:
    """Thread-safe publish/subscribe. Clients must provide ``push_topic(name, data)``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: dict[str, set[Any]] = {}
        self._last: dict[str, Any] = {}
        self._providers: dict[str, Callable[[str], Any]] = {}

    def subscribe(self, client: Any, name: str) -> None:
        with self._lock:
            self._subs.setdefault(name, set()).add(client)
            last = self._last.get(name)
            provider = next((fn for pre, fn in self._providers.items() if name == pre or name.startswith(pre)), None)
        if provider is not None:  # a provider builds the initial value (e.g. a full list) instead of the last delta
            last = provider(name)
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

    def set_provider(self, prefix: str, fn: Callable[[str], Any]) -> None:
        """Initial value for new subscribers of every topic starting with ``prefix`` (``fn(name)``; None = nothing)."""
        with self._lock:
            self._providers[prefix] = fn

    def publish(self, name: str, data: Any, *, retain: bool = True, coalesce: bool = True) -> None:
        """Push ``data`` to subscribers. ``retain`` keeps it as the late-subscriber value; ``coalesce=False``
        marks an event stream whose messages must all be delivered (clients queue instead of latest-wins)."""
        with self._lock:
            if retain:
                self._last[name] = data
            targets = list(self._subs.get(name, ()))
        for c in targets:
            if coalesce:
                c.push_topic(name, data)
            else:
                c.push_topic(name, data, coalesce=False)
