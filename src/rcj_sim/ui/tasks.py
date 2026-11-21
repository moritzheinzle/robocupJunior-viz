"""Lightweight background task runner for non-blocking UI operations."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Callable


@dataclass
class _CompletedTask:
    name: str
    result: Any = None
    error: Exception | None = None
    on_done: Callable[[Any], None] | None = None
    on_error: Callable[[Exception], None] | None = None


class BackgroundTaskManager:
    """Runs blocking I/O or compute work on daemon threads and delivers callbacks on the UI thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: set[str] = set()
        self._completed: list[_CompletedTask] = []

    def submit(
        self,
        name: str,
        fn: Callable[[], Any],
        on_done: Callable[[Any], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> bool:
        """Submit a named background task. Returns False if a task with the same name is already running."""
        with self._lock:
            if name in self._running:
                return False
            self._running.add(name)

        def _runner() -> None:
            res: Any = None
            err: Exception | None = None
            try:
                res = fn()
            except Exception as exc:
                err = exc
            finally:
                with self._lock:
                    self._running.discard(name)
                    self._completed.append(
                        _CompletedTask(
                            name=name,
                            result=res,
                            error=err,
                            on_done=on_done,
                            on_error=on_error,
                        )
                    )

        threading.Thread(target=_runner, name=f"ui-task-{name}", daemon=True).start()
        return True

    def is_running(self, name: str) -> bool:
        with self._lock:
            return name in self._running

    def has_running(self) -> bool:
        with self._lock:
            return bool(self._running)

    def poll_completed(self) -> int:
        """Invoke completion callbacks for all finished tasks on the caller (UI) thread."""
        with self._lock:
            if not self._completed:
                return 0
            batch = list(self._completed)
            self._completed.clear()

        for item in batch:
            if item.error is not None:
                if item.on_error is not None:
                    item.on_error(item.error)
            elif item.on_done is not None:
                item.on_done(item.result)
        return len(batch)
