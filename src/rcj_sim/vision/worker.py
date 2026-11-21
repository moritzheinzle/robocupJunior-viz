"""Background thread-safe VisionWorker with latest-frame double buffering."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable

import numpy as np

from .graph import VisionGraph


@dataclass
class VisionResult:
    """Result produced by VisionWorker for a single submitted frame."""

    key: Any
    output_bgr: np.ndarray | None
    eval_ms: float = 0.0
    roi_count: int = 0
    detection: tuple[str, float] | None = None
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class VisionWorker:
    """Offloads VisionGraph evaluation onto a daemon thread with a latest-frame slot.

    Submitting a new frame while the worker is busy overwrites any unstarted pending
    frame so live camera/CM5 feeds never accumulate queue latency.
    """

    def __init__(self, name: str = "VisionWorker") -> None:
        self._name = name
        self._cond = threading.Condition()
        self._running = False
        self._busy = False
        self._thread: threading.Thread | None = None
        self._pending: tuple[Any, VisionGraph | Callable[[np.ndarray], np.ndarray], np.ndarray, dict[str, Any]] | None = None
        self._result: VisionResult | None = None
        self._result_dirty = False

    @property
    def is_busy(self) -> bool:
        with self._cond:
            return self._busy or self._pending is not None

    def start(self) -> None:
        with self._cond:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 1.5) -> None:
        with self._cond:
            self._running = False
            self._pending = None
            self._cond.notify_all()
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        with self._cond:
            self._thread = None

    def submit(
        self,
        key: Any,
        graph_or_fn: VisionGraph | Callable[[np.ndarray], np.ndarray],
        frame_bgr: np.ndarray,
        *,
        copy_frame: bool = True,
        **eval_kwargs: Any,
    ) -> None:
        """Submit the latest frame for asynchronous evaluation (auto-starts worker if needed)."""
        frame = frame_bgr.copy() if copy_frame else frame_bgr
        with self._cond:
            if not self._running:
                self._running = True
                self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
                self._thread.start()
            self._pending = (key, graph_or_fn, frame, eval_kwargs)
            self._cond.notify()

    def poll_result(self) -> VisionResult | None:
        """Return the latest completed result once (or None if no new result is ready)."""
        with self._cond:
            if not self._result_dirty:
                return None
            self._result_dirty = False
            return self._result

    def latest_result(self) -> VisionResult | None:
        """Peek at the most recent completed result without clearing its dirty flag."""
        with self._cond:
            return self._result

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._running and self._pending is None:
                    self._cond.wait()
                if not self._running:
                    return
                job = self._pending
                self._pending = None
                self._busy = True

            assert job is not None
            key, graph_or_fn, frame_bgr, eval_kwargs = job
            t0 = time.perf_counter()
            try:
                if isinstance(graph_or_fn, VisionGraph):
                    out = graph_or_fn.evaluate(frame_bgr, **eval_kwargs)
                    res = VisionResult(
                        key=key,
                        output_bgr=out,
                        eval_ms=(time.perf_counter() - t0) * 1000.0,
                        roi_count=graph_or_fn.last_roi_count,
                        detection=graph_or_fn.last_detection,
                    )
                else:
                    out = graph_or_fn(frame_bgr)
                    res = VisionResult(
                        key=key,
                        output_bgr=out,
                        eval_ms=(time.perf_counter() - t0) * 1000.0,
                    )
            except Exception as exc:
                res = VisionResult(
                    key=key,
                    output_bgr=None,
                    eval_ms=(time.perf_counter() - t0) * 1000.0,
                    error=str(exc),
                )

            with self._cond:
                self._result = res
                self._result_dirty = True
                self._busy = False
