"""Evolve service (chunk E3): the benchmark cache, the evolution sessions and the ``evolve.preview:<job>`` streams.

State only; the REST layer is ``evolve_api.py``. One evolution may run at a time (candidate evaluation is CPU work that
shares the GIL with the engine and the web server); finished sessions stay readable (``MAX_SESSIONS``, oldest finished
dropped first, their preview stream with them).

Preview: :meth:`EvolveService.tick` runs on the engine thread once per loop iteration, like ``DataStreams.tick``. It only
looks at the hub (is a subscriber due a frame?) and hands the rendering to a one-thread pool, which draws the selected
candidate on the selected benchmark sample with ``render_candidate_preview`` on a private copy of the candidate's graph.
Nothing here touches GL, and the engine never waits for an evaluation.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from ..evolution import Candidate, render_candidate_preview
from .evolve_bench import BenchmarkCache
from .evolve_job import TERMINAL_STATES, EvolveSession, run_evolution
from .jobs import JobInfo, JobManager, JobSpec, RunSpec
from .schemas.evolve import EvolvePreviewMeta, EvolveStart, PreviewState
from .streams import RenderRequest, StreamHub, StreamSpec

log = logging.getLogger(__name__)

MAX_SESSIONS = 8
PREVIEW_QUALITIES = (90, 85, 75, 65)
STREAM_PREFIX = "evolve.preview:"


def preview_key(job_id: str) -> str:
    return f"{STREAM_PREFIX}{job_id}"


class EvolveBusy(RuntimeError):
    """An evolution is already running."""


@dataclass
class _Preview:
    cand: int | None = None  # None = follow the champion
    sample: int = 0
    sent: tuple | None = None
    inflight: bool = False


class EvolveService:
    def __init__(self, hub: StreamHub, jobs: JobManager, wake: Callable[[], None]) -> None:
        self.hub = hub
        self.jobs = jobs
        self._wake = wake
        self.cache = BenchmarkCache()
        self.building: dict[str, str] = {}  # benchmark id -> running build job id
        self.building_req: dict[str, Any] = {}  # benchmark id -> its BenchmarkRequest
        self.lock = threading.RLock()
        self._sessions: OrderedDict[str, EvolveSession] = OrderedDict()
        self._pv: dict[str, _Preview] = {}
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="evolve-preview")
        self.renders = 0
        jobs.finish_listeners.append(self._on_job_finished)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    # -- sessions --------------------------------------------------------------------------------------------------

    def get(self, job_id: str) -> EvolveSession | None:
        with self.lock:
            return self._sessions.get(job_id)

    def sessions(self) -> list[EvolveSession]:
        with self.lock:
            return list(self._sessions.values())

    def running(self) -> EvolveSession | None:
        with self.lock:
            return next((s for s in self._sessions.values() if not s.terminal()), None)

    def start(self, body: EvolveStart, sess: EvolveSession, title: str, config: dict[str, Any],
              inputs: dict[str, Any]) -> JobInfo:
        """Submit the evolution job for ``sess``; raises :class:`EvolveBusy` while another one runs."""
        ready = threading.Event()

        def job(ctx: Any) -> dict[str, Any]:
            ready.wait(10.0)
            sess.run_id = ctx.run.id if ctx.run is not None else None
            return run_evolution(ctx, sess, on_progress=lambda: self._poke(sess))

        spec = JobSpec(kind="evolve", title=title, params=config, executor="thread",
                       run=RunSpec(kind="evolve", name=body.name or title, config=config, inputs=inputs))
        with self.lock:
            if self.running() is not None:
                raise EvolveBusy("an evolution is already running; stop or cancel it first")
            info = self.jobs.submit(spec, job)
            sess.job_id = info.id
            sess.run_id = info.run_id
            self._sessions[info.id] = sess
            self._pv[info.id] = _Preview()
            self.hub.add_stream(StreamSpec(preview_key(info.id), qualities=PREVIEW_QUALITIES))
            self._prune()
        ready.set()
        return info

    def _pinned_bytes(self) -> int:
        """Pixels kept alive only by sessions: packs the cache has already evicted."""
        packs = {s.bench.id: s.bench for s in self._sessions.values() if self.cache.peek(s.bench.id) is not s.bench}
        return sum(b.nbytes for b in packs.values())

    def _prune(self) -> None:
        """Drop the oldest finished sessions past the session limit, or while they pin more than the cache's byte bound."""
        while len(self._sessions) > MAX_SESSIONS or self._pinned_bytes() > self.cache.max_bytes:
            victim = next((k for k, s in self._sessions.items() if s.terminal()), None)
            if victim is None:
                return
            del self._sessions[victim]
            self._pv.pop(victim, None)
            self.hub.remove_stream(preview_key(victim))

    def _on_job_finished(self, info: JobInfo, spec: JobSpec, _result: Any) -> None:
        """A job that never reached the loop (cancelled while queued, failed early) still ends its session."""
        if spec.kind == "evolve.benchmark":
            with self.lock:
                for key in [k for k, j in self.building.items() if j == info.id]:
                    del self.building[key]
                    self.building_req.pop(key, None)
                self._prune()  # the new pack may have evicted one that only sessions still hold
            return
        if spec.kind != "evolve":
            return
        sess = self.get(info.id)
        if sess is not None and not sess.terminal():
            state = "cancelled" if info.state == "cancelled" else "failed" if info.state == "failed" else "finished"
            sess.set_state(state, f"Job {info.state}", error=info.error)  # type: ignore[arg-type]
        with self.lock:
            self._prune()

    def _poke(self, sess: EvolveSession) -> None:
        if self.hub.has_subscribers(preview_key(sess.job_id)):
            self._wake()

    # -- preview ---------------------------------------------------------------------------------------------------

    def preview_state(self, job_id: str) -> PreviewState | None:
        with self.lock:
            sess, pv = self._sessions.get(job_id), self._pv.get(job_id)
            if sess is None or pv is None:
                return None
            return PreviewState(stream=preview_key(job_id), cand=pv.cand, sample=pv.sample, n_samples=len(sess.samples))

    def select_preview(self, job_id: str, cand: int | None, sample: int) -> PreviewState | None:
        """Pick the candidate (``None`` = champion) and sample; raises ``IndexError`` / ``KeyError`` when unknown."""
        with self.lock:
            sess, pv = self._sessions.get(job_id), self._pv.get(job_id)
            if sess is None or pv is None:
                return None
            if sample >= len(sess.samples):
                raise IndexError(f"sample {sample} out of range (0..{len(sess.samples) - 1})")
            if cand is not None and sess.stored(cand) is None:
                raise KeyError(cand)
            pv.cand, pv.sample, pv.sent = cand, sample, None
        self.hub.force(preview_key(job_id))
        return self.preview_state(job_id)

    def tick(self) -> None:
        """Engine thread, once per loop iteration: hand a due preview to the worker (never renders itself)."""
        hub = self.hub
        for sess in self.sessions():
            pv = self._pv.get(sess.job_id)
            key = preview_key(sess.job_id)
            if pv is None or pv.inflight or not hub.has_subscribers(key):
                continue
            cand_id = pv.cand if pv.cand is not None else sess.champion_id()
            if cand_id is None:
                continue
            sample = min(pv.sample, max(0, len(sess.samples) - 1))
            token = (cand_id, sample)
            peek = hub.render_request(key, consume=False)
            if peek is None or not (peek.forced or pv.sent != token):
                continue
            req = hub.render_request(key)
            if req is None:
                continue
            pv.inflight = True
            self._pool.submit(self._render, sess, pv, req, cand_id, sample, token)

    def _render(self, sess: EvolveSession, pv: _Preview, req: RenderRequest, cand_id: int, sample: int,
                token: tuple) -> None:
        try:
            got = sess.graph_copy(cand_id)
            if got is None:  # evicted from the candidate store: remember it, or every tick would retry and wake the engine
                pv.sent = token
                return
            cid, graph, ops = got
            s = sess.samples[sample]
            bgr, info = render_candidate_preview(Candidate(cid, None, graph, ops), s)
            st = sess.stored(cid)
            h, w = bgr.shape[:2]
            meta = EvolvePreviewMeta(
                job_id=sess.job_id, cand=cid, sample=sample, n_samples=len(sess.samples),
                generation=st.generation if st else 0, label=s.gt_label, holdout=s.is_holdout,
                gt_bbox=[int(v) for v in s.gt_bbox] if s.gt_bbox else None, sample_meta=s.meta, info=info, w=w, h=h,
            )
            self.hub.submit_frame(req, bgr, meta=meta.model_dump_json().encode())
            pv.sent = token
            self.renders += 1
        except Exception:
            log.exception("evolve preview failed")
            pv.sent = token  # do not retry the same frame every tick
        finally:
            pv.inflight = False
            self._wake()


__all__ = ["EvolveBusy", "EvolveService", "STREAM_PREFIX", "TERMINAL_STATES", "preview_key"]
