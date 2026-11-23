"""Job manager: GL-slice, thread and process executors behind one ``JobManager.submit`` (plan section 1.2).

* ``gl``: the job function is a generator ``fn(ctx, app)`` advanced on the engine thread by
  :meth:`JobManager.gl_tick` inside a per-tick time budget, round-robin across GL jobs.
* ``thread``: ``fn(ctx)`` on an io ``ThreadPoolExecutor(4)``; cancellation is cooperative (``ctx.cancelled``).
* ``process``: ``fn(params, emit, cancel_evt)`` in a ``spawn`` child (``fn`` must be a module-level function);
  a pump thread forwards emitted events; cancel sets the event and terminates after a grace period.

Resources (``scene``, ``cm5``, ``gpu-train``) are exclusive: a job whose resource is held stays ``queued``.
Topics: ``jobs`` (snapshot on subscribe, then ``job.updated`` deltas, <= 10 Hz per job), ``job:<id>`` (detail,
<= 4 Hz), ``job.log:<id>`` (batched log lines), ``job.metric:<id>``.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import threading
import time
import traceback
import uuid
from collections import deque
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Literal

from pydantic import BaseModel, Field

from .topics import TopicBus

log = logging.getLogger(__name__)

Executor = Literal["gl", "thread", "process"]
JobState = Literal["queued", "running", "succeeded", "failed", "cancelled"]
RESOURCES = ("scene", "cm5", "gpu-train")
TERMINAL = ("succeeded", "failed", "cancelled")

GL_BUDGET_INTERACTIVE_S = 0.012  # while arena.main is subscribed and animating
GL_BUDGET_IDLE_S = 0.060
LOG_RING = 2000
KEEP_FINISHED = 200
DELTA_MIN_INTERVAL_S = 0.1  # 10 Hz per job
DETAIL_MIN_INTERVAL_S = 0.25  # 4 Hz
PROCESS_GRACE_S = 5.0


class RunSpec(BaseModel):
    """Ask the manager to record the job as a run (``runs.py``): created at start, finished with the job."""

    kind: str  # dataset | train | eval | evolve | deploy ...
    name: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    parents: list[str] = Field(default_factory=list)
    inputs: dict[str, Any] = Field(default_factory=dict)  # what the run consumed (dataset hash, model, ...)


class JobSpec(BaseModel):
    kind: str  # e.g. "demo.gl", "train", "dataset.fast2d"
    title: str
    params: dict[str, Any] = Field(default_factory=dict)
    resources: set[str] = Field(default_factory=set)
    executor: Executor = "thread"
    run: RunSpec | None = None
    hidden: bool = False  # internal child of another job: never listed or published (look it up by id)


class JobInfo(BaseModel):
    id: str
    kind: str
    title: str
    executor: Executor
    resources: list[str] = Field(default_factory=list)
    state: JobState = "queued"
    progress: float | None = None
    progress_text: str = ""
    created_at: float
    started_at: float | None = None
    ended_at: float | None = None
    run_id: str | None = None  # set when the spec asked for a run
    error: str | None = None


class JobCancelled(Exception):
    """Raise from job code (``ctx.check_cancelled()``) to end a job as cancelled."""


class JobContext:
    """Handed to job code. Thread-safe; ``on_gl`` runs a function on the engine thread."""

    def __init__(self, manager: JobManager, job_id: str, params: dict[str, Any]) -> None:
        self._mgr = manager
        self.job_id = job_id
        self.params = params
        self.cancelled = threading.Event()
        # A ``runs.RunHandle`` when the spec has ``run`` set (created by ``JobManager.run_factory`` when the job
        # starts); log()/metric() are mirrored into its events.log / metrics.jsonl.
        self.run: Any = None
        self.app: Any = None  # set for GL jobs only (engine-thread AppContext)
        self.log_lines: deque[dict[str, Any]] = deque(maxlen=LOG_RING)
        self.metrics: deque[dict[str, Any]] = deque(maxlen=LOG_RING)
        self._log_seq = 0
        self._lock = threading.Lock()

    def progress(self, frac: float | None, text: str = "") -> None:
        self._mgr._progress(self.job_id, frac, text)

    def log(self, line: str, level: str = "info") -> None:
        with self._lock:
            self._log_seq += 1
            entry = {"seq": self._log_seq, "t": time.time(), "level": level, "line": str(line)}
            self.log_lines.append(entry)
        self._mirror("log", line, level)
        self._mgr._log_added(self.job_id, entry)

    def metric(self, **kv: Any) -> None:
        entry = {"t": time.time(), **kv}
        with self._lock:
            self.metrics.append(entry)
        self._mirror("metric", **kv)
        self._mgr._metric(self.job_id, entry)

    def _mirror(self, what: str, *args: Any, **kv: Any) -> None:
        run = self.run
        if run is None:
            return
        try:
            getattr(run, what)(*args, **kv)
        except Exception:
            log.exception("could not write %s to run %s", what, getattr(run, "id", "?"))

    def detail(self, payload: Any) -> None:
        """Latest live state (pydantic model or JSON-able); published at most 4 Hz."""
        data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
        self._mgr._detail(self.job_id, data)

    def check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise JobCancelled()

    def on_gl(self, fn: Callable[[Any], Any]) -> Future:
        """Run ``fn(app)`` once on the engine thread (never wait on it from inside a GL job's generator)."""
        return self._mgr._on_gl_call(fn)

    def log_since(self, since: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return [e for e in self.log_lines if e["seq"] > since]


class _Job:
    def __init__(self, info: JobInfo, spec: JobSpec, fn: Callable[..., Any], ctx: JobContext) -> None:
        self.info = info
        self.spec = spec
        self.fn = fn
        self.ctx = ctx
        self.result: Any = None
        self.done = threading.Event()
        self.gen: Generator[Any, None, Any] | None = None
        self.last_pub = 0.0
        self.dirty = False
        self.pending_detail: Any = None
        self.last_detail_pub = 0.0
        self.pending_logs: list[dict[str, Any]] = []
        self.last_detail: Any = None


class JobManager:
    def __init__(
        self,
        topics: TopicBus,
        on_gl_call: Callable[[Callable[[Any], Any]], Future] | None = None,
        wake: Callable[[], None] | None = None,
    ) -> None:
        self.topics = topics
        self._on_gl_call = on_gl_call or self._no_gl
        self._wake = wake or (lambda: None)
        self.process_grace_s = PROCESS_GRACE_S
        # ``run_factory(spec, info) -> RunHandle | None``, called when a job with ``spec.run`` starts (see runs.py)
        self.run_factory: Callable[[JobSpec, JobInfo], Any] | None = None
        # ``fn(info, spec, result)`` called (on the finishing thread) whenever a job reaches a terminal state
        self.finish_listeners: list[Callable[[JobInfo, JobSpec, Any], None]] = []
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._jobs: dict[str, _Job] = {}
        self._held: dict[str, str] = {}  # resource -> job id
        self._pool: ThreadPoolExecutor | None = None
        self._gl_new: deque[_Job] = deque()
        self._gl_active: deque[_Job] = deque()
        self._pumps: list[threading.Thread] = []
        self._procs: dict[str, Any] = {}
        self._flusher: threading.Thread | None = None
        self._closed = threading.Event()
        # stats for tests / perf reporting
        self.gl_tick_log: deque[tuple[float, float, int]] = deque(maxlen=2000)  # (budget, elapsed, steps)
        self.gl_slice_s: deque[float] = deque(maxlen=5000)
        topics.set_provider("jobs", self._provide_jobs)
        topics.set_provider("job.log:", self._provide_log)

    @staticmethod
    def _no_gl(_fn: Callable[[Any], Any]) -> Future:
        fut: Future = Future()
        fut.set_exception(RuntimeError("no engine attached"))
        return fut

    # -- public API --------------------------------------------------------------------------

    def submit(self, spec: JobSpec, fn: Callable[..., Any]) -> JobInfo:
        for r in spec.resources:
            if r not in RESOURCES:
                raise ValueError(f"unknown resource {r!r}; expected one of {RESOURCES}")
        if self._closed.is_set():
            raise RuntimeError("JobManager is shut down")
        job_id = uuid.uuid4().hex[:10]
        info = JobInfo(
            id=job_id,
            kind=spec.kind,
            title=spec.title,
            executor=spec.executor,
            resources=sorted(spec.resources),
            created_at=time.time(),
        )
        job = _Job(info, spec, fn, JobContext(self, job_id, dict(spec.params)))
        with self._lock:
            self._jobs[job_id] = job
            self._prune()
        self._ensure_flusher()
        self._publish_job(job)
        self._schedule()
        return self.info(job_id)

    def resource_holder(self, resource: str) -> JobInfo | None:
        """The running job that holds ``resource`` (see ``JobSpec.resources``), or None when it is free."""
        with self._lock:
            jid = self._held.get(resource)
            job = self._jobs.get(jid) if jid else None
            return job.info.model_copy() if job is not None else None

    def io_pool(self) -> ThreadPoolExecutor:
        """The shared io pool (4 threads): file/SSH/ONNX work of REST handlers and ``thread`` jobs."""
        if self._pool is None:
            with self._lock:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(4, thread_name_prefix="rcj-io")
        return self._pool

    def info(self, job_id: str) -> JobInfo:
        with self._lock:
            return self._jobs[job_id].info.model_copy()

    def list(self) -> list[JobInfo]:
        with self._lock:
            return [j.info.model_copy() for j in self._jobs.values() if not j.spec.hidden]

    def get_ctx(self, job_id: str) -> JobContext:
        with self._lock:
            return self._jobs[job_id].ctx

    def result(self, job_id: str) -> Any:
        with self._lock:
            return self._jobs[job_id].result

    def detail(self, job_id: str) -> Any:
        with self._lock:
            return self._jobs[job_id].last_detail

    def wait(self, job_id: str, timeout: float | None = None) -> JobInfo:
        job = self._jobs[job_id]
        job.done.wait(timeout)
        return self.info(job_id)

    def cancel(self, job_id: str) -> bool:
        """Request cancellation. Returns False for unknown or already finished jobs."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.info.state in TERMINAL:
                return False
            job.ctx.cancelled.set()
            queued = job.info.state == "queued"
        if queued:
            self._finish(job, "cancelled")
        else:
            self._wake()  # GL jobs are closed on the next engine tick, process pumps poll
        return True

    def shutdown(self, timeout: float = 5.0) -> None:
        self._closed.set()
        with self._lock:
            jobs = list(self._jobs.values())
        for j in jobs:
            if j.info.state not in TERMINAL:
                self.cancel(j.info.id)
        deadline = time.time() + timeout
        for j in jobs:
            j.done.wait(max(0.0, deadline - time.time()))
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        for p in list(self._procs.values()):
            if p.is_alive():
                p.terminate()

    # -- scheduling --------------------------------------------------------------------------

    def _schedule(self) -> None:
        starts: list[_Job] = []
        with self._lock:
            for job in self._jobs.values():
                if job.info.state != "queued" or job.ctx.cancelled.is_set():
                    continue
                if any(r in self._held for r in job.spec.resources):
                    continue
                for r in job.spec.resources:
                    self._held[r] = job.info.id
                job.info.state = "running"
                job.info.started_at = time.time()
                starts.append(job)
        for job in starts:
            if self.run_factory is not None and job.spec.run is not None:
                try:
                    job.ctx.run = self.run_factory(job.spec, job.info)
                    if job.ctx.run is not None:
                        job.info.run_id = getattr(job.ctx.run, "id", None)
                except Exception:
                    log.exception("run_factory failed")
            self._publish_job(job)
            self._start(job)

    def _start(self, job: _Job) -> None:
        ex = job.spec.executor
        if ex == "gl":
            with self._lock:
                self._gl_new.append(job)
            self._wake()
        elif ex == "thread":
            self.io_pool().submit(self._run_thread, job)
        else:
            t = threading.Thread(target=self._run_process, args=(job,), name=f"job-pump-{job.info.id}", daemon=True)
            self._pumps.append(t)
            t.start()

    def _finish(self, job: _Job, state: JobState, error: str | None = None, result: Any = None) -> None:
        with self._lock:
            if job.info.state in TERMINAL:
                return
            job.info.state = state
            job.info.ended_at = time.time()
            job.info.error = error
            if state == "succeeded" and job.info.progress is not None:
                job.info.progress = 1.0
            job.result = result
            for r in job.spec.resources:
                if self._held.get(r) == job.info.id:
                    del self._held[r]
        self._finish_run(job, state, error, result)
        self._publish_job(job)
        for fn in list(self.finish_listeners):
            try:
                fn(job.info.model_copy(), job.spec, result)
            except Exception:
                log.exception("job finish listener failed")
        self._flush_extras(job, force=True)
        job.done.set()
        with self._cond:
            self._cond.notify_all()
        self._schedule()

    @staticmethod
    def _finish_run(job: _Job, state: JobState, error: str | None, result: Any) -> None:
        run = job.ctx.run
        if run is None:
            return
        summary: dict[str, Any] = {}
        if isinstance(result, dict):
            summary.update(result)
        if error:
            summary["error"] = error
        try:
            run.finish(state, summary)
        except Exception:
            log.exception("could not finish run %s", getattr(run, "id", "?"))

    # -- GL slice executor (engine thread) ---------------------------------------------------

    def gl_pending(self) -> bool:
        return bool(self._gl_active) or bool(self._gl_new)

    def gl_tick(self, app: Any, budget_s: float) -> int:
        """Advance GL jobs round-robin for up to ``budget_s`` (always at least one step). Engine thread only."""
        while True:
            with self._lock:
                job = self._gl_new.popleft() if self._gl_new else None
            if job is None:
                break
            if job.ctx.cancelled.is_set():
                self._finish(job, "cancelled")
                continue
            job.ctx.app = app
            try:
                gen = job.fn(job.ctx, app)
            except BaseException as exc:  # noqa: BLE001
                self._fail(job, exc)
                continue
            if not hasattr(gen, "send"):  # plain function: already ran
                self._finish(job, "succeeded", result=gen)
                continue
            job.gen = gen
            self._gl_active.append(job)
        if not self._gl_active:
            return 0
        t_start = time.perf_counter()
        steps = 0
        while self._gl_active:
            job = self._gl_active.popleft()
            if job.ctx.cancelled.is_set():
                self._close_gen(job)
                self._finish(job, "cancelled")
                continue
            t0 = time.perf_counter()
            try:
                next(job.gen)  # type: ignore[arg-type]
                self._gl_active.append(job)
            except StopIteration as stop:
                self._finish(job, "succeeded", result=stop.value)
            except JobCancelled:
                self._finish(job, "cancelled")
            except BaseException as exc:  # noqa: BLE001
                self._fail(job, exc)
            steps += 1
            self.gl_slice_s.append(time.perf_counter() - t0)
            self._invalidate(app)
            if time.perf_counter() - t_start >= budget_s:
                break
        self.gl_tick_log.append((budget_s, time.perf_counter() - t_start, steps))
        return steps

    def close_gl(self) -> None:
        """Engine shutdown (engine thread): close every generator so ``finally`` blocks run."""
        with self._lock:
            jobs = list(self._gl_active) + list(self._gl_new)
            self._gl_active.clear()
            self._gl_new.clear()
        for job in jobs:
            self._close_gen(job)
            self._finish(job, "cancelled")

    @staticmethod
    def _close_gen(job: _Job) -> None:
        if job.gen is not None:
            try:
                job.gen.close()
            except Exception:
                log.exception("closing job generator failed")

    @staticmethod
    def _invalidate(app: Any) -> None:
        # GL jobs mutate shared scene state; force the live view to re-render.
        res = getattr(app, "resources", None)
        if res is not None:
            res.last_sim_sig = None
            res.last_vp_sig = None

    def _fail(self, job: _Job, exc: BaseException) -> None:
        tb = traceback.format_exc()
        job.ctx.log(tb, "error")
        self._finish(job, "failed", error=f"{type(exc).__name__}: {exc}")

    # -- thread executor ---------------------------------------------------------------------

    def _run_thread(self, job: _Job) -> None:
        try:
            res = job.fn(job.ctx)
        except JobCancelled:
            self._finish(job, "cancelled")
        except BaseException as exc:  # noqa: BLE001
            self._fail(job, exc)
        else:
            if job.ctx.cancelled.is_set():
                self._finish(job, "cancelled")
            else:
                self._finish(job, "succeeded", result=res)

    # -- process executor --------------------------------------------------------------------

    def _run_process(self, job: _Job) -> None:
        ctx = job.ctx
        mpc = mp.get_context("spawn")
        params = dict(job.spec.params)
        if ctx.run is not None:
            # Metrics/log emitted by the child are persisted by this pump thread (single writer, in order, via
            # ctx.metric/ctx.log). The child gets the run directory to write artifacts into directly.
            params["_run_dir"] = str(ctx.run.dir)
        q = mpc.Queue()
        cancel_evt = mpc.Event()
        proc = mpc.Process(
            target=_process_entry, args=(job.fn, params, q, cancel_evt), daemon=True, name=job.info.id
        )
        result: Any = None
        have_result = False
        error: str | None = None
        try:
            proc.start()
        except BaseException as exc:  # noqa: BLE001
            self._finish(job, "failed", error=f"could not start process: {exc}")
            return
        self._procs[job.info.id] = proc

        def handle(kind: str, payload: Any) -> None:
            nonlocal result, have_result, error
            if kind == "progress":
                ctx.progress(payload.get("frac"), payload.get("text", ""))
            elif kind == "log":
                ctx.log(payload.get("line", ""), payload.get("level", "info"))
            elif kind == "metric":
                ctx.metric(**payload)
            elif kind == "detail":
                ctx.detail(payload)
            elif kind == "result":
                result, have_result = payload, True
            elif kind == "error":
                error = str(payload)

        cancel_t: float | None = None
        terminated = False
        while True:
            try:
                handle(*q.get(timeout=0.05))
            except queue.Empty:
                pass
            now = time.monotonic()
            if ctx.cancelled.is_set() and cancel_t is None:
                cancel_evt.set()
                cancel_t = now
            if cancel_t is not None and not terminated and now - cancel_t >= self.process_grace_s and proc.is_alive():
                ctx.log("cancel grace period expired; terminating process", "warn")
                proc.terminate()
                terminated = True
            if not proc.is_alive():
                break
        try:  # drain events still in flight
            while True:
                handle(*q.get(timeout=0.2))
        except (queue.Empty, EOFError, OSError):
            pass
        proc.join(1.0)
        if proc.is_alive():
            proc.kill()
        code = proc.exitcode
        self._procs.pop(job.info.id, None)
        try:
            q.close()
        except Exception:
            pass
        if ctx.cancelled.is_set():
            self._finish(job, "cancelled")
        elif error is not None:
            ctx.log(error, "error")
            last = error.strip().splitlines()[-1] if error.strip() else "error"
            self._finish(job, "failed", error=last)
        elif have_result:
            self._finish(job, "succeeded", result=result)
        else:
            self._finish(job, "failed", error=f"process exited with code {code}")

    # -- events from job code ----------------------------------------------------------------

    def _progress(self, job_id: str, frac: float | None, text: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.info.progress = None if frac is None else max(0.0, min(1.0, float(frac)))
            job.info.progress_text = text
            job.dirty = True

    def _log_added(self, job_id: str, entry: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.pending_logs.append(entry)

    def _metric(self, job_id: str, entry: dict[str, Any]) -> None:
        name = f"job.metric:{job_id}"
        if self.topics.has_subscribers(name):
            self.topics.publish(name, entry, retain=False, coalesce=False)

    def _detail(self, job_id: str, data: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.pending_detail = data
                job.last_detail = data

    # -- publishing --------------------------------------------------------------------------

    def _provide_jobs(self, _name: str) -> dict[str, Any]:
        return {"type": "snapshot", "jobs": [i.model_dump(mode="json") for i in self.list()]}

    def _provide_log(self, name: str) -> dict[str, Any] | None:
        job = self._jobs.get(name.split(":", 1)[1])
        return None if job is None else {"id": job.info.id, "reset": True, "lines": job.ctx.log_since(0)}

    def _publish_job(self, job: _Job) -> None:
        if job.spec.hidden:
            return
        with self._lock:
            data = job.info.model_dump(mode="json")
            job.last_pub = time.monotonic()
            job.dirty = False
        self.topics.publish("jobs", {"type": "job.updated", "job": data}, retain=False, coalesce=False)

    def _flush_extras(self, job: _Job, force: bool = False) -> None:
        jid = job.info.id
        now = time.monotonic()
        with self._lock:
            logs, job.pending_logs = job.pending_logs, []
            detail = None
            if job.pending_detail is not None and (force or now - job.last_detail_pub >= DETAIL_MIN_INTERVAL_S):
                detail, job.pending_detail = job.pending_detail, None
                job.last_detail_pub = now
        if logs and self.topics.has_subscribers(f"job.log:{jid}"):
            self.topics.publish(f"job.log:{jid}", {"id": jid, "lines": logs}, retain=False, coalesce=False)
        if detail is not None:
            self.topics.publish(f"job:{jid}", detail)

    def _ensure_flusher(self) -> None:
        if self._flusher is None:
            with self._lock:
                if self._flusher is None:
                    self._flusher = threading.Thread(target=self._flush_loop, name="job-flusher", daemon=True)
                    self._flusher.start()

    def _flush_loop(self) -> None:
        while not self._closed.wait(0.025):
            with self._lock:
                jobs = list(self._jobs.values())
            now = time.monotonic()
            for job in jobs:
                if job.dirty and now - job.last_pub >= DELTA_MIN_INTERVAL_S:
                    self._publish_job(job)
                self._flush_extras(job)

    def _prune(self) -> None:
        done = [j for j in self._jobs.values() if j.info.state in TERMINAL]
        for j in done[: max(0, len(done) - KEEP_FINISHED)]:
            del self._jobs[j.info.id]


def _process_entry(fn: Callable[..., Any], params: dict[str, Any], q: Any, cancel_evt: Any) -> None:
    """Child process main: run ``fn(params, emit, cancel_evt)`` and report result/error through ``q``."""

    def emit(kind: str, payload: Any = None) -> None:
        q.put((kind, payload))

    try:
        res = fn(params, emit, cancel_evt)
        q.put(("result", res))
    except BaseException:  # noqa: BLE001
        q.put(("error", traceback.format_exc()))
    finally:
        q.close()
        q.join_thread()
