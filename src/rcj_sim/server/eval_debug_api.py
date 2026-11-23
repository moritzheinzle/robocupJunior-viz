"""REST routes of the eval detector debug view (issue #150): replay a finished eval frame by frame.

All routes live under ``/api/runs/{run_id}/debug``. Frames are re-rendered from the stored pose on the engine thread with
a private scene (see ``eval_debug_service``); the stored graph runs on a private copy on the request thread. Run ids and
combo slugs are validated against a strict pattern and resolved through the run store, never joined into paths blindly.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, TypeVar

from fastapi import FastAPI, HTTPException, Query, Response

from ..core.eval_debug import NoDebugData
from .engine import Engine
from .eval_debug_service import BadRef, Busy, DebugService
from .jobs import JobInfo
from .runs import RunStore
from .schemas.eval_debug import Cam, DebugInfo, Diagnosis, FrameDetail, FrameList

T = TypeVar("T")


def guard(fn: Callable[[], T]) -> T:
    try:
        return fn()
    except (BadRef, NoDebugData) as exc:
        raise HTTPException(404, str(exc)) from None
    except Busy as exc:
        raise HTTPException(409, str(exc)) from None
    except IndexError:
        raise HTTPException(404, "no such frame") from None
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from None


def register_eval_debug(app: FastAPI, engine: Engine, runs: RunStore) -> DebugService:
    svc = DebugService(engine, runs)
    base = "/api/runs/{run_id}/debug"

    @app.get(base, response_model=DebugInfo)
    def debug_info(run_id: str) -> DebugInfo:
        """Which combos of a run can be replayed. ``available=false`` for runs recorded before this feature."""
        return guard(lambda: svc.info(run_id))

    @app.get(base + "/{combo}/frames", response_model=FrameList)
    def debug_frames(run_id: str, combo: str) -> FrameList:
        """Every evaluated frame of a combo (pose, recorded detection, visible GT victims) plus the victim list."""
        return guard(lambda: svc.frame_list(run_id, combo))

    @app.get(base + "/{combo}/frames/{frame}", response_model=FrameDetail)
    def debug_frame(run_id: str, combo: str, frame: int, cam: Cam = "left") -> FrameDetail:
        """Re-render one frame and evaluate the stored graph: nodes, ROIs (both spaces), GT boxes, per-victim status.
        409 while a scene job (eval, diagnosis, maze load) holds the GL scene."""
        return guard(lambda: svc.frame_detail(run_id, combo, frame, cam))

    @app.get(
        base + "/{combo}/frames/{frame}/image",
        response_class=Response,
        responses={200: {"content": {"image/jpeg": {}, "image/png": {}}}},
    )
    def debug_image(
        run_id: str,
        combo: str,
        frame: int,
        cam: Cam = "left",
        node: int | None = Query(None, description="node id: that node's preview; omitted: the raw camera frame"),
        fmt: Literal["jpg", "png"] = "jpg",
    ) -> Response:
        def go() -> Response:
            b = svc.bundle(run_id, combo)
            if not 0 <= frame < len(b.frames):
                raise IndexError(frame)
            ev, bgr, _, _ = svc.frame_eval(run_id, b, frame, cam)
            img = bgr
            if node is not None:
                img = ev.previews.get(node)
                if img is None:
                    raise HTTPException(404, "that node has no preview")
            data, media = svc.encode(img, fmt)
            return Response(data, media_type=media, headers={"Cache-Control": "private, max-age=300"})

        return guard(go)

    @app.get(base + "/{combo}/diagnosis", response_model=Diagnosis)
    def debug_diagnosis(run_id: str, combo: str) -> Diagnosis:
        """The cached lost-stage diagnosis (404 when none or stale; start one with POST)."""

        def go() -> Diagnosis:
            svc.bundle(run_id, combo)  # NoDebugData for runs without debug data
            state, d = svc.diagnosis_state(run_id, combo)
            if d is None:
                raise HTTPException(404, f"diagnosis is {state}")
            return d

        return guard(go)

    @app.post(base + "/{combo}/diagnosis", response_model=JobInfo)
    def debug_diagnose(run_id: str, combo: str) -> JobInfo:
        """Start the lost-stage diagnosis of a whole combo as a cancellable GL job (cancel via `/api/jobs/{id}/cancel`).
        An already queued or running one for the same combo is returned instead."""
        return guard(lambda: svc.submit_diagnosis(run_id, combo))

    return svc
