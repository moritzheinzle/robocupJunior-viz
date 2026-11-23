"""GL-pull stream ``data.victim``: the last Victim Studio capture, fisheye-projected at native size.

A capture renders (and reads back) on the engine thread, :meth:`DataStreams.capture`, and parks the BGR frame plus its
meta; :meth:`DataStreams.tick` hands it to the hub whenever a subscriber has a free credit and a frame is due (new
capture, or a forced frame on subscribe/resize/keyframe). Same contract as ``arena_streams``.
"""

from __future__ import annotations

import random
import time

import numpy as np

from ..core.app_context import AppContext
from ..dataset.victim_studio import CaptureResult, VictimStudioConfig, capture_victim_view
from .schemas.data import (
    CaptureResponse,
    VictimFrameMeta,
    VictimLightingMeta,
    VictimNoiseMeta,
    VictimPoseMeta,
)
from .streams import StreamHub, StreamSpec

STREAM_VICTIM = "data.victim"
VICTIM_SIZE = (640, 480)  # the fisheye rig output (AppContext builds the rig at this size)
DATA_SPECS = [StreamSpec(STREAM_VICTIM, qualities=(92, 85, 75, 65), fixed_size=VICTIM_SIZE)]


def build_meta(cap: CaptureResult, seq: int, seed: int, noise_enabled: bool) -> VictimFrameMeta:
    sp, v = cap.pose, cap.victim
    lt = sp.lighting
    return VictimFrameMeta(
        capture_seq=seq,
        seed=seed,
        w=cap.frame_size[0],
        h=cap.frame_size[1],
        bbox=[int(x) for x in cap.bbox] if cap.bbox is not None else None,
        label=v.subtype,
        victim_id=v.id,
        victim_type=str(v.type),
        victim_subtype=v.subtype,
        mode=cap.mode,
        category=cap.category,
        location=cap.location,
        studio_config=cap.studio_config,
        pose=VictimPoseMeta(dist_cm=sp.dist_m * 100.0, height_cm=sp.cam_height_m * 100.0, yaw_deg=sp.yaw_deg),
        lighting=VictimLightingMeta(
            led=float(lt.led_left_brightness),
            exposure=float(lt.exposure),
            kelvin=float(lt.overhead_lights[0].kelvin) if lt.overhead_lights else 0.0,
            surface_noise=float(lt.surface_noise),
        ),
        noise=VictimNoiseMeta(
            grain=float(sp.grain_sigma),
            jpeg_quality=int(sp.jpeg_quality),
            motion_blur_k=int(sp.motion_blur_k),
            vignette=float(sp.vignette_strength),
            chromatic_px=float(sp.chromatic_shift_px),
        ),
        noise_applied=noise_enabled,
    )


class DataStreams:
    def __init__(self, hub: StreamHub) -> None:
        self.hub = hub
        self.seq = 0
        self._sent_seq = 0
        self._image: np.ndarray | None = None
        self._meta: VictimFrameMeta | None = None
        self.renders = 0

    @property
    def latest_image(self) -> np.ndarray | None:
        """The last capture's BGR frame (the Vision ``studio`` source); ``seq`` changes with every capture."""
        return self._image

    @property
    def last_meta(self) -> VictimFrameMeta | None:
        return self._meta

    def capture(self, app: AppContext, cfg: VictimStudioConfig, seed: int | None = None) -> CaptureResponse:
        """Render a new victim view (engine thread) and queue it for the ``data.victim`` stream."""
        t0 = time.perf_counter()
        if seed is None:
            seed = random.SystemRandom().randrange(2**31)
        rng = random.Random(seed)
        np_state = np.random.get_state()  # apply_sensor_noise draws the blur angle from the global numpy RNG
        np.random.seed(seed)
        try:
            cap = capture_victim_view(app, cfg, rng, read_image=True)
        finally:
            np.random.set_state(np_state)
        assert cap.image is not None
        self.seq += 1
        self._image = cap.image
        self._meta = build_meta(cap, self.seq, seed, cfg.noise_var.enabled)
        self.hub.force(STREAM_VICTIM)
        return CaptureResponse(**self._meta.model_dump(), ms=round((time.perf_counter() - t0) * 1000.0, 2))

    def tick(self) -> None:
        """Engine thread, once per loop iteration: submit the last capture when a subscriber is due a frame."""
        if self._image is None or self._meta is None:
            return
        hub = self.hub
        req = hub.render_request(STREAM_VICTIM, consume=False)
        if req is None or not (req.forced or self._sent_seq != self.seq):
            return
        req = hub.render_request(STREAM_VICTIM)
        if req is None:
            return
        self._sent_seq = self.seq
        self.renders += 1
        hub.submit_frame(req, self._image, meta=self._meta.model_dump_json().encode())

