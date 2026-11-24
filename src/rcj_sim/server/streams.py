"""Binary frame streams: wire header, subscriptions, credits, latest-wins slots, adaptive JPEG, encode cache.

Spec: docs/WEB_MIGRATION_PLAN.md section 1.4 / 1.5. This module is GL-free. The engine thread asks the hub
whether a stream needs a render (:meth:`StreamHub.render_request`) and hands the pixels back with
:meth:`StreamHub.submit_frame`; two encoder threads turn them into JPEG and park the result in each
subscription's slot, from where the WebSocket sender task pulls it (:meth:`StreamHub.take_ready`).
"""

from __future__ import annotations

import itertools
import struct
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np

from .h264_encoder import H264Encoder, HAVE_H264

# -- wire header ---------------------------------------------------------------------------------

HEADER_VERSION = 1
MSG_FRAME = 1
CODEC_JPEG, CODEC_PNG, CODEC_H264, CODEC_RAW = 1, 2, 3, 4
FLAG_KEYFRAME, FLAG_FORCED, FLAG_META, FLAG_PLACEHOLDER = 1, 2, 4, 8

_HEADER = struct.Struct("<BBHIIBBHHHId")
HEADER_SIZE = 32
assert _HEADER.size == HEADER_SIZE


@dataclass(frozen=True)
class FrameHeader:
    sid: int
    frame_seq: int
    ack_input_seq: int
    codec: int
    flags: int
    width: int
    height: int
    meta_len: int
    payload_len: int
    server_time_ms: float
    version: int = HEADER_VERSION
    msg_type: int = MSG_FRAME


def pack_header(h: FrameHeader) -> bytes:
    return _HEADER.pack(
        h.version,
        h.msg_type,
        h.sid,
        h.frame_seq,
        h.ack_input_seq,
        h.codec,
        h.flags,
        h.width,
        h.height,
        h.meta_len,
        h.payload_len,
        h.server_time_ms,
    )


def unpack_header(data: bytes | memoryview) -> FrameHeader:
    if len(data) < HEADER_SIZE:
        raise ValueError(f"frame header needs {HEADER_SIZE} bytes, got {len(data)}")
    v, mt, sid, seq, ack, codec, flags, w, h, mlen, plen, t = _HEADER.unpack_from(data)
    return FrameHeader(sid, seq, ack, codec, flags, w, h, mlen, plen, t, version=v, msg_type=mt)


def pack_frame_message(h: FrameHeader, meta: bytes, payload: bytes) -> bytes:
    return pack_header(h) + meta + payload


def split_frame_message(data: bytes) -> tuple[FrameHeader, bytes, bytes]:
    h = unpack_header(data)
    meta = data[HEADER_SIZE : HEADER_SIZE + h.meta_len]
    payload = data[HEADER_SIZE + h.meta_len : HEADER_SIZE + h.meta_len + h.payload_len]
    return h, meta, payload


# -- encoding ------------------------------------------------------------------------------------

JPEG_444 = 0x111111
CREDITS = 4
MAX_DIM = 4096
MIN_DIM = 16
ADAPT_WINDOW_S = 2.0
ADAPT_RECOVER_S = 5.0
ADAPT_DROP_RATIO = 0.30


try:  # optional fast path: libjpeg-turbo through PyTurboJPEG (needs the system libturbojpeg)
    from turbojpeg import TJPF_BGR, TJPF_RGBA, TJSAMP_444, TurboJPEG

    _TJ_LOCAL = threading.local()
    TurboJPEG()  # probe: raises when the shared library is missing
    HAVE_TURBOJPEG = True
except Exception:  # noqa: BLE001 - ImportError or OSError/RuntimeError from the loader
    HAVE_TURBOJPEG = False

FMT_BGR = "bgr"
FMT_RGBA_FLIP = "rgba_flip"  # GL readback layout: RGBA, bottom row first


def _tj() -> Any:
    tj = getattr(_TJ_LOCAL, "tj", None)
    if tj is None:
        tj = _TJ_LOCAL.tj = TurboJPEG()
    return tj


def encode_jpeg(img: np.ndarray, quality: int, fmt: str = FMT_BGR, use_turbo: bool | None = None) -> bytes:
    """JPEG q``quality`` 4:4:4. ``fmt`` is ``bgr`` (HxWx3) or ``rgba_flip`` (raw GL readback, flipped here)."""
    turbo = HAVE_TURBOJPEG if use_turbo is None else (use_turbo and HAVE_TURBOJPEG)
    if fmt == FMT_RGBA_FLIP:
        img = cv2.flip(img, 0)
        if turbo:
            return _tj().encode(img, quality=int(quality), jpeg_subsample=TJSAMP_444, pixel_format=TJPF_RGBA)
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif turbo:
        return _tj().encode(
            np.ascontiguousarray(img), quality=int(quality), jpeg_subsample=TJSAMP_444, pixel_format=TJPF_BGR
        )
    ok, buf = cv2.imencode(
        ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality), cv2.IMWRITE_JPEG_SAMPLING_FACTOR, JPEG_444]
    )
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return buf.tobytes()


@dataclass(frozen=True)
class StreamSpec:
    key: str
    # JPEG quality per adaptive tier (tier 0 = best).
    qualities: tuple[int, ...] = (92, 85, 75, 65)
    # Fixed native size (cams); None = follows the largest subscriber request.
    fixed_size: tuple[int, int] | None = None


class Client(Protocol):
    """What the hub needs from a connection (implemented by the WebSocket layer)."""

    input_seq: int

    def notify(self) -> None: ...


@dataclass
class _Ready:
    seq: int
    w: int
    h: int
    flags: int
    jpeg: bytes
    meta: bytes
    codec: int = CODEC_JPEG


@dataclass
class Subscription:
    sid: int
    client: Any
    key: str
    w: int
    h: int
    dpr: float = 1.0
    tier: int = 0
    h264: bool = False
    credits: int = CREDITS
    pending: int = 0  # encodes in flight
    slot: _Ready | None = None
    h264_queue: deque[_Ready] = field(default_factory=deque)
    # adaptive quality bookkeeping
    win_start: float = field(default_factory=time.monotonic)
    win_frames: int = 0
    win_replaced: int = 0
    last_drop_t: float = 0.0
    dropped: int = 0
    sent: int = 0

    def available(self) -> int:
        queued = len(self.h264_queue) if self.h264 else (1 if self.slot is not None else 0)
        return self.credits - self.pending - queued


@dataclass
class RenderRequest:
    key: str
    w: int
    h: int
    forced: bool
    keyframe: bool


@dataclass
class _Stream:
    spec: StreamSpec
    subs: dict[int, Subscription] = field(default_factory=dict)
    seq: int = 0
    forced: bool = False
    keyframe: bool = False
    renders: int = 0


class StreamHub:
    """Thread-safe registry of streams and subscriptions with credit based backpressure."""

    def __init__(self, specs: list[StreamSpec], wake: Any = None, encoders: int | None = None) -> None:
        if encoders is None:
            import os

            encoders = min(8, max(4, os.cpu_count() or 4))
        self._lock = threading.Lock()
        self._streams = {s.key: _Stream(s) for s in specs}
        self._subs: dict[int, Subscription] = {}
        self._sid = itertools.count(1)
        self._wake = wake or (lambda: None)
        self._pool = ThreadPoolExecutor(max_workers=encoders, thread_name_prefix="encoder")
        # H.264 is stateful (P-frames reference prior frames), so encoding must be strictly FIFO on one thread.
        self._h264_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h264")
        self._cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
        self._h264_encoders: dict[str, H264Encoder] = {}
        self.encode_ms = 0.0
        self.encoded_bytes = 0
        self.encodes = 0
        self.cache_hits = 0
        self._closed = False

    # -- lifecycle --
    def close(self) -> None:
        self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._h264_pool.shutdown(wait=False, cancel_futures=True)
        for enc in self._h264_encoders.values():
            enc.close()
        self._h264_encoders.clear()

    @property
    def keys(self) -> list[str]:
        with self._lock:
            return list(self._streams)

    def has_stream(self, key: str) -> bool:
        with self._lock:
            return key in self._streams

    def add_stream(self, spec: StreamSpec) -> None:
        """Register a stream at runtime (per-tab vision streams); a no-op when the key exists."""
        with self._lock:
            self._streams.setdefault(spec.key, _Stream(spec))

    def remove_stream(self, key: str) -> None:
        """Drop a runtime stream and its subscriptions (clients just stop receiving frames)."""
        with self._lock:
            st = self._streams.pop(key, None)
            if st is not None:
                for sub in list(st.subs.values()):
                    self._subs.pop(sub.sid, None)

    # -- client side (any thread) --
    def subscribe(self, client: Any, key: str, w: int, h: int, dpr: float = 1.0, quality: str | None = None) -> Subscription:
        with self._lock:
            st = self._streams.get(key)
            if st is None:
                raise KeyError(key)
            use_h264 = HAVE_H264 and key == "arena.main" and bool(getattr(client, "wants_h264", False))
            sub = Subscription(next(self._sid), client, key, *self._clamp(st.spec, w, h), dpr=float(dpr), h264=use_h264)
            if quality == "low":
                sub.tier = min(2, len(st.spec.qualities) - 1)
            st.subs[sub.sid] = sub
            self._subs[sub.sid] = sub
            st.forced = st.keyframe = True
        self._wake()
        return sub

    def unsubscribe(self, client: Any, sid: int) -> bool:
        with self._lock:
            sub = self._subs.get(sid)
            if sub is None or sub.client is not client:
                return False
            self._drop(sub)
        self._wake()
        return True

    def unsubscribe_client(self, client: Any) -> None:
        with self._lock:
            for sub in [s for s in self._subs.values() if s.client is client]:
                self._drop(sub)
        self._wake()

    def resize(self, client: Any, sid: int, w: int, h: int, dpr: float | None = None) -> bool:
        with self._lock:
            sub = self._subs.get(sid)
            if sub is None or sub.client is not client:
                return False
            st = self._streams[sub.key]
            sub.w, sub.h = self._clamp(st.spec, w, h)
            if dpr is not None:
                sub.dpr = float(dpr)
            st.forced = st.keyframe = True
        self._wake()
        return True

    def keyframe(self, client: Any, sid: int) -> bool:
        with self._lock:
            sub = self._subs.get(sid)
            if sub is None or sub.client is not client:
                return False
            st = self._streams[sub.key]
            st.forced = st.keyframe = True
        self._wake()
        return True

    def force(self, key: str) -> None:
        """Make the next render request of ``key`` a forced keyframe (e.g. after the content changed)."""
        with self._lock:
            st = self._streams.get(key)
            if st is not None:
                st.forced = st.keyframe = True
        self._wake()

    def ack(self, client: Any, sid: int, seq: int | None = None) -> bool:  # noqa: ARG002
        with self._lock:
            sub = self._subs.get(sid)
            if sub is None or sub.client is not client:
                return False
            sub.credits = min(CREDITS, sub.credits + 1)
        client.notify()
        self._wake()
        return True

    def take_ready(self, client: Any) -> list[bytes]:
        """Pop the frame messages that may be sent now for ``client`` (consumes one credit each)."""
        out: list[bytes] = []
        now_ms = time.time() * 1000.0
        with self._lock:
            for sub in self._subs.values():
                if sub.client is not client or sub.credits <= 0:
                    continue
                if sub.h264:
                    while sub.h264_queue and sub.credits > 0:
                        r = sub.h264_queue.popleft()
                        sub.credits -= 1
                        sub.sent += 1
                        hdr = FrameHeader(
                            sub.sid, r.seq, int(getattr(client, "input_seq", 0)), r.codec, r.flags, r.w, r.h,
                            len(r.meta), len(r.jpeg), now_ms,
                        )
                        out.append(pack_frame_message(hdr, r.meta, r.jpeg))
                    continue
                if sub.slot is None:
                    continue
                r, sub.slot = sub.slot, None
                sub.credits -= 1
                sub.sent += 1
                hdr = FrameHeader(
                    sub.sid, r.seq, int(getattr(client, "input_seq", 0)), r.codec, r.flags, r.w, r.h,
                    len(r.meta), len(r.jpeg), now_ms,
                )
                out.append(pack_frame_message(hdr, r.meta, r.jpeg))
        return out

    # -- engine side --
    def has_subscribers(self, key: str) -> bool:
        st = self._streams.get(key)
        return bool(st and st.subs)

    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subs)

    def render_request(self, key: str, consume: bool = True) -> RenderRequest | None:
        """Size/forced info if some subscriber of ``key`` could take a frame now, else None.

        ``consume=False`` peeks without clearing the forced/keyframe flags.
        """
        with self._lock:
            st = self._streams.get(key)
            if st is None or not any(s.available() > 0 for s in st.subs.values()):
                return None
            spec = st.spec
            if spec.fixed_size:
                w, h = spec.fixed_size
            else:
                w = max(s.w for s in st.subs.values())
                h = max(s.h for s in st.subs.values())
            req = RenderRequest(key, w, h, st.forced, st.keyframe)
            if consume:
                st.forced = st.keyframe = False
            return req

    def submit_frame(self, req: RenderRequest, bgr: np.ndarray, meta: bytes = b"", fmt: str = FMT_BGR) -> int:
        """Called by the engine thread after rendering ``req``; encodes and parks the frame per subscription."""
        h, w = bgr.shape[:2]
        flags = FLAG_KEYFRAME | (FLAG_FORCED if req.forced else 0) | (FLAG_META if meta else 0)
        with self._lock:
            st = self._streams.get(req.key)
            if st is None:  # the stream was removed while rendering
                return 0
            st.seq += 1
            st.renders += 1
            seq = st.seq
            by_q: dict[int, list[int]] = {}
            h264_sids: list[int] = []
            for sub in st.subs.values():
                sub.pending += 1
                if sub.h264:
                    h264_sids.append(sub.sid)
                else:
                    by_q.setdefault(st.spec.qualities[sub.tier], []).append(sub.sid)
        for q, sids in by_q.items():
            self._pool.submit(self._encode_job, req.key, seq, q, bgr, sids, w, h, flags, meta, fmt)
        if h264_sids:
            self._h264_pool.submit(
                self._h264_job, req.key, seq, bgr, h264_sids, w, h, flags, meta, fmt, req.keyframe or req.forced
            )
        return seq

    def wants_push(self, key: str) -> bool:
        """Push producers (``robot.*``): True while some subscriber of ``key`` could take a frame now."""
        with self._lock:
            st = self._streams.get(key)
            return bool(st and any(s.available() > 0 for s in st.subs.values()))

    def push_jpeg(self, key: str, jpeg: bytes, w: int, h: int, meta: bytes = b"") -> int:
        """Push producer: park an already encoded JPEG (no re-encode) in every subscriber's latest-wins slot.

        Returns the frame seq, or 0 when the stream is unknown or has no subscribers. Callable from any thread.
        """
        notify: set[Any] = set()
        with self._lock:
            st = self._streams.get(key)
            if st is None or not st.subs:
                return 0
            st.seq += 1
            st.renders += 1
            flags = FLAG_KEYFRAME | (FLAG_FORCED if st.forced else 0) | (FLAG_META if meta else 0)
            st.forced = st.keyframe = False
            for sub in st.subs.values():
                if sub.slot is not None:
                    sub.dropped += 1
                sub.slot = _Ready(st.seq, int(w), int(h), flags, jpeg, meta)
                notify.add(sub.client)
            seq = st.seq
        for c in notify:
            c.notify()
        return seq

    def renders(self, key: str) -> int:
        st = self._streams.get(key)
        return st.renders if st else 0

    def subscription_info(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"sid": s.sid, "key": s.key, "credits": s.credits, "tier": s.tier, "dropped": s.dropped, "sent": s.sent}
                for s in self._subs.values()
            ]

    # -- internals --
    @staticmethod
    def _clamp(spec: StreamSpec, w: int, h: int) -> tuple[int, int]:
        if spec.fixed_size:
            return spec.fixed_size
        return max(MIN_DIM, min(MAX_DIM, int(w))), max(MIN_DIM, min(MAX_DIM, int(h)))

    def _drop(self, sub: Subscription) -> None:
        self._subs.pop(sub.sid, None)
        st = self._streams.get(sub.key)
        if st is not None:
            st.subs.pop(sub.sid, None)

    def _encode_job(
        self, key: str, seq: int, q: int, bgr: np.ndarray, sids: list[int], w: int, h: int, flags: int, meta: bytes,
        fmt: str = FMT_BGR,
    ) -> None:
        jpeg: bytes | None = None
        try:
            with self._lock:
                jpeg = self._cache.get((key, seq, q))
                if jpeg is not None:
                    self.cache_hits += 1
            if jpeg is None:
                t0 = time.perf_counter()
                jpeg = encode_jpeg(bgr, q, fmt)
                ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._cache[(key, seq, q)] = jpeg
                    while len(self._cache) > 8:
                        self._cache.popitem(last=False)
                    self.encode_ms = ms if self.encodes == 0 else self.encode_ms * 0.8 + ms * 0.2
                    self.encoded_bytes = len(jpeg)
                    self.encodes += 1
        except Exception:  # noqa: BLE001
            import logging

            logging.getLogger(__name__).exception("jpeg encode failed")
        now = time.monotonic()
        notify: set[Any] = set()
        with self._lock:
            for sid in sids:
                sub = self._subs.get(sid)
                if sub is None:
                    continue
                sub.pending = max(0, sub.pending - 1)
                if jpeg is None:
                    continue
                replaced = sub.slot is not None
                sub.slot = _Ready(seq, w, h, flags, jpeg, meta)
                self._adapt(sub, replaced, now)
                notify.add(sub.client)
        for c in notify:
            c.notify()
        if jpeg is None:
            self._wake()

    def _h264_job(
        self, key: str, seq: int, bgr: np.ndarray, sids: list[int], w: int, h: int, flags: int, meta: bytes,
        fmt: str = FMT_BGR, force_keyframe: bool = False,
    ) -> None:
        payload: bytes | None = None
        is_key = False
        ew, eh = max(2, int(w) & ~1), max(2, int(h) & ~1)
        try:
            enc = self._h264_encoders.get(key)
            if enc is None or enc.width != ew or enc.height != eh:
                if enc is not None:
                    enc.close()
                enc = H264Encoder(ew, eh)
                self._h264_encoders[key] = enc
                force_keyframe = True
            t0 = time.perf_counter()
            payload, is_key = enc.encode(bgr, fmt, force_keyframe=force_keyframe)
            ms = (time.perf_counter() - t0) * 1000.0
            if payload:
                with self._lock:
                    self.encode_ms = ms if self.encodes == 0 else self.encode_ms * 0.8 + ms * 0.2
                    self.encoded_bytes = len(payload)
                    self.encodes += 1
            else:
                payload = None
        except Exception:  # noqa: BLE001
            import logging

            logging.getLogger(__name__).exception("h264 encode failed")
            payload = None

        au_flags = (flags & ~FLAG_KEYFRAME) | (FLAG_KEYFRAME if is_key else 0)
        notify: set[Any] = set()
        with self._lock:
            for sid in sids:
                sub = self._subs.get(sid)
                if sub is None:
                    continue
                sub.pending = max(0, sub.pending - 1)
                if payload is None:
                    continue
                if is_key and sub.h264_queue:
                    sub.dropped += len(sub.h264_queue)
                    sub.h264_queue.clear()
                sub.h264_queue.append(_Ready(seq, ew, eh, au_flags, payload, meta, codec=CODEC_H264))
                notify.add(sub.client)
        for c in notify:
            c.notify()
        if payload is None:
            self._wake()

    def _adapt(self, sub: Subscription, replaced: bool, now: float) -> None:
        """Adaptive JPEG tier: >30 % replaced frames in a 2 s window steps down, 5 s calm steps back up."""
        sub.win_frames += 1
        if replaced:
            sub.win_replaced += 1
            sub.dropped += 1
        if now - sub.win_start < ADAPT_WINDOW_S:
            return
        st = self._streams.get(sub.key)
        if st is None:
            return
        n_tiers = len(st.spec.qualities)
        if sub.win_frames and sub.win_replaced / sub.win_frames > ADAPT_DROP_RATIO:
            if sub.tier < n_tiers - 1:
                sub.tier += 1
            sub.last_drop_t = now
        elif sub.tier > 0 and now - sub.last_drop_t >= ADAPT_RECOVER_S:
            sub.tier -= 1
            sub.last_drop_t = now
        sub.win_start = now
        sub.win_frames = sub.win_replaced = 0
