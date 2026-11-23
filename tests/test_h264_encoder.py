from __future__ import annotations

import numpy as np
import pytest

from rcj_sim.server.h264_encoder import HAVE_H264, H264Encoder
from rcj_sim.server.streams import CODEC_H264, FMT_RGBA_FLIP, StreamHub, StreamSpec


def test_h264_encoder_produces_annex_b_keyframe_and_delta() -> None:
    if not HAVE_H264:
        pytest.skip("PyAV H.264 encoder unavailable")
    enc = H264Encoder(160, 120)
    try:
        frame = np.zeros((120, 160, 4), dtype=np.uint8)
        frame[:, :, 1] = 200
        au1, key1 = enc.encode(frame, FMT_RGBA_FLIP, force_keyframe=True)
        assert key1 is True
        assert b"\x00\x00\x00\x01" in au1 or b"\x00\x00\x01" in au1

        au2, _ = enc.encode(frame, FMT_RGBA_FLIP, force_keyframe=False)
        assert len(au2) > 0
    finally:
        enc.close()


def test_stream_hub_negotiates_h264_for_arena_main() -> None:
    if not HAVE_H264:
        pytest.skip("PyAV H.264 encoder unavailable")

    class _Client:
        wants_h264 = True
        input_seq = 7

        def notify(self) -> None:
            pass

    hub = StreamHub([StreamSpec("arena.main")])
    try:
        c = _Client()
        hub.subscribe(c, "arena.main", 160, 120)
        req = hub.render_request("arena.main")
        assert req is not None
        hub.submit_frame(req, np.zeros((120, 160, 4), dtype=np.uint8), fmt=FMT_RGBA_FLIP)
        # Wait briefly for encoder thread
        import time

        deadline = time.time() + 5.0
        msgs: list[bytes] = []
        while time.time() < deadline and not msgs:
            msgs = hub.take_ready(c)
            if not msgs:
                time.sleep(0.01)
        assert len(msgs) == 1
        assert msgs[0][12] == CODEC_H264
        assert int.from_bytes(msgs[0][8:12], "little") == 7
    finally:
        hub.close()
