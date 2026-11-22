"""The web client's protocol tests parse bytes produced by the Python packer; keep that fixture in sync.

Regenerate with ``RCJ_UPDATE_FIXTURES=1 uv run pytest tests/test_frame_fixture.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from rcj_sim.server.streams import FrameHeader, pack_frame_message

FIXTURE = Path(__file__).resolve().parents[1] / "web" / "src" / "ws" / "fixtures" / "frame.json"


def build() -> dict:
    meta = json.dumps({"boxes": [{"x": 1, "y": 2, "w": 3, "h": 4, "label": "H"}]}).encode()
    payload = bytes(range(16))
    hdr = FrameHeader(
        sid=513, frame_seq=0xDEADBEEF, ack_input_seq=77, codec=1, flags=0b0111, width=2400, height=1300,
        meta_len=len(meta), payload_len=len(payload), server_time_ms=1.7e12 + 0.25,
    )
    return {
        "hex": pack_frame_message(hdr, meta, payload).hex(),
        "sid": hdr.sid, "frame_seq": hdr.frame_seq, "ack_input_seq": hdr.ack_input_seq, "codec": hdr.codec,
        "flags": hdr.flags, "width": hdr.width, "height": hdr.height, "server_time_ms": hdr.server_time_ms,
        "meta": json.loads(meta), "payload_hex": payload.hex(),
    }


def test_frame_fixture_in_sync() -> None:
    fresh = build()
    if os.environ.get("RCJ_UPDATE_FIXTURES"):
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(fresh, indent=2) + "\n")
    assert json.loads(FIXTURE.read_text()) == fresh
