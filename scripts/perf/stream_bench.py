"""WebSocket stream benchmark: connect to a running rcj-sim server, subscribe ``arena.main``, hold a key (default "d": turn in place, so the robot never stops against a wall and frames keep flowing).

Reports delivered fps, frame-interval percentiles, key-to-frame latency (``input.key`` seq vs ``ack_input_seq`` in the
32-byte frame header), MB/s and kB/frame. NOTE: ``--w/--h`` are DEVICE pixels (the server renders exactly w x h).

    uv run python scripts/perf/stream_bench.py --port 8000 --w 1440 --h 960
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import struct
import time

import websockets

# FRAME_HEADER in schemas/ws.py: [2]=stream id, [3]=frame seq, [4]=ack_input_seq
HDR = struct.Struct("<BBHIIBBHHHId")


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, round(p / 100 * (len(s) - 1)))]


async def run(host: str, port: int, w: int, h: int, secs: float, warmup: float, quality: str, a_key: str = "d") -> dict:
    async with websockets.connect(f"ws://{host}:{port}/ws", max_size=None) as ws:
        await ws.send(json.dumps({"t": "hello", "caps": {"jpeg": True}}))
        await ws.send(json.dumps({"t": "stream.sub", "key": "arena.main", "w": w, "h": h, "dpr": 1, "quality": quality}))
        await ws.send(json.dumps({"t": "input.key", "k": a_key, "down": True, "seq": 1}))
        t0 = time.perf_counter()
        t_first: float | None = None
        t_meas: float | None = None
        seq = 1
        sent_at: dict[int, float] = {1: t0}
        arrivals: list[float] = []
        sizes: list[int] = []
        lat: list[float] = []
        while True:
            now = time.perf_counter()
            if (t_meas is not None and now - t_meas >= secs) or now - t0 > secs + warmup + 30:
                break
            try:
                m = await asyncio.wait_for(ws.recv(), 0.5)
            except asyncio.TimeoutError:
                continue
            if isinstance(m, str):
                d = json.loads(m)
                if d.get("t") == "error":
                    print("server error:", d)
                continue
            now = time.perf_counter()
            hd = HDR.unpack_from(m, 0)
            await ws.send(json.dumps({"t": "stream.ack", "sid": hd[2], "seq": hd[3]}))
            if t_first is None:
                t_first = now - t0
                t_meas = now + warmup
            ts = sent_at.pop(hd[4], None)  # first frame that acknowledges a seq: key-to-frame latency
            if ts is not None and t_meas is not None and now >= t_meas:
                lat.append((now - ts) * 1000)
            if t_meas is not None and now >= t_meas:
                arrivals.append(now)
                sizes.append(len(m))
                # re-send the held key with a fresh seq about every 0.5 s to sample latency
                if now - max(sent_at.values(), default=0.0) > 0.5:
                    seq += 1
                    sent_at[seq] = now
                    await ws.send(json.dumps({"t": "input.key", "k": a_key, "down": True, "seq": seq}))
        await ws.send(json.dumps({"t": "input.key", "k": a_key, "down": False}))
    dur = (arrivals[-1] - arrivals[0]) if len(arrivals) > 1 else 0.0
    iv = [(b - a) * 1000 for a, b in zip(arrivals, arrivals[1:])]
    total = sum(sizes)
    return {
        "w": w,
        "h": h,
        "frames": len(arrivals),
        "first_frame_s": round(t_first, 2) if t_first is not None else None,
        "fps": round((len(arrivals) - 1) / dur, 2) if dur > 0 else 0.0,
        "interval_ms_p50": round(pct(iv, 50), 1),
        "interval_ms_p95": round(pct(iv, 95), 1),
        "interval_ms_p99": round(pct(iv, 99), 1),
        "key_latency_ms_p50": round(statistics.median(lat), 1) if lat else None,
        "key_latency_ms_p95": round(pct(lat, 95), 1) if lat else None,
        "latency_samples": len(lat),
        "kb_per_frame": round(total / len(sizes) / 1000, 1) if sizes else 0.0,
        "mb_per_s": round(total / dur / 1e6, 2) if dur > 0 else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--w", type=int, default=1440, help="requested width in DEVICE pixels")
    ap.add_argument("--h", type=int, default=960, help="requested height in DEVICE pixels")
    ap.add_argument("--secs", type=float, default=8.0, help="measured duration")
    ap.add_argument("--warmup", type=float, default=1.5)
    ap.add_argument("--key", default="d", help="key to hold (d = turn in place; w = drive forward, stalls at the first wall)")
    ap.add_argument("--quality", choices=("low", "high"), default="high")
    a = ap.parse_args()
    print(json.dumps(asyncio.run(run(a.host, a.port, a.w, a.h, a.secs, a.warmup, a.quality, a.key)), indent=2))


if __name__ == "__main__":
    main()
