"""Run the stream and render benchmarks against a temporary server, print a table, write JSON, compare to a baseline.

    uv run python scripts/perf/run.py                    # measure + print + write perf/last.json
    uv run python scripts/perf/run.py --check            # also exit 1 on regression vs perf/baseline.json
    uv run python scripts/perf/run.py --update-baseline  # save this run as perf/baseline.json

The baseline records the GPU name; on a different GPU the comparison is skipped with a warning (hardware varies).
Local only: needs a real GL driver, never run in hosted CI.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASELINE = ROOT / "perf" / "baseline.json"
LAST = ROOT / "perf" / "last.json"
SIZES = [(1440, 960), (2880, 1920)]

# (key, label, direction): +1 = higher is better, -1 = lower is better
STREAM_METRICS = [("fps", +1), ("interval_ms_p95", -1), ("key_latency_ms_p50", -1), ("kb_per_frame", -1)]
RENDER_METRICS = [("render_ms", -1), ("readback_ms", -1)]


def sh_json(cmd: list[str], **kw) -> dict:
    out = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True, **kw).stdout
    return json.loads(out[out.index("{"):])


def run_stream(secs: float) -> tuple[str, list[dict]]:
    tmp = tempfile.TemporaryDirectory(prefix="rcj-perf-")
    proc = subprocess.Popen(
        [sys.executable, "-m", "rcj_sim.server.cli", "--no-browser", "--port", "0", "--state-dir", f"{tmp.name}/state",
         "--runs-dir", f"{tmp.name}/runs", "--maze", "assets/sample_maze.json"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        url = None
        deadline = time.time() + 180
        while url is None:
            line = proc.stdout.readline()
            if not line and proc.poll() is not None:
                raise RuntimeError("server exited early")
            m = re.search(r"listening on http://(\S+?):(\d+)", line)
            if m:
                url, port = m.group(0), int(m.group(2))
            if time.time() > deadline:
                raise RuntimeError("server start timeout")
        while True:  # lifespan (GL init) finishes before the port accepts connections
            try:
                meta = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meta", timeout=2))
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.3)
        rows = [sh_json([sys.executable, str(HERE / "stream_bench.py"), "--port", str(port), "--w", str(w), "--h", str(h),
                         "--secs", str(secs)]) for w, h in SIZES]
        return meta["gl"]["renderer"], rows
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        tmp.cleanup()


def run_render(frames: int) -> dict:
    sizes = ",".join(f"{w}x{h}" for w, h in SIZES)
    return sh_json([sys.executable, str(HERE / "render_bench.py"), "--sizes", sizes, "--frames", str(frames)])


def flatten(res: dict) -> dict[str, float]:
    flat: dict[str, float] = {}
    for r in res["stream"]:
        for k, _ in STREAM_METRICS:
            if r.get(k) is not None:
                flat[f"stream {r['w']}x{r['h']} {k}"] = r[k]
    for r in res["render"]:
        for k, _ in RENDER_METRICS:
            flat[f"render {r['w']}x{r['h']} msaa{r['msaa']} {k}"] = r[k]
    return flat


def direction(name: str) -> int:
    return +1 if name.endswith(" fps") else -1


def print_table(res: dict) -> None:
    print(f"\nGPU: {res['gpu']}\n")
    print("stream (arena.main, drive key held, JPEG high)")
    print(f"{'size':>10} {'fps':>6} {'p50ms':>7} {'p95ms':>7} {'p99ms':>7} {'key->frame p50/p95 ms':>23} {'kB/frame':>9} {'MB/s':>6}")
    for r in res["stream"]:
        lat = f"{r['key_latency_ms_p50']}/{r['key_latency_ms_p95']}"
        print(f"{r['w']}x{r['h']:>5} {r['fps']:>6} {r['interval_ms_p50']:>7} {r['interval_ms_p95']:>7} {r['interval_ms_p99']:>7} {lat:>23} {r['kb_per_frame']:>9} {r['mb_per_s']:>6}")
    print("\nrender (in-process, per frame)")
    print(f"{'size':>10} {'msaa':>5} {'render ms':>10} {'fps':>7} {'readback ms':>12}")
    for r in res["render"]:
        print(f"{r['w']}x{r['h']:>5} {r['msaa']:>5} {r['render_ms']:>10} {r['render_fps']:>7} {r['readback_ms']:>12}")


def compare(res: dict, tol: float) -> int:
    if not BASELINE.exists():
        print("\nno perf/baseline.json: nothing to compare (use --update-baseline)")
        return 0
    base = json.loads(BASELINE.read_text())
    if base.get("gpu") != res["gpu"]:
        print(f"\nWARNING: baseline GPU {base.get('gpu')!r} != current {res['gpu']!r}; comparison skipped")
        return 0
    b, c = flatten(base), flatten(res)
    bad = 0
    print(f"\ncomparison vs baseline (tolerance {tol:.0%})")
    for name, bv in b.items():
        cv = c.get(name)
        if cv is None or not bv:
            continue
        change = (cv - bv) / bv * direction(name)  # positive = better
        noise = name.endswith("_ms") and abs(cv - bv) < 0.5  # sub-half-millisecond jitter is not a regression
        flag = "REGRESSION" if change < -tol and not noise else ""
        bad += bool(flag)
        if flag or abs(change) > tol / 2:
            print(f"  {name}: {bv} -> {cv} ({change:+.0%}) {flag}")
    print("  " + (f"{bad} regression(s)" if bad else "no regressions"))
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit 1 on regression vs perf/baseline.json")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--tolerance", type=float, default=0.25, help="allowed relative worsening (default 0.25)")
    ap.add_argument("--secs", type=float, default=8.0, help="stream measurement seconds per size")
    ap.add_argument("--frames", type=int, default=20, help="render frames per config")
    a = ap.parse_args()

    gpu, stream = run_stream(a.secs)
    render = run_render(a.frames)  # separate process, after the server is gone, so GL contexts never compete
    res = {"gpu": gpu, "stream": stream, "render": render["rows"]}
    print_table(res)
    LAST.parent.mkdir(exist_ok=True)
    LAST.write_text(json.dumps(res, indent=2) + "\n")
    rc = compare(res, a.tolerance) if a.check else 0
    if a.update_baseline:
        BASELINE.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nbaseline written: {BASELINE}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
