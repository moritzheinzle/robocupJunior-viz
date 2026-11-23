"""In-process render benchmark: starts an Engine and times scene render and readback per frame via ``engine.call``.

    uv run python scripts/perf/render_bench.py [--sizes 1440x960,2880x1920] [--msaa 4,1] [--frames 20]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from rcj_sim.core.math3d import mat4_look_at, mat4_perspective
from rcj_sim.server.engine import Engine

_UP = np.array([0, 1, 0], dtype=np.float32)


def bench(app, sizes: list[tuple[int, int]], msaas: list[int], n: int) -> list[dict]:
    out = []
    robot = app.robot
    robot_model = robot.model_matrix()
    _l, _lr, _r, _rr, led_pos, led_dir = robot.side_cameras_and_leds()
    app.renderer.begin_frame(app.lighting, led_pos=led_pos, led_dir=led_dir)
    app.renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=app.lighting)
    for w, h in sizes:
        for ss in msaas:
            fbo, resolve, _tex = app.resources.ensure_msaa_sim_fbo(app.ctx, w, h, ss)
            pos = app.orbit.position()
            vp = mat4_perspective(48.0, w / h, 0.03, 25.0) @ mat4_look_at(pos, app.orbit.target, _UP)

            def frame() -> None:
                app.renderer.render_scene(fbo=fbo, viewport=(0, 0, w, h), vp_matrix=vp, cam_pos=pos, robot_model=robot_model,
                                          led_pos=led_pos, led_dir=led_dir, lighting=app.lighting, include_robot=True)
                if ss > 1:
                    app.ctx.copy_framebuffer(resolve, fbo)
                app.ctx.finish()

            for _ in range(3):
                frame()
            t = time.perf_counter()
            for _ in range(n):
                frame()
            ms = (time.perf_counter() - t) / n * 1000
            t = time.perf_counter()
            for _ in range(n):
                resolve.read(components=4, alignment=1)
            rb = (time.perf_counter() - t) / n * 1000
            out.append({"w": w, "h": h, "msaa": ss, "render_ms": round(ms, 2), "readback_ms": round(rb, 2), "render_fps": round(1000 / ms, 1)})
    return out


def run(sizes: list[tuple[int, int]], msaas: list[int], n: int) -> dict:
    e = Engine().start()
    try:
        gpu = e.gl_info.renderer
        rows = e.call(lambda app: bench(app, sizes, msaas, n)).result(600)
    finally:
        e.stop()
    return {"gpu": gpu, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="1440x960,2880x1920")
    ap.add_argument("--msaa", default="4,1")
    ap.add_argument("--frames", type=int, default=20)
    a = ap.parse_args()
    sizes = [tuple(int(v) for v in s.split("x")) for s in a.sizes.split(",")]
    print(json.dumps(run(sizes, [int(m) for m in a.msaa.split(",")], a.frames), indent=2))


if __name__ == "__main__":
    main()
