# CLAUDE.md

RoboCupJunior Rescue Maze 2027 simulator + vision/ML studio for a Raspberry Pi CM5 robot with dual side-mounted 160° fisheye cameras. Python 3.13 (`uv`), ModernGL + GLFW, Dear ImGui (`imgui-bundle`), OpenCV, PyTorch → ONNX, C++20 export for the CM5. Docs/README are in German; code and commits are in English.

## Commands

```bash
uv sync                                   # install deps into .venv
uv run rcj-sim                            # launch (default maze: assets/sample_maze.json)
uv run rcj-sim --maze assets/practice-2027.rcjmaze.json --calib path/to/fisheye_calib.json
uv run pytest -q                          # full suite (~55 tests, ~15 s, needs a GL context via GLFW hidden window)
uv run pytest tests/test_vision_pipeline.py -k cognitive   # single test
```

Web: `npm --prefix web run gen:api` regenerates the API types, `npm --prefix web run check` runs tsc, oxlint and vitest, `npm --prefix web run dev` starts Vite (proxies `/api` and `/ws` to :8000).

Tests create a hidden GLFW window (`tests/conftest.py::gl_ctx`), so they need a display (X11/Wayland); there is no pure-headless mode.

## Architecture

`src/rcj_sim/` (entry: `main.py:main`):

| Package | Role |
|---|---|
| `core/` | Headless domain: `maze_schema` (v1.0 JSON + RCJMaze 2027.1 `.rcjmaze.json` loader), `maze_generator`, `robot_controller` (kinematics, ToF raycasts, PID, frontier-BFS explorer, SLAM map, victim signaling), `maze_evaluator` (stepwise eval sessions), `app_context` (`AppContext` = GL ctx, renderer, rig, robot, lighting, resources), `live_api` (HTTP API, port 8765) |
| `render/` | `pbr_renderer` (Cook-Torrance, Poisson shadows, overhead diffusers, robot LEDs), `fisheye_rig` (cubemap → Kannala-Brandt 4:3 fisheye), `mesh_builder`, `textures`, GLSL in `shaders/` |
| `vision/` | Node-graph OpenCV/ONNX pipeline: `graph.py`, `registry.py` (plugin node registry), `nodes/*`, `presets.py`, `cpp_export.py` (graph → C++ `pipeline.hpp` for `cm5/rcj_vision_stream.cpp`), `genetic_evolver.py`, `gl_interop.py` (GL texture ↔ BGR numpy) |
| `evolution/` | Pluggable ask/tell ROI-pipeline evolution backends (CGP+NSGA-II, random baseline). See `docs/EVOLUTION_BACKEND.md` |
| `dataset/` | Synthetic data: `synth_2d` (fast 2D), `exporter_3d` + `pose_sampler` + `studio_scene` (3D PBR captures), `cnn_trainer` (torch, lazy-imported; `MODEL_REGISTRY`, ONNX export/test) |
| `hardware/` | CM5 clients over SSH + HTTP: `cm5_vision_hub` (deploy/compile C++ streamer, telemetry), `pi_calib_hub` (libcamera stream, checkerboard calibration, power), `cm5_transport` |
| `ui/` | ImGui shell: `overlay.py` (top bar, status strip, dockspace, workspace routing), `theme.py` (palette tokens, fonts), `components.py`, `command_palette.py` (Ctrl+K), `state.py` (`UIState` + `UIActions`), `tasks.py` (`BackgroundTaskManager`), `panels/*` |

Top-level `src/rcj_sim/*.py` other than `main.py` are **backward-compat re-export shims**. Import from the real subpackages in new code.

### Main loop / UI pattern
- `main.py` owns the GLFW loop: input → physics step → scene-signature-gated rig render → `draw_hud()` → then it consumes `UIActions` flags and request flags set by panels (load maze, generate, export, capture victim, eval steps, evolve requests).
- Panels **don't call heavy backend code directly**. They set flags on `UIState`/`UIActions`, or start work through `ui_state.tasks` (background threads; `poll_completed()` runs callbacks on the UI thread). Long jobs are Python generators sliced per frame (dataset export ~25 ms/frame, eval ~14 ms/frame).
- GL objects can only be touched on the main thread. Worker threads produce numpy; the main thread uploads the textures.
- `ui_state.active_workspace` (0–7) selects the screen. Studios: Arena {0,1,6}, Perception {2,3,4,7}, Hardware {5}.

### Data & assets
- Mazes: `assets/*.rcjmaze.json` (spec: `RCJMAZE_2027_SPEC.md`). Vision pipelines: `assets/vision_pipelines/*.json`. Victim presets: `configs/victim_presets/`. Datasets: `datasets/` (gitignored). Models/presets: `models/`.
- `.cache/` holds tessellated STEP profiles and PBR texture caches (gitignored).
- `cm5/rcj_vision_stream.cpp` is the on-robot streamer. The generated `cm5/pipeline.hpp` is gitignored. `deploy.sh` and `scripts/pi_libcamera_calib.py` run on the Pi.

## Conventions
- Conventional Commits (`feat(scope):`, `fix(scope):`, `refactor(scope):`, `docs:`, `test(scope):`, `chore:`). Keep commits small and atomic, and reference GitHub issues (`#n`).
- Work on feature branches and open PRs against `master`. Never force-push `master`.
- Never commit `.cache/`, `.venv/`, `.idea/`, `imgui.ini`, `datasets/`, or generated C++.
- Run `uv run pytest -q` before committing.
- Web API types: never hand-edit or hand-merge `web/src/api/openapi.json` / `schema.d.ts`; after changing any server model or route run `npm --prefix web run gen:api` and commit the result (`tests/test_openapi_drift.py` enforces it).
- Python ≥3.11 with `from __future__ import annotations`. Keep heavy imports (torch, onnx) lazy.
- UI colors and sizes must come from `ui/theme.py` tokens, not hardcoded RGBA.

## Known issues
`docs/APP_AUDIT.md` lists known bugs (some are already fixed; verify before acting on it).
