# CLAUDE.md

RoboCupJunior Rescue Maze 2027 simulator + vision/ML studio for a Raspberry Pi CM5 robot with dual side-mounted 160° fisheye cameras. Python 3.13 (`uv`), ModernGL (EGL or hidden GLFW window), FastAPI + one multiplexed WebSocket, React 19 + Vite + TypeScript frontend, OpenCV, PyTorch → ONNX, C++20 export for the CM5. Docs/README are in German (except `docs/WEB_*.md`); code and commits are in English. Architecture and protocol: `docs/WEB_ARCHITECTURE.md`.

## Commands

```bash
uv sync                                   # install Python deps into .venv
npm --prefix web ci                       # install web deps
npm --prefix web run build                # tsc -b && vite build -> web/dist (served by the server)
uv run rcj-sim                            # web server, opens the browser (--no-browser to skip; `rcj-sim-web` is an alias)
uv run rcj-sim --maze assets/practice-2027.rcjmaze.json --calib path/to/fisheye_calib.json
uv run pytest -q                          # Python suite (needs a GL context: EGL or a GLFW hidden window)
uv run pytest tests/test_vision_pipeline.py -k cognitive   # single test
```

Web (`npm --prefix web run <script>`):
- `dev`: Vite with HMR, proxies `/api` and `/ws` to :8000 (run `uv run rcj-sim --no-browser` next to it).
- `check`: `tsc -b`, oxlint and vitest. Run before committing web changes.
- `build`: production build into `web/dist`.
- `gen:api`: regenerates `web/src/api/openapi.json` and `schema.d.ts` from the server models.
- `shots`: Playwright screenshot harness (`-- --section arena[,__ds] [--themes light,dark]`; needs `build` first).
- e2e: `cd web && npx playwright test` (or `npm --prefix web run e2e`, which builds first). One real server for the whole run, see `web/e2e/global-setup.ts`.

`rcj-sim` options (as of X1/#89): `--maze`, `--calib`, `--host`, `--port`, `--gl auto|egl|glfw`, `--state-dir`, `--runs-dir`, `--live-api`, `--live-api-port`, `--token` (no-op for now), `--dev`, `--no-browser`. `--live-api` serves the Live HTTP API on 127.0.0.1:8765.

## Architecture

`src/rcj_sim/` (entry: `main.py:main`, server entry `server/cli.py`):

| Package | Role |
|---|---|
| `server/` | FastAPI app: `engine` (the GL thread), `streams` (binary frame hub), `ws` + `topics` (WebSocket + JSON topic bus), `jobs` (job manager), `settings` and `runs` (persistent stores), one `*_api.py` per section plus `*_streams.py` / `*_service.py` helpers, `schemas/` (pydantic models, also the OpenAPI source), `spa` (serves `web/dist`) |
| `web/` (repo root) | React frontend: `src/app` (shell, routes, palette), `src/ds` (design system, tokens), `src/features/*` (one folder per section), `src/lib`, `src/ws` (socket, 32-byte frame protocol, streams, topics), `src/api` (generated types, client), `e2e/` (Playwright) |
| `core/` | Headless domain: `maze_schema` (v1.0 JSON + RCJMaze 2027.1 loader), `maze_generator`, `maze_rules`, `robot_controller` (kinematics, ToF raycasts, PID, frontier-BFS explorer, SLAM map, victim signaling), `maze_evaluator`, `sim_tick`, `app_context` (`AppContext` = GL ctx, renderer, rig, robot, lighting, resources), `live_api` |
| `render/` | `pbr_renderer` (Cook-Torrance, Poisson shadows, overhead diffusers, robot LEDs), `fisheye_rig` (cubemap → Kannala-Brandt 4:3 fisheye), `mesh_builder`, `textures`, GLSL in `shaders/` |
| `vision/` | Node-graph OpenCV/ONNX pipeline: `graph.py`, `registry.py` (plugin node registry), `nodes/*`, `presets.py`, `cpp_export.py` (graph → C++ `pipeline.hpp` for `cm5/rcj_vision_stream.cpp`), `gl_interop.py` |
| `evolution/` | Pluggable ask/tell ROI-pipeline evolution backends (CGP+NSGA-II, random baseline). See `docs/EVOLUTION_BACKEND.md` |
| `dataset/` | Synthetic data: `synth_2d`, `exporter_3d` + `pose_sampler` + `studio_scene`, `cnn_trainer` (torch, lazy-imported; ONNX export/test) |
| `hardware/` | CM5 clients over SSH + HTTP: `cm5_vision_hub`, `pi_calib_hub`, `robot_link`, `cm5_transport`, `deploy` |

The ImGui UI (`ui/`) and the top-level compat shims are gone. Import from the real subpackages.

### Engine and job rules
- **GL only on the engine thread.** The engine owns the GL context, `AppContext` and the robot. Everything else reaches them through `engine.call(fn)` (returns a `Future`; async handlers `await asyncio.wrap_future(...)`) or through a **GL job** (a generator advanced in budgeted slices by the engine tick). Request handlers never touch GL, `AppContext` or the robot directly.
- High-rate input (keys, orbit, pan, zoom) goes through the lock-protected `InputState`, not through futures.
- Long jobs are threads (io pool) or `spawn` processes (training, Fast 2D generation), submitted via `JobManager.submit`. Exclusive resources (`scene`, `cm5`, `gpu-train`) are declared on the job. Worker code produces numpy; the engine thread uploads textures.
- Frames are pulled on demand: streams render only with a subscriber that has a free credit and a changed signature.
- Settings live in `AppSettings` (`server/settings.py`), changed via `PATCH /api/settings` or the WS `patch` message. Runs live in `runs/<timestamp>_<kind>_<rand>/`.

### Data & assets
- Mazes: `assets/*.rcjmaze.json` (spec: `RCJMAZE_2027_SPEC.md`). Vision pipelines: `assets/vision_pipelines/*.json`. Victim presets: `configs/victim_presets/`. Datasets: `datasets/` (gitignored). Models/presets: `models/`. Server state: `.rcj/` (settings), `runs/` (experiment runs), both gitignored.
- `.cache/` holds tessellated STEP profiles and PBR texture caches (gitignored).
- `cm5/rcj_vision_stream.cpp` is the on-robot streamer. The generated `cm5/pipeline.hpp` is gitignored. `deploy.sh` and `scripts/pi_libcamera_calib.py` run on the Pi.

## Git & PR workflow
- Always open a GitHub issue (`gh issue create`) before implementing a new feature or bugfix, unless one already exists.
- Always start from an up-to-date `dev` (`git pull --ff-only origin dev`) and work on a scoped branch (`feat/<slug>`, `fix/<slug>`, `chore/<slug>`, `docs/<slug>`). Never commit directly to or force-push `master` or `dev`.
- Use atomic Conventional Commits (`feat(scope):`, `fix(scope):`, `perf(scope):`, `refactor(scope):`, `docs:`, `test(scope):`, `chore:`) and reference GitHub issues (`#n`).
- Before pushing: run `uvx ruff check --select E9,F63,F7,F82 src/ tests/`, `uv run pytest -q`, `uv run python scripts/bump_version.py --check`, and (for web changes) `npm --prefix web run check` + `npm --prefix web run build`.
- Push the branch and open a PR against `dev` using `.github/pull_request_template.md` with `Closes #n` so issues auto-close on merge. Clean up temporary worktrees and merged local branches afterward.
- **Releases (`dev` -> `master`)**: `master` is the protected release branch. To release, bump the synchronized server/frontend version with `uv run python scripts/bump_version.py <patch|minor|major|X.Y.Z>`, open a PR from `dev` -> `master`, and wait for `Web check`, `Python check (non-GL)`, and `Release check` to pass before merging. Merging to `master` runs `.github/workflows/release.yml`, builds the wheel/sdist, and publishes the `vX.Y.Z` GitHub Release.

## Conventions
- Never commit `.cache/`, `.venv/`, `.rcj/`, `datasets/`, `web/dist`, `node_modules`, or generated C++.
- Web API types: never hand-edit or hand-merge `web/src/api/openapi.json` / `schema.d.ts`; after changing any server model or route run `npm --prefix web run gen:api` and commit the result (`tests/test_openapi_drift.py` enforces it).
- Colours and sizes come from `web/src/ds/tokens.css` (and domain palettes from `ds/data-colors.ts`); no hex/rgb literals in components (`ds/colors-guard.test.ts` checks it).
- `.gitignore` has a `runs/` rule (experiment output). It also matches any new source directory named `runs`; `web/src/features/runs/` is whitelisted explicitly, so add a `!` exception when you create another such directory, and check `git status` shows your new files.
- E2E for the Robot section uses the fake robot (`web/e2e/fake_robot_server.py`: fake CM5 on 127.0.0.1, recording fake ssh/scp, refuses non-local hosts; requires `RCJ_E2E_FAKE_ROBOT=1`). Tests and agents must stay on localhost: never run real ssh/scp/deploy/power commands against a real host.
- Python >=3.11 with `from __future__ import annotations`. Keep heavy imports (torch, onnx) lazy.

## CI and performance
- `.github/workflows/ci.yml` runs two fast jobs (~1–2 min) on pull requests and pushes to `master` and `dev`: `web` (`npm --prefix web run check`: tsc, oxlint, vitest) and `python` (`ruff` fatal lint + non-GL unit tests including `test_openapi_drift.py` and `test_version.py`), plus `Release check` (version sync + wheel build) on PRs targeting `master`. Full GL/GPU `uv run pytest -q`, Playwright (`npx playwright test`) and perf benchmarks run locally before merging.
- Documentation index and repo overview: `docs/README.md`. Historical planning docs live in `docs/archive/`.
- Perf is local only (needs a real GPU): `uv run python scripts/perf/run.py` (alias `npm --prefix web run perf`) starts a temp server, runs `stream_bench.py` (WebSocket fps, frame interval p50/p95/p99, key-to-frame latency, kB/frame) and `render_bench.py` (render/readback ms, MSAA 4 and 1) at 1440x960 and 2880x1920 (device pixels), prints a table and writes `perf/last.json` (gitignored). `--check` exits 1 on a regression >25% against `perf/baseline.json` (skipped with a warning when the GPU name differs); `--update-baseline` saves a new baseline. Re-baseline in the same PR as an intended perf change.
- PRs use `.github/pull_request_template.md`; issues use `.github/ISSUE_TEMPLATE/`.

## Known issues
`docs/APP_AUDIT.md` lists known bugs with their status (fixed, removed with ImGui, open). Verify against the code before acting on it.
