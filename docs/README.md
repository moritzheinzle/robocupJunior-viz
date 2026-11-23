# Documentation & Repository Overview

`rcj-maze-sim` (**parallax**) is a Linux 3D simulator, vision/ML studio, and Raspberry Pi CM5 deployment platform for **RoboCupJunior Rescue Maze 2027**.

For German user setup and usage instructions, see [README.md](../README.md). For agent/developer conventions and commands, see [CLAUDE.md](../CLAUDE.md).

---

## Architecture at a Glance

```text
Browser (React 19 + Vite + TS in web/)
   │  REST (/api/*) + 1 multiplexed WebSocket (/ws: JSON topics + 32-byte binary frames)
   ▼
FastAPI + uvicorn (src/rcj_sim/server/)
   ├── Engine Thread (EGL/GLFW + ModernGL + AppContext + Robot)
   ├── StreamHub (latest-wins binary JPEG frames, credit flow control, render-on-demand)
   ├── JobManager (GL-slice / io-pool threads / spawn processes)
   └── Domain packages: core/ · render/ · vision/ · evolution/ · dataset/ · hardware/
```

| Package | Responsibility |
|---|---|
| `src/rcj_sim/server/` | FastAPI app, `Engine` (GL thread), `StreamHub`, `TopicBus`, `JobManager`, `SettingsStore`, `RunStore`, `*_api.py` routes, `schemas/` (OpenAPI source), `spa.py` |
| `src/rcj_sim/core/` | Headless domain logic: `maze_schema`, `maze_generator`, `maze_rules`, `robot_controller` (ToF, PID, frontier-BFS, SLAM), `maze_evaluator`, `sim_tick`, `live_api` |
| `src/rcj_sim/render/` | ModernGL PBR renderer (`pbr_renderer`), `fisheye_rig` (cubemap → Kannala-Brandt 4:3), `debug_overlay` + `overlay_geometry`, `mesh_builder`, `textures`, GLSL `shaders/` |
| `src/rcj_sim/vision/` | Node-graph OpenCV/ONNX pipeline (`graph.py`, `registry.py`, `nodes/*`, `presets.py`), C++20 `pipeline.hpp` exporter (`cpp_export.py`) for `cm5/rcj_vision_stream.cpp` |
| `src/rcj_sim/evolution/` | Pluggable ask/tell ROI-pipeline evolution backends (CGP+NSGA-II, random baseline) |
| `src/rcj_sim/dataset/` | Synthetic 2D (`synth_2d`) and 3D PBR (`exporter_3d`, `studio_scene`) dataset generation, `explorer`, `cnn_trainer` (PyTorch → ONNX) |
| `src/rcj_sim/hardware/` | CM5 SSH + HTTP clients (`cm5_vision_hub`, `pi_calib_hub`, `robot_link`, `cm5_transport`, `deploy`) |
| `web/` | React 19 + TypeScript + Vite SPA (`app/`, `ds/`, `features/<section>/`, `lib/`, `ws/`, `api/`) + Playwright `e2e/` |
| `cm5/` & `scripts/` | On-robot C++20 streamer (`rcj_vision_stream.cpp`), Pi calibration service (`pi_libcamera_calib.py`), `deploy.sh`, and `scripts/perf/` benchmarks |

---

## Documentation Index

### Active Reference Docs
| Document | Purpose |
|---|---|
| [WEB_ARCHITECTURE.md](WEB_ARCHITECTURE.md) | Process model, WebSocket binary/topic protocol, REST areas, frontend structure, render-on-demand |
| [EVOLUTION_BACKEND.md](EVOLUTION_BACKEND.md) | Pluggable ask/tell ROI-pipeline evolution architecture (CGP+NSGA-II & baselines) |
| [APP_AUDIT.md](APP_AUDIT.md) | Full-repo bug/reliability/security audit with current status (`fixed`, `open`, `unverified`) |
| [WEB_PARITY.md](WEB_PARITY.md) | Feature parity audit between the legacy ImGui app and the 7-section web app |
| [../RCJMAZE_2027_SPEC.md](../RCJMAZE_2027_SPEC.md) | RCJMaze 2027.1 JSON format specification |

### Archived Planning Docs (`docs/archive/`)
Historical design and migration documents from the pre-web era and epic `#10` (`ui-rework`), kept for context:
- [archive/IMPLEMENTATION_PLAN.md](archive/IMPLEMENTATION_PLAN.md) — original 2027 simulator & CV pipeline plan
- [archive/WEB_MIGRATION_PLAN.md](archive/WEB_MIGRATION_PLAN.md) — chunked web UI migration specification (completed in PR #92)
- [archive/WEB_UI_DECISIONS.md](archive/WEB_UI_DECISIONS.md) — approved UI/UX design decisions for the 7-section rework
- [archive/AGENT_CHUNK_PROTOCOL.md](archive/AGENT_CHUNK_PROTOCOL.md) — agent workflow protocol used during epic `#10`
- [archive/VICTIM_DETECTION_PLAN.md](archive/VICTIM_DETECTION_PLAN.md) — early victim detection & synthetic data design notes

---

## CI & GitHub Workflow

- **CI (`.github/workflows/ci.yml`)** runs two fast jobs (~1 minute) on every PR and push to `master`:
  1. `Web check`: `tsc -b`, `oxlint`, `vitest run`.
  2. `Python check`: `ruff` fatal lint (`E9,F63,F7,F82`) + non-GL unit tests (including `test_openapi_drift.py`).
- **Local-only verification** (requires GPU/GL or a running server; run before merging):
  - `uv run pytest -q` (full Python suite including ModernGL & FastAPI integration tests)
  - `npm --prefix web run e2e` (Playwright end-to-end tests against a real server)
  - `npm --prefix web run perf` (GPU stream & render benchmarks against `perf/baseline.json`)
- **Issues & PRs**: Use `.github/ISSUE_TEMPLATE/` (`bug.md`, `task.md`) and `.github/pull_request_template.md`. Reference issues with `Closes #N` in PRs targeting `master`.

---

## Windows Gaming PC Deployment (Max FPS)

You can run the backend on a Windows PC with a discrete NVIDIA/AMD GPU using the hidden GLFW OpenGL context (`--gl glfw`, no EGL required):

```powershell
# 1. Install dependencies & build the web bundle
uv sync
npm --prefix web ci
npm --prefix web run build

# 2. Launch with native GPU OpenGL (use -Lan to expose on your local network)
.\scripts\start-windows.ps1 -Lan -Port 8000
```

- **Connect directly on LAN:** Open `http://<windows-pc-ip>:8000` in your browser, or set **Backend URL** in **Settings** (`http://<windows-pc-ip>:8000`).
- **Connect via SSH tunnel (recommended on untrusted networks):** Run `.\scripts\start-windows.ps1` (binds `127.0.0.1`) and forward from your laptop with `ssh -L 8000:127.0.0.1:8000 <user>@<windows-pc>`.
- **Max JPEG encode speed:** Install `libjpeg-turbo` (`turbojpeg.dll` on `PATH`) so `PyTurboJPEG` is used instead of the OpenCV JPEG fallback; verify the active GPU in **Settings → Backend Server → GPU Renderer** (and frame timings in the bottom status bar).

---

## Open TODOs & Roadmap Overview

### Open GitHub Issues
- **`#94` (`perf`)**: 120 Hz sim & render, 60+ fps smooth delivery at full sharpness (2880×1920).
- **`#97` (`workflow`)**: Live 3D preview beside the Maze 2D editor.
- **`#99` (`workflow`)**: Use trained CNN directly in Vision pipeline + deploy from Vision/Train.
- **`#100` (`workflow`)**: End-to-end browser workflow test (with fake robot) + docs sync.

### Open Codebase / Audit TODOs
- **Server auth (`src/rcj_sim/server/app.py`, `cli.py`)**: `--token` is accepted and stored on `app.state.token`, but currently a no-op (keep server bound to `127.0.0.1` or tunnel via SSH).
- **Pi calibration auth (`scripts/pi_libcamera_calib.py`)**: `POST /system` binds `0.0.0.0` without token auth (`APP_AUDIT.md` §2.3).
- **C++ streamer (`cm5/rcj_vision_stream.cpp`)**: Client threads use `.detach()`, risking use-after-free on shutdown (`APP_AUDIT.md` #13).
- **Unbounded caches**: `_STUDIO_CACHE` (`dataset/studio_scene.py`) and `_undistort_cache` (`vision/graph.py`) (`APP_AUDIT.md` §2.2).
- **Preset typo**: `min_circ` key in `vision/presets.py` & `assets/vision_pipelines/smiley_cognitive_full.json` (node reads `min_circularity`) (`APP_AUDIT.md` §3).
- **Parity gap G8 (`WEB_PARITY.md`)**: Maze checkpoint is currently only the silver surface, without a separate marker.
