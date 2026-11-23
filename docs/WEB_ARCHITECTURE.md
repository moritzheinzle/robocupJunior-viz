# Web architecture

How the web app is built. Written for the final state of epic #10 (ImGui removed, `rcj-sim` is the web server). It describes what the code does; the rationale and the original plan are in `WEB_MIGRATION_PLAN.md`. Source of truth for the wire protocol: `src/rcj_sim/server/streams.py`, `ws.py` and `schemas/ws.py`.

## 1. Process model

One Python process (`rcj-sim`, entry `server/cli.py`; the `rcj-sim-web` alias runs the same server).

| Part | Where | Role |
|---|---|---|
| asyncio loop | uvicorn main thread | FastAPI REST routes and the single WebSocket `/ws`. Handlers never touch GL. |
| Engine thread | `server/engine.py` (`Engine`) | The only thread that touches GL, `AppContext` and the robot. Owns the GL context (EGL or hidden GLFW window, `--gl auto|egl|glfw`). Loop: drain `engine.call` futures, apply `InputState`, step physics when animating, run GL-job slices, render streams that need a frame, publish `arena.state`/`arena.map`. Idle waits on a wake event (about 0 CPU). |
| `engine.call(fn)` | `Engine.call` | Run `fn(AppContext)` on the engine thread, get a `Future`. Handlers use `await asyncio.wrap_future(engine.call(...))`. |
| `InputState` | `engine.py` | Lock-protected keys/orbit/pan/zoom state read once per tick (high-rate input does not use futures). |
| `StreamHub` | `server/streams.py` | GL-free hub for binary frame streams: subscriptions, credits, latest-wins slots, adaptive JPEG quality, two encoder threads. |
| `TopicBus` | `server/topics.py` | JSON topics: latest value per topic, optional provider for the initial value of a new subscriber. |
| `JobManager` | `server/jobs.py` | GL-slice jobs (generators advanced on the engine thread within a time budget), thread jobs (io pool of 4) and `spawn` process jobs (child + pump thread). Exclusive resources (`scene`, `cm5`, `gpu-train`) keep a conflicting job `queued`. |
| `SettingsStore` | `server/settings.py` | One pydantic tree `AppSettings` (sections `robot`, `arena`, `data`, `train`, `eval`) in `<state-dir>/settings.json`. Atomic writes, 500 ms debounce, RFC 7396 merge-patch with validation, corrupt file backed up as `.bak`. |
| `RunStore` | `server/runs.py` | `runs/<timestamp>_<kind>_<rand4>/` with `run.json`, `metrics.jsonl`, `events.log`, `artifacts/`. In-memory index built at startup. |
| Services | `*_service.py`, `*_streams.py`, `evolve_*`, `vision_tabs.py` | Per-section helpers registered on the engine (detection, evolve sessions, robot link, vision tabs). |
| Live API | `live_api_service.py` | Optional HTTP API on 127.0.0.1:8765 (`--live-api`). |

Job rules: GL work is a GL job or `engine.call`; torch training and Fast 2D generation are processes; SSH, ONNX load, dataset I/O, maze generation and C++ export are io-pool threads; evolution is a thread. Workers produce numpy, the engine thread uploads textures. Job state goes out on the `jobs`, `job:<id>`, `job.log:<id>` and `job.metric:<id>` topics.

Single user: sim, robot and orbit camera are shared by all connected clients.

## 2. WebSocket protocol

One socket `/ws` carries JSON text messages (discriminated on `t`) and binary frame messages. `PROTOCOL_VERSION = 1`. Malformed client messages get an `error` message (`code: "bad_message"`).

### Client to server (JSON)

| `t` | Fields | Effect |
|---|---|---|
| `hello` | `client_id?`, `caps` | Server answers `hello`. |
| `ping` | `id?` | Server answers `pong`. |
| `sub` / `unsub` | `topic` | Subscribe to a topic. A new subscriber gets the retained or provided value first. `sub arena.state` / `arena.map` force a republish. |
| `stream.sub` | `key`, `w=640`, `h=480`, `dpr=1`, `quality?` (`low`/`high`) | Subscribe to a binary stream; answer `stream.ok`. Forces a first frame. |
| `stream.unsub` | `sid` | Drop the subscription. |
| `stream.ack` | `sid`, `seq?` | Returns one credit (call after drawing a frame). |
| `stream.resize` | `sid`, `w`, `h`, `dpr?` | New render size; forces a frame. |
| `stream.keyframe` | `sid` | Force a frame (after a canvas reset, decode error, tab visible again). |
| `input.key` | `k`, `down` | Held key (WASD/arrows, ...). |
| `input.blur` | | Release all keys of this client. |
| `input.orbit` / `input.pan` | `dx`, `dy` | Orbit camera (orbit is scaled by 0.006) / pan. |
| `input.zoom` | `dx`, `dy` | Wheel notches, positive zooms in. |
| `input.auto` | `auto?` | Set or (when omitted) toggle auto-explore. |
| `input.reset` | | Stop auto-explore, robot and map back to the spawn tile. |
| `patch` | `path`, `value` or `target:"vision.node"`, `tab`, `node`, `key`, `value` | Coalesced live slider drag. Settings use the same validation as `PATCH /api/settings`; the vision form queues a node parameter (validated against its `params_spec`). |

All `input.*` messages may carry `seq`; the last one is echoed as `ack_input_seq` in frame headers. On disconnect the server releases that client's held keys, so the robot never keeps driving.

### Server to client (JSON)

| `t` | Fields | Meaning |
|---|---|---|
| `hello` | `version`, `server`, `streams`, `caps` | Handshake answer (`caps`: `jpeg: true`, `h264: false`). |
| `stream.ok` | `key`, `sid`, `w?`, `h?` | Subscription accepted. |
| `topic` | `name`, `data` | Topic value. Coalesced latest-wins per topic, except event streams (jobs, logs, metrics, `events`) which are queued and never dropped. |
| `event` | `kind`, extra fields | Out-of-band event (see `events` below). |
| `pong` | `id`, `server_time_ms` | Answer to `ping`. |
| `error` | `code`, `message` | Bad message or failed request. |

### Binary frame message (server to client)

32-byte little-endian header, then `meta_len` bytes of UTF-8 JSON meta, then `payload_len` bytes of image data. Layout (`struct "<BBHIIBBHHHId"`, `FRAME_HEADER` in `schemas/ws.py`):

| Offset | Field | Type | Meaning |
|---|---|---|---|
| 0 | `version` | u8 | protocol version, 1 |
| 1 | `msg_type` | u8 | 1 = frame |
| 2 | `sid` | u16 | stream id from `stream.ok` |
| 4 | `frame_seq` | u32 | per-stream monotonic sequence |
| 8 | `ack_input_seq` | u32 | last applied input `seq` of this client |
| 12 | `codec` | u8 | 1 JPEG, 2 PNG, 3 H.264 AU, 4 raw RGBA (the server currently emits JPEG; `caps.h264` is false) |
| 13 | `flags` | u8 | bit0 keyframe, bit1 forced, bit2 meta present, bit3 placeholder |
| 14 | `width` | u16 | pixels |
| 16 | `height` | u16 | pixels |
| 18 | `meta_len` | u16 | bytes of JSON meta |
| 20 | `payload_len` | u32 | bytes of image |
| 24 | `server_time_ms` | f64 | epoch milliseconds |

Flow control: each subscription has 3 credits (`CREDITS`); a frame in flight or parked in the slot uses one, `stream.ack` returns it. The slot is latest-wins, so a slow client drops frames instead of building a backlog. JPEG is 4:4:4; quality steps down through per-stream tiers when frames are replaced too often (window 2 s, recover after 5 s) and `quality` low/high picks a tier. TurboJPEG is used when the system library is available, otherwise OpenCV.

### Streams (binary)

| Key | Producer | Meta |
|---|---|---|
| `arena.main` | engine renders the 3D view (size follows the largest subscriber) | |
| `arena.cam.left`, `arena.cam.right` | fisheye rig (fixed native size) | `DetectionMeta` (`cam`, `seq`, detections) |
| `data.victim` | studio capture view (fixed size) | `VictimFrameMeta` (pose, lighting, noise, labels) |
| `vision.src:<tab>`, `vision.out:<tab>` | vision worker: source frame and pipeline output of a tab (added when a tab is created) | `VisionFrameMeta` |
| `evolve.preview:<job>` | evolve session preview (added per session) | |
| `robot.vision`, `robot.calib` | push streams: JPEG forwarded from the CM5 without re-encoding (quality 100 tier) | `RobotFrameMeta` |

`hello.streams` lists the keys known at connect time; dynamic keys (`vision.*`, `evolve.preview:*`) appear as tabs/sessions are created.

### Topics (JSON)

| Topic | Payload | Notes |
|---|---|---|
| `arena.state` | `ArenaState`: pose, nav, ToF, coverage, victims, sim/replay, fps | at most 20 Hz, only when changed |
| `arena.map` | `ArenaMap`: walls, visited, victims, `maze_rev` | on change |
| `jobs` | `snapshot` on subscribe, then `job.updated` deltas | event stream, at most 10 Hz per job |
| `job:<id>` | free-form live job detail | at most 4 Hz |
| `job.log:<id>` | batched log lines (`reset` on the backlog message) | event stream |
| `job.metric:<id>` | one `metrics.jsonl` entry | event stream |
| `run.metrics:<run_id>` | one `metrics.jsonl` entry of a run | event stream |
| `vision.tabs` | `TabList` (provider gives the current list on subscribe) | on tab changes |
| `robot.telemetry` | `RobotStatus` (provider gives the current status) | link and streamer state |
| `events` | `settings.changed {paths}`, `runs.changed {id, op}`, `datasets.changed {name, op}` | event stream, not retained; delivered as `topic` messages named `events` |

## 3. REST areas

All under `/api`, response models in `server/schemas/`; the generated spec is `web/src/api/openapi.json`. Interactive docs: `/docs` while the server runs.

| Area | Module | Routes (prefix) |
|---|---|---|
| Global | `app.py`, `settings_api.py`, `jobs_api.py` | `GET /meta`, `GET/PATCH /settings`, `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, `GET /jobs/{id}/log`, `POST /dev/jobs/{kind}` (only with `--dev`), `GET /_schema/ws` (documentation only) |
| 1 Arena | `arena_api.py`, `eval_api.py` | `/arena/state`, `/arena/map`, `/arena/maze`, `/arena/robot/{reset,auto,pose,blink,clear-map}`, `/arena/camera/{center,follow}`, `/arena/sim-speed`, `/arena/lights`, `/arena/lens/{load,save,reset}`, `/arena/replay[...]`, `/eval/combos`, `/eval/live`, `POST /eval` |
| 2 Maze | `maze_api.py` | `GET /mazes`, `GET/PUT /maze`, `/maze/{load,validate,export,generate}`, `GET /maze/jobs/{id}` |
| 3 Data | `data_api.py`, `data_generate.py`, `datasets_api.py` | `/data/studio/{capture,victims}`, `/data/presets/{victim,generate}[...]`, `/data/roi-scripts`, `POST /data/generate`, `/datasets[/{name}/{samples,atlas,relabel,delete}]` |
| 4 Train | `train_api.py`, `tester_api.py` | `/train/archs`, `/train/presets[...]`, `POST /train`, `/tester/{models,load,predict,evaluate}` |
| 5 Vision and Evolve | `vision_api.py`, `evolve_api.py` | `/vision/{nodes,sources,presets}`, `/vision/tabs[/{id}/{graph,nodes/{n}/params,cpp,preset/load,preset/save}]`, `/evolve[...]` (backends, benchmarks, sessions, pause/resume/stop/burst, candidates, preview) |
| 6 Runs | `runs_api.py`, `eval_debug_api.py` | `/runs`, `/runs/page`, `/runs/compare`, `/runs/{id}[/metrics,/artifacts/{path}]`; eval detector debug view (#150): `/runs/{id}/debug[/{combo}/frames[/{n}[/image]],/{combo}/diagnosis]`. An eval records maze, lighting, lens, graph and frame poses (`debug/`, no images); a frame is re-rendered on the engine thread with a private scene (`eval_debug_service.py`, cached by scene hash, released when idle or at shutdown) and the stored graph runs on a private copy. 409 while a `scene` job runs; the lost-stage diagnosis is a cancellable GL job whose result is cached as a run artifact. |
| 7 Robot | `robot_api.py` | `/robot/status`, `/robot/link/{connect,disconnect}`, `/robot/streamer/{start,stop,refresh,mode}`, `/robot/deploy`, `/robot/calib/...`, `POST /robot/power` (two-step with a single-use confirmation token) |

File paths in request bodies are resolved by `server/paths.py::resolve_allowed` against an allowlist (`assets/`, `configs/`, `models/`, the state dir, the runs dir); anything else is rejected. The built frontend is served by `spa.py` from `web/dist` with an SPA fallback, registered last so API and WS routes win; it does nothing when `web/dist/index.html` is missing.

Not implemented: the `--token` option is accepted and stored on `app.state.token`, but nothing checks it (TODO in `app.py`). Do not expose the server beyond loopback.

## 4. Frontend structure (`web/src`)

| Directory | Contents |
|---|---|
| `app/` | `App.tsx` (routes, `/__ds` gallery), `Shell.tsx` (rail, header, status bar, lazy section screens), `routes.tsx` (the 7 sections with hotkeys `1`-`7`), `Palette.tsx` (Ctrl+K), `HelpDialog.tsx` (`?`), `SettingsDialog.tsx`, `uiStore.ts`, `providers.tsx` |
| `ds/` | Design system: `tokens.css` (all colours, radii, spacing; dark and light), `data-colors.ts` (domain palettes), `components/*`, `Gallery.tsx`. Imports nothing app-specific. |
| `features/<section>/` | One folder per section: `arena`, `maze`, `data`, `train`, `vision`, `runs`, `robot`, plus `jobs` (jobs tray), `pipeline` (node-graph editor shared by Vision and Evolve), `stream` (`StreamCanvas`), `sections` (placeholder). Features import `ds`, `lib`, `api`, `ws`, not each other; they communicate through the API, stores and `lib/commands`. |
| `lib/` | `hotkeys.ts` (scoped hotkey registry), `commands.ts` (palette registry), `useSchemaField.ts` (slider range/step from the OpenAPI schema), `format.ts` |
| `ws/` | `socket.ts` (one socket, backoff reconnect, hello, replay of subscriptions), `protocol.ts` (32-byte header parse), `streams.ts` (stream store), `topics.ts` (`useTopic`), `input.ts` |
| `api/` | `openapi.json` and `schema.d.ts` (generated, never edit by hand), client (`openapi-fetch`) |

State: server state through TanStack Query; live and UI state in zustand stores; routing with wouter. `StreamCanvas` keeps the last decoded frame and redraws it immediately on resize (avoids a black canvas), debounces `stream.resize` by 100 ms, subscribes only while visible and sends `stream.ack` after drawing.

Generated types: `npm --prefix web run gen:api` runs `rcj_sim.server.export_openapi`, `openapi-typescript` and `scripts/slice-schema.mjs`. `tests/test_openapi_drift.py` fails when the committed files are stale.

## 5. Render on demand

Nothing renders without a reason. Per tick the engine asks `StreamHub.render_request(key)` for every GL stream: a frame is rendered only when some subscriber has a free credit and either the stream was forced (`stream.sub`, `stream.resize`, `stream.keyframe`, reconnect) or its scene/view signature changed (`ArenaStreams.scene_sig` hashes lights, materials, robot pose, lens and so on). The pixels are read back and handed to `StreamHub.submit_frame`; the encoder threads produce the JPEG. With no subscribers and no animation (auto-explore, held keys, replay, victim signalling) the engine sleeps until woken. Cameras and the arena view share the scene render, so a static scene costs no GL time.

## 6. Adding things

**A setting.** Add a field with a default and validation bounds to the matching section model in `server/settings.py` (new fields get defaults, old files still load). Run `npm --prefix web run gen:api`. In the frontend use a `SettingField`/schema-driven control with the path (for example `arena.sim_speed`); `lib/settingPaths.test.ts` fails when a control uses a path the schema does not know. React to changes server-side with a settings listener.

**A section.**
1. Server: create `server/<name>_api.py` with `register_<name>(app, ...)`, models in `server/schemas/<name>.py`, call it in `create_app` (`server/app.py`). For a persistent config add a section model to `AppSettings`. Long work goes through `JobManager.submit`; GL work through `engine.call` or a GL job.
2. Streams or topics: add `StreamSpec`s to the hub (`engine.hub.add_stream`) and publish on `engine.topics`; add new payload models to `WsSchema` in `schemas/ws.py` so the TypeScript types are generated.
3. `npm --prefix web run gen:api` and commit the result.
4. Web: add the id to `SectionId` and an entry to `SECTIONS` in `app/routes.tsx` (title, hotkey, path, icon), a lazy screen in `SCREENS` in `app/Shell.tsx`, a folder `features/<name>/`, and commands for the palette via `lib/commands`.
5. Tests: vitest for pure logic, a Playwright spec in `web/e2e/` (localhost only), `npm --prefix web run check`.
