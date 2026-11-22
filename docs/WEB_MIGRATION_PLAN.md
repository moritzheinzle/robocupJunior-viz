# Web UI Migration Plan (epic #10)
---

## 1. Backend architecture

### 1.1 Process model

```
┌─────────────────────────── rcj-sim-web process ─────────────────────────────┐
│ main thread: uvicorn/asyncio (FastAPI REST + one multiplexed WebSocket /ws) │
│      │  engine.call(fn) -> Future     ▲ StreamHub.push(frame)              │
│      ▼                                │ TopicBus.publish(json)             │
│ "engine" thread (only thread that touches GL):                              │
│   owns moderngl ctx + AppContext + OrbitCamera + robot                      │
│   loop: drain cmd queue -> physics -> GL-job slices -> render dirty,        │
│         subscribed streams -> PBO readback -> hand off numpy to encoders    │
│ encoder pool (2 threads, cv2.imencode releases the GIL)                     │
│ io pool (ThreadPoolExecutor 4): SSH/SCP, file I/O, ONNX load, calibration,  │
│   dataset load/persist, maze generation, mesh/texture *preparation*         │
│ RobotLink threads: one HTTP poller per CM5 endpoint (push streams/topics)   │
└──────────┬───────────────────────────────────────────────────────────────────┘
           │ multiprocessing (spawn) + Queue for progress/log/metrics events
           ▼
   child processes: CNN training (torch), Fast-2D dataset generation
```

Rules:

- **GL thread ownership.** `server/engine.py::Engine` creates the context in its own thread. It first tries `moderngl.create_standalone_context(backend="egl")`; the `glcontext` EGL backend is present in `.venv`. If that fails it falls back to a hidden GLFW window. This gives true headless/remote operation and removes the need for xvfb (decision: remote/headless). CLI flag: `--gl auto|egl|glfw`.
- **Every mutation of `AppContext`, robot, lighting, lens or scene goes through `engine.call(fn: Callable[[AppContext], T]) -> concurrent.futures.Future[T]`.** Async handlers do `await asyncio.wrap_future(engine.call(...))`. This one primitive replaces the whole `UIActions`/request-flag mechanism consumed in `main.py:673-1074`.
- **High-rate input** (keys, orbit, pan, zoom) is not wrapped in futures. It goes into a lock-protected `InputState` that the engine reads once per tick, as in the spike's `SimHost.command`.
- **Heavy work leaves the GL thread.** Split `AppContext.rebuild_scene` (`app_context.py:301-376`) into `prepare_scene(maze) -> PreparedScene` and `upload_scene(prepared)`. Prepare runs on the io pool and covers `build_floor_meshes`, `build_walls_mesh`, `_collect_alu_post_instances`, `build_victim_mesh` and `generate_victim_pbr` (all numpy). Upload runs on the GL thread and is only VBO/texture creation. This removes the maze generate/rebuild stall (`main.py:694-711`).

**Threads vs processes (decision):**

| Job | Executor | Why |
|---|---|---|
| CNN training (`start_cnn_training`, `cnn_trainer.py:524`) | **process** | torch holds the GIL in Python-side loops and would starve the engine. Process isolation also gives a hard cancel and crash isolation. |
| Fast 2D dataset (`iter_generate_fast_2d_dataset`, `synth_2d.py:550`) | **process** | Pure numpy/cv2 with lots of per-sample Python; picklable kwargs; cancel = terminate. |
| 3D PBR dataset (`iter_export_32x32_dataset`, `exporter_3d.py:35`) | **GL slice** | Needs the live renderer, rig and victim GPU items. |
| Maze eval (`start_eval_session`/`step_eval_session`, `maze_evaluator.py:677/752`) | **GL slice** | Already a stepwise session with a ms budget. |
| Evolve benchmark build, 3D/maze modes (`genetic_evolver.py:980/1167`) | **GL slice** | These are blocking today and must be converted into `iter_*` generators. The synthetic mode (`:914`) runs on a thread. |
| Evolution (`EvolutionRunner`, `evolution/runner.py:23`) | **thread** (v1) | Already threaded with an internal ThreadPool, and OpenCV releases the GIL. Move it to a process if engine FPS suffers (listed under risks). |
| Victim capture (`main.py:888-963`) | `engine.call` (one-shot) | Single render, under 30 ms. |
| Deploy, SSH, calibration, ONNX load/eval, dataset load/relabel, C++ export | **io pool thread** | I/O-bound or GIL-releasing. |

### 1.2 Job manager (`server/jobs.py`)

```python
class JobSpec(BaseModel): kind: JobKind; title: str; params: dict; resources: set[str] = set()
class JobInfo(BaseModel): id; kind; title; state: Literal["queued","running","succeeded","failed","cancelled"]
    progress: float | None; progress_text: str; started_at; ended_at; run_id: str | None; error: str | None
class JobContext:  # handed to job code
    def progress(self, frac: float | None, text: str = ""): ...
    def log(self, line: str, level="info"): ...          # ring buffer 2000 lines + run events.log
    def metric(self, **kv): ...                         # -> runs/<id>/metrics.jsonl + topic run.metrics:<id>
    def detail(self, payload: BaseModel): ...           # arbitrary live state (e.g. Pareto front) -> topic job:<id>, ≤4 Hz
    cancelled: threading.Event
    run: RunHandle | None                                # artifacts dir, write_json, add_artifact
    def on_gl(self, fn) -> Future                       # for thread jobs needing a GL one-shot
```

There are three executors behind one `JobManager.submit(spec, fn)`:

1. **`GLSliceExecutor`.** The job is a generator. The engine calls `next()` repeatedly inside a per-tick budget. Budget: 8 ms while an interactive stream (`arena.main`) is subscribed and animating, 30 ms otherwise. Several GL jobs share the budget round-robin. Cancelling calls `gen.close()`. Because the 3D exporter mutates shared scene state (`refresh_victim_gpu_material`, `begin_frame` lighting), every slice ends by invalidating `last_sim_sig`/`last_vp_sig` so the arena re-renders correctly.
2. **`ThreadExecutor`** runs `fn(ctx)` on the io pool. Cancellation is cooperative through `ctx.cancelled`.
3. **`ProcessExecutor`** uses a `multiprocessing.get_context("spawn")` child that runs `fn(params, emit, cancel_evt)`. A pump thread forwards `emit` events (progress/log/metric/detail/result). Cancel sets the event, then terminates after a 5 s grace period.

**Resources and locks.** Jobs declare `resources`: `"scene"` (mutates the live scene: 3D export, maze rebuild, capture), `"cm5"` (any SSH to the robot), `"gpu-train"`. A job with a held resource stays queued. This replaces the ad-hoc `busy` flag in `cm5_vision_hub.py:86` and `name`-dedupe in `ui/tasks.py:34`.

**Publishing.** The topic `jobs` gets the full list on subscribe and then `job.updated` deltas, throttled to 10 Hz per job. `job.log:<id>` and `job:<id>` are only sent to subscribers.

### 1.3 Persistence

**Settings: one JSON file, `.rcj/settings.json`** (gitignored; `--state-dir` overrides).
- Pydantic `AppSettings` with `schema_version`, loaded with `model_validate` (missing fields get defaults; unknown fields are ignored and logged).
- Writes are atomic (tmp + `os.replace`) and debounced by 500 ms.
- JSON over TOML: pydantic round-trips it natively, the same models are reused for the API, and nobody hand-edits the file.
- Sections:
  - `robot.connection`: the single CM5 host, `ssh_user`, `vision_port=8090`, `calib_port=8766`, `vision_dir`, `calib_dir`, `models_dir`.
  - `robot.streamer`, `robot.calib`, with one `CalibBoard{cols,rows,square_mm}` shared with arena lens calibration (today it is duplicated as `ui_state.calib_*` and `PiCalibState.cols/rows`).
  - `arena`: scene presets, `LightingSettings`, `FisheyeParams` + `calib_path`, drive/PID/`VictimSignalConfig`, toggles, `last_maze`.
  - `data`: `studio` (the four variance configs), `fast2d`, `pbr3d`, `out_dir`.
  - `train`, `eval`, `evolve`.
  - `vision.active_tab`. Vision tab graphs autosave to `.rcj/vision_tabs/<id>.json`.
- `configs/victim_presets/_last.json` stops being written (it currently dirties git). Named presets stay in `configs/victim_presets/`.
- **Client-only view prefs** (theme, inspector width, collapsed cards) live in `localStorage`, so each teammate keeps their own theme.

**Runs store: a `runs/` directory, not SQLite.** Layout:

```
runs/2026-11-22T14-03-12_train_k3f9/
  run.json        # RunRecord: id, kind(dataset|train|eval|evolve|deploy), name, status, created/ended,
                  # config (pydantic dump), summary metrics, parents[] (lineage), tags, notes,
                  # git {sha, dirty}, inputs {maze_sha1, dataset_path+hash, model_sha1}
  metrics.jsonl   # append-only, one object per step/epoch/generation
  events.log      # job log
  artifacts/      # model.onnx, labels.json, confusion.json, pipeline.json/.hpp, eval snapshots *.png, replay.npz
```

Why not SQLite:
- Artifacts are files anyway (ONNX, PNG, NPZ, C++).
- JSONL appends are crash-safe and easy to write from a child process.
- No migrations.
- Runs can be deleted or copied with `rm`/`cp` and shared.
- Agents and humans can inspect them with `cat`.

The store keeps an in-memory index built by scanning `run.json` files at startup (thousands of runs scan in well under 100 ms) and updates it on write. Datasets stay in `datasets/<name>/`, which is large and user-named. Dataset runs reference the path plus a content hash and do not copy the data. Trained models are written to the configured `models/…onnx` and copied into `artifacts/` (under 1 MB).

**Pipeline status** (sim → data → train → eval → deploy) is computed from run lineage. For example, the "latest train run whose `parents` includes the latest dataset run" is used to decide whether the model is "stale".

### 1.4 Render on demand

`StreamHub` holds `Stream(key, sid, producer, subscribers, last_sig, last_frame)`. There are two kinds of producer:
- **GL-pull** (the engine renders them): `arena.main`, `arena.cam.left/right`, `data.victim`, `vision.src:<tab>`, `vision.out:<tab>`, `evolve.preview:<job>`.
- **Push** (a thread publishes ready frames): `robot.vision`, which forwards the CM5 JPEG without re-encoding, and `robot.calib`.

Engine tick:

```
wait(wake_event, timeout = 1/60 if animating else 0.1)     # idle = ~0 CPU
drain commands/futures; apply InputState
animating = robot.auto_explore or keys_held or replay_playing or victim_signal.signaling
if animating: step_physics(dt)                               # extracted from main.py:451-483
run GL-job slices (budget)
for stream in GL streams with ≥1 subscriber that has a free credit:
    sig = stream.signature()      # _scene_signature main.py:48 + view sig main.py:518-534
    if stream.forced or sig != stream.last_sig: render -> async PBO readback -> encoder
publish arena.state at ≤20 Hz only if its hash changed
```

**Forced frames** are triggered by `stream.sub`, `stream.resize`, `stream.keyframe` (the client sends this after a canvas reset, a decode error, or `visibilitychange` back to visible) and by reconnect. Together with the client-side redraw this fixes the black-canvas bug.

Each stream has one render resolution: the largest size requested by its subscribers. Clients downscale. The sim, robot and orbit camera are shared by everyone; this is a single-user tool.

The MSAA path is added to `RenderResources` (`app_context.py:154`) as `ensure_msaa_sim_fbo`, following the spike's `_ensure_fbo`. `AsyncPBOReader` (`fisheye_rig.py:238`) is reused for main-view readback.

### 1.5 Stream protocol (binary WS messages, little-endian, 32-byte header)

| off | type | field |
|---|---|---|
| 0 | u8 | `version` = 1 |
| 1 | u8 | `msg_type` (1 = frame) |
| 2 | u16 | `sid` (assigned by server on `stream.sub`) |
| 4 | u32 | `frame_seq` (per stream, monotonic) |
| 8 | u32 | `ack_input_seq` (last applied input seq from *this* client; used for latency) |
| 12 | u8 | `codec` 1=JPEG, 2=PNG, 3=H.264 Annex-B AU, 4=raw RGBA (debug) |
| 13 | u8 | `flags` b0 keyframe, b1 forced, b2 has_meta, b3 placeholder |
| 14 | u16 | width |
| 16 | u16 | height |
| 18 | u16 | `meta_len` |
| 20 | u32 | `payload_len` |
| 24 | f64 | server_time_ms (epoch) |
| 32 | … | `meta` (UTF-8 JSON, `meta_len` bytes), then payload |

`meta` carries per-frame overlay data: detection boxes and labels, ROIs, checkerboard corners, node timings. The client draws it as SVG in the same rAF as the bitmap. Overlays stay crisp at any DPR, and the "show detections" toggle costs no re-render. The meta schema is a pydantic model, so its type is generated too.

**Subscription and backpressure:**
- Client: `{"t":"stream.sub","key":"arena.main","w":2400,"h":1300,"dpr":2,"quality":"high"}`.
- Server: `{"t":"stream.ok","key":…,"sid":3}`, then a forced keyframe.
- Credits: each subscription has 3 credits (raised from 2 in perf-22: the credit round trip, including the JPEG encode, otherwise caps 2400x1300 at ~52 fps). The server sends only while credits > 0. The client sends `{"t":"stream.ack","sid":3,"seq":n}` after drawing, which returns a credit.
- While a subscription has no credit, its per-client slot holds only the newest frame (latest wins), and the engine does not render if no subscriber of that stream has credit. The stream stays dirty until a credit returns.
- Adaptive JPEG quality per subscription: replaced frames > 30 % over 2 s steps quality 92 → 85 → 75 → 65; 5 s without drops steps it back up. Encodes are cached per `(sid, frame_seq, q)`, so clients at the same tier share one encode. Defaults: JPEG q92 4:4:4 for `arena.main`, q88 for cams.
- Unsubscribe on unmount, or when an IntersectionObserver reports the canvas hidden. Fewer subscribed streams means less work on the GL thread.

**H.264 / WebCodecs upgrade.** Codec 3 is reserved. Server: PyAV (`libx264 ultrafast tune=zerolatency`, or `h264_vaapi`/`h264_nvenc` when available), one encoder per `(stream, size, tier)`, IDR on sub/resize/keyframe request (flag b0). Client: `VideoDecoder` → `VideoFrame` → `drawImage`. Negotiation goes through `hello.caps` (`"h264": VideoDecoder.isConfigSupported(...)`). **WebCodecs needs a secure context**, so LAN `http://host:8000` falls back to JPEG. Remote users need HTTPS, e.g. `tailscale serve` or `--tls-cert/--tls-key`. Ship it as the optional extra `rcj-maze-sim[h264]`.

**JSON WS messages** (pydantic discriminated unions on `t`):
- Client → server: `hello`, `sub`/`unsub` (topic), `stream.sub/unsub/ack/resize/keyframe`, `input.key{k,down}`, `input.blur`, `input.orbit/pan/zoom{dx,dy}`, `patch{target, path, value}` for slider drags. `patch` uses the same `apply_patch` service as REST `PATCH /api/settings`, and the client coalesces it per rAF.
- Server → client: `stream.ok`, `topic{name, data}`, `event{kind: settings.changed|maze.changed|runs.changed|toast}`, `pong`.

**Topics:** `arena.state` (20 Hz), `arena.map` (on change), `jobs`, `job:<id>`, `job.log:<id>`, `run.metrics:<run_id>` (tail of metrics.jsonl; training, evolution and eval curves all use it), `robot.telemetry`, `events` (always subscribed).

**Security.** Bind `127.0.0.1` by default. `--host 0.0.0.0` requires a token: one is generated and printed as `http://host:8000/?token=…` (Jupyter-style) and exchanged for an HttpOnly cookie. The server can SSH to the robot, power it off and write files, so this is not optional. All file paths go through a resolver with an allowlist (`assets/`, `configs/`, `datasets/`, `models/`, `runs/`, `cm5/`).

---

## 2. API surface

**Split.** REST (`/api/*`) handles everything request/response: CRUD, starting jobs (returns a `JobInfo`), file listings, settings. The WS handles input, streams, topics, live slider patches and server pushes.

**Type generation (decision): FastAPI OpenAPI → `openapi-typescript` → `openapi-fetch`.**
- Pydantic DTOs live in `server/schemas/*.py`. Core dataclasses stay untouched; generic `dc_to_model` / `apply_model_to_dc` helpers map between them.
- Slider ranges, steps and units go on the DTO fields (`Field(ge, le, json_schema_extra={"step":…, "unit":…})`). The frontend reads them from the generated schema, so ranges are defined once.
- WS unions (`ClientMsg`, `ServerMsg`, `FrameMeta`, topic payloads) are added to the OpenAPI components through a `GET /api/_schema/ws` endpoint that returns a `WsSchema` model. One generator covers everything.
- `uv run python -m rcj_sim.server.export_openapi web/src/api/openapi.json && npm --prefix web run gen:api` writes `web/src/api/schema.d.ts` (committed).
- `tests/test_openapi_drift.py` fails if the committed JSON differs from a fresh export.
- **Merge rule (goes into CLAUDE.md): never hand-merge `schema.d.ts`/`openapi.json`; rerun the generator.**

Routers are split per section (`server/routers/{arena,maze,data,train,vision,evolve,runs,robot,system}.py`) and registered from one list in `server/routers/__init__.py`, so parallel branches only touch one line there.

### Global / system
| Endpoint | Backend |
|---|---|
| `GET /api/meta` (version, git sha, GPU, gl backend, caps) | engine |
| `GET/PATCH /api/settings` (merge patch) | new `server/settings.py` |
| `GET /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `GET /api/jobs/{id}/log` | `server/jobs.py` |
| `GET /api/files?root=&glob=` | replaces `ui/panels/file_browser.py:53` (`refresh_file_browser`) |
| `GET /api/pipeline` | runs lineage |

### 1 Arena
| Endpoint | Backend (file:line) |
|---|---|
| WS `input.*` | replaces GLFW polling `main.py:433-449` and `OrbitCamera.handle_mouse` `app_context.py:67` (spike `SimHost._loop` orbit math) |
| `POST /api/arena/robot/reset` | `RobotController.reset_to_spawn` `robot_controller.py:608` |
| `POST /api/arena/robot/auto {on}` | `robot.auto_explore` (`main.py:446-449`) |
| `POST /api/arena/robot/pose {x,y,z,yaw}` | `main.py:740-746` |
| `POST /api/arena/camera/center`, `follow` | `OrbitCamera.center_on_maze` `app_context.py:55`, `main.py:507-508,874-875` |
| `PATCH settings arena.scene` | `AppContext.get_wall_mat/get_alu_mat/get_floor_mat` `app_context.py:276-283` (`main.py:673-678`) |
| `PATCH settings arena.lighting`, `POST/DELETE /api/arena/lights` | `LightingSettings`/`OverheadLight` `pbr_renderer.py:89-111` |
| `PATCH settings arena.lens`, `POST /api/arena/lens/{load,save,reset}` | `FisheyeParams` `fisheye_rig.py:34`, `load_calibration_json :75`, `save_calibration_json :92`, `reset_defaults :47` |
| `PATCH settings arena.drive/pid/signal` | `robot.pid.*`, `VictimSignalConfig` `robot_controller.py:206` |
| topic `arena.state`, `arena.map` | `map_stats :1034`, ToF fields, `victim_signal`; map = visited tiles, discovered walls, mapped victims (drawn client-side) |
| streams `arena.main`, `arena.cam.left/right` (+ detection meta) | render `main.py:488-553`; debug segments `main.py:295-333`; detection tick `main.py:603-665` |
| `GET /api/eval/combos` | `default_eval_combos` `maze_evaluator.py:121`, `discover_pipeline_combos :135` |
| `POST /api/eval` → GL job → eval run | `start_eval_session :677`, `step_eval_session :752` (`main.py:713-738`) |
| `POST /api/arena/replay {run_id, combo}`, `POST /api/arena/replay/{play,pause,seek}` | `apply_replay_frame` `robot_controller.py:749`; `main.py:452-463, 748-756` |

### 2 Maze
| Endpoint | Backend |
|---|---|
| `GET /api/mazes` | `AppContext.list_available_mazes` `app_context.py:292` |
| `GET /api/maze` → RCJMaze 2027 doc (the editor edits this format) | `maze_data_to_rcjmaze_2027` `maze_generator.py:673` (verify the APP_AUDIT §1.1 NameError is fixed) |
| `PUT /api/maze {doc, rebuild}` → job | `_load_rcjmaze_2027` `maze_schema.py:246` + split `rebuild_scene` |
| `POST /api/maze/load {path}` | `load_maze` `maze_schema.py:583`, `load_maze_file` `app_context.py:378` (`main.py:680-692`) |
| `POST /api/maze/generate {GeneratorConfig}` → thread job returns doc | `generate_rcjmaze_2027` `maze_generator.py:119`, `GeneratorConfig :64` (`main.py:694-702`) |
| `POST /api/maze/save {path}`, `GET /api/maze/export`, `POST /api/maze/import` | `save_rcjmaze_json :856` (`main.py:877-886`) |
| `POST /api/maze/validate {doc}` → `[Issue{severity, rule, tile, msg}]` | **new** `core/maze_rules.py` (2027 rules per `RCJMAZE_2027_SPEC.md` §2-3) |

### 3 Data
| Endpoint | Backend |
|---|---|
| `PATCH settings data.studio` | variance configs `ui/state.py:106-147` (**move**) |
| `GET/POST/DELETE /api/data/studio/presets[/{name}]` | `victim_presets.py:39-113` (**refactor**: takes a config object, not `ui_state`) |
| `POST /api/data/studio/capture {victim, category}` → stream `data.victim` + meta | **extract** `main.py:888-963` (`render_studio_victim_pose` `studio_scene.py:152`, `sample_victim_render_pose` `pose_sampler.py:218`, `project_victim_bbox_fisheye` `fisheye_rig.py:569`, `randomize_victim_in_place` `pose_sampler.py:383`, `refresh_victim_gpu_material :406`, `rig.render_victim_pose` `fisheye_rig.py:515`, `apply_sensor_noise` `gl_interop.py:12`) |
| `GET /api/data/presets`, `GET /api/data/roi-scripts` | `DATASET_GEN_PRESETS` `ui/panels/dataset_gen_ui.py:24` (**move**); `get_dataset_roi_script_options` `ui/state.py:83`, `resolve_dataset_roi_graph :266` (**move**) |
| `POST /api/data/generate/fast2d` → process job + dataset run | `iter_generate_fast_2d_dataset` `synth_2d.py:550` (`main.py:965-995`) |
| `POST /api/data/generate/pbr3d` → GL job + dataset run | `iter_export_32x32_dataset` `exporter_3d.py:35` (`main.py:997-1074`). **Bug fix:** `main.py:1022` passes `gt_bw_mode=(1 if dataset_fast2d_bw else 0)`; it must use `dataset_gt_bw` |
| `GET /api/datasets`, `GET /api/datasets/{n}` (stats) | `_read_dataset_from_disk` `ui/panels/dataset_panel.py:101` (**move** to `dataset/explorer.py`) |
| `GET /api/datasets/{n}/samples?label&offset&limit`, `GET …/atlas/{page}.png` (256 per atlas, ETag), `GET …/samples/{i}.png` | same, plus `filtered_samples :192` |
| `POST /api/datasets/{n}/relabel {indices,label}`, `POST …/delete {indices}` | `relabel_selected_sample :272`, `delete_selected_sample :307`, `_persist_dataset :252` (make batch; check the 64→32 downscale in APP_AUDIT §1.2.6) |

### 4 Train
| Endpoint | Backend |
|---|---|
| `GET /api/train/archs` | `get_model_spec` `cnn_trainer.py:183`, `MODEL_REGISTRY` |
| `POST /api/train {TrainConfig}` → process job + train run; `run.metrics` per epoch | **extract** the `_worker` body of `start_cnn_training` `cnn_trainer.py:524-720` into `train_cnn(cfg, root, emit, cancelled) -> TrainResult`; `TrainState :266` splits into `TrainConfig` and metrics; `export_tiny_cnn_onnx :417`, `benchmark_onnx_on_arrays :458` |
| `POST /api/tester/load {onnx}` | `load_onnx_classifier :773` (io pool; cache keyed by path and mtime; today it runs synchronously on the main thread at `cnn_panel.py:348`) |
| `POST /api/tester/predict {dataset, idx, perturb}` → probs + `image_png_b64` | `perturb_image_for_test :909`, `predict_onnx_sample :790` |
| `POST /api/tester/evaluate` → thread job | `evaluate_onnx_detailed :840` (`cnn_panel.py:496`) |

### 5 Vision (+ Evolve)
| Endpoint | Backend |
|---|---|
| `GET /api/vision/nodes` (catalog + **param specs**) | `NODE_REGISTRY` `vision/registry.py:139`, `NodeSpec :114`. **Refactor:** param ranges, enums and labels are hard-coded in ImGui in `ui/panels/vision_ui.py:175-330`; add `params_spec` to `register_node` (`registry.py:143`) and every `vision/nodes/*` registration |
| `GET/POST/DELETE /api/vision/tabs`, `PUT /api/vision/tabs/{id}/graph` | `VisionState.add_tab/close_tab` (`vision_ui.py:~140`) → server `VisionTabs`; `VisionGraph.from_dict graph.py:369`, `to_dict :341`, `would_create_cycle :137` |
| WS `patch{target:"vision.node", tab, node, key, value}` | `node.params[...]` + `graph.mark_dirty :47` |
| `PATCH /api/vision/tabs/{id} {source, inspect_node}`; streams `vision.src:<tab>`, `vision.out:<tab>` (meta: ROIs, detection, timings) | **extract** `_update_vision_workspace` `main.py:124-292` into `vision/preview_service.py` (sources: sim left/right/dual, victim studio, CM5, dataset sample, file); `evaluate_cached graph.py:303` |
| `GET /api/vision/presets`, `POST …/load`, `POST …/save` | `VISION_PRESETS presets.py:8`, `build_preset_graph :84`, `load_vision_graph graph.py:411`, `save_vision_graph :406` |
| `POST /api/vision/tabs/{id}/cpp` → text/download | `export_graph_to_cpp cpp_export.py:13` (io pool) |
| `GET /api/evolve/backends` | `list_backends evolution/__init__.py:60` |
| `POST /api/evolve/benchmarks {mode,…}` → GL job (synthetic → thread) | `main.py:781-821`; **convert** `build_3d_benchmark_pack genetic_evolver.py:980`, `build_cached_maze_benchmark :1167` into `iter_*`; `build_synthetic_benchmark_pack :914` |
| `POST /api/evolve {EvolutionConfig, benchmark_id, seed_tab}` → thread job + evolve run | `evolve_panel.py:213-257` (`_start_evolution_session`), `EvolutionRunner runner.py:23`; `snapshot :138` → `job:<id>` detail + `run.metrics` |
| `POST /api/evolve/{job}/{pause,resume,stop,burst}` | `runner.py:69/74/79/88` |
| `POST /api/evolve/{job}/candidates/{k}/{to-vision,cpp,save}` | `main.py:829-856` |
| stream `evolve.preview:<job>?cand&sample` | `render_candidate_preview evolution/evaluator.py:221` / `render_champion_preview genetic_evolver.py:1509` (`main.py:858-872`) |

### 6 Runs
`GET /api/runs?kind&tag&q`, `GET /api/runs/{id}`, `PATCH /api/runs/{id}` (name, tags, notes), `DELETE /api/runs/{id}`, `GET /api/runs/{id}/metrics?since=`, `GET /api/runs/{id}/artifacts/{path}`, `POST /api/runs/compare {ids}` (config diff + aligned metrics). This is a new `server/runs.py`.

### 7 Robot
| Endpoint | Backend |
|---|---|
| `PATCH settings robot.connection` (one host) | replaces `CM5VisionState.host` `cm5_vision_hub.py:37`, `PiCalibState.host` `pi_calib_hub.py:33`, `TrainState.cm5_host/cm5_dir` `cnn_trainer.py:283-284`, the `deploy_vision_cpp_to_cm5` default host `cpp_export.py:137`, and `vision_ui.py:706`, which deploys to the *default* host and ignores the configured one |
| `GET /api/robot/status`; topic `robot.telemetry` | `RobotLink` wraps the pollers `start_cm5_vision_polling :186` / `start_pi_stream_polling pi_calib_hub.py:265` (and their stop functions `:232` / `:362`) |
| `POST /api/robot/link/{connect,disconnect} {endpoint}`; streams `robot.vision` (passthrough JPEG), `robot.calib` (+ corner meta) | same |
| `POST /api/robot/deploy {targets:[model,vision,calib_server], model, tab}` → one job with steps, streamed log, deploy run | the 4 paths: `deploy_onnx_to_cm5 cnn_trainer.py:722`, `deploy_vision_cpp_to_cm5 cpp_export.py:137` (via `deploy_and_compile_cm5_vision cm5_vision_hub.py:103` **and** `vision_ui.py:706`), `deploy_and_start_on_pi pi_calib_hub.py:403` → `hardware/deploy.py` |
| `POST /api/robot/streamer/{start,stop,refresh,mode}` | `cm5_vision_hub.py:111,135,148,167` |
| `PATCH settings robot.calib` → push | `push_pi_config pi_calib_hub.py:135` |
| `POST /api/robot/calib/{capture,clear}`, `POST /api/robot/calib/run` (job), `POST /api/robot/calib/apply` | `capture_pi_frame :165`, `clear_pi_frames :186`, `calibrate_and_apply_pi :197-262` + the duplicate sim path `sim_panel.py:406-432` → pure `hardware/calibration.py::calibrate(dir, board, model) -> CalibResult`; apply on the engine (`engine.call`) |
| `POST /api/robot/power {action, confirm}` | `send_cm5_system_action :372` |

### Backend refactors needed before the server can call things (consolidated)
1. **Logic living in `main.py`:** scene signature `:48`, debug overlay segments `:295`, vision preview `:124-292`, physics/replay step `:451-483`, detection + stand&blink tick `:603-665`, maze actions `:680-711,877-886`, eval `:713-777`, evolve actions `:781-872`, victim capture `:888-963`, dataset start/slice `:965-1074`. Move these to `core/sim_tick.py`, `render/debug_overlay.py`, `vision/preview_service.py`, `dataset/victim_studio.py` and service functions. `main.py` (ImGui) then calls the same functions, so both UIs keep working.
2. **UI-owned types read by backend code:** `LightingVarianceConfig`, `RobotPoseRangeConfig`, `NoiseVarianceConfig`, `SmileyVarianceConfig` (`ui/state.py:106-147`) are consumed by `pose_sampler.py:267-360` and `exporter_3d.py:35` as `Any`. Move them to `dataset/variance.py` and re-export from `ui/state.py`. Also move `filter_victims_by_category` / `resolve_dataset_roi_graph` (`ui/state.py:266-285`), `DATASET_GEN_PRESETS` (`dataset_gen_ui.py:24`) and `TARGET_MODES`/`BENCHMARK_MODES` (`evolve_panel.py:27-28`). `victim_presets.py` must stop taking `ui_state` (`:46-113`).
3. **Raw threads mutating state objects:** `cm5_vision_hub._run_bg :86`, `pi_calib_hub` workers `:135,197,372,403`, `deploy_onnx_to_cm5 :722`, `start_cnn_training :524`, `vision_ui.py:712`. Turn them into synchronous functions that take a `RobotConnection`/config and return results or raise. The job manager does the threading.
4. **imgui imported at module top in `hardware/cm5_transport.py:12`, `pi_calib_hub.py:19`, `cm5_vision_hub.py:13`.** Move `draw_*` (`cm5_vision_hub.py:241`, `pi_calib_hub.py:440,486`, `cm5_transport.py:214`) to `ui/panels/robot_imgui.py` so the server never imports imgui_bundle. Extend `test_architecture_and_perf.py:26` to assert this for `rcj_sim.server`.
5. **Synchronous GL-thread work:** `rebuild_scene` split (prepare/upload), benchmark builders into `iter_*`, ONNX load and calibration onto the io pool.

---

## 3. Frontend architecture

**Stack (decisions):** React 19 + Vite + TS (carry over the spike's toolchain incl. oxlint). Server state: **TanStack Query** over `openapi-fetch`. Client and live state: **zustand**. Router: **wouter**, with routes `/arena`, `/maze`, `/data/:tab?`, `/train/:tab?`, `/vision/:tabId?`, `/runs/:id?`, `/robot`. **Radix primitives** for behaviour. **cmdk** for the palette, **sonner** for toasts, **@xyflow/react** (React Flow 12) for the graph, **uPlot** for all charts (live-append curves, scatter for Pareto; it is fast and small, and Recharts is too slow for live data), **@tanstack/react-virtual** for the dataset grid, **lucide-react** for icons. Styling: **CSS Modules + CSS custom-property tokens**. A stylelint rule forbids hex/rgb outside `ds/tokens.css` and `ds/data-colors.ts` (mirrors the existing "colours from theme tokens" rule in CLAUDE.md).

```
web/
  src/
    app/        App.tsx, Shell (Rail, Header, StatusBar, JobsTray, PipelineStatus), routes.tsx, providers.tsx
    api/        openapi.json, schema.d.ts (generated), client.ts (openapi-fetch + token), queries/<section>.ts
    ws/         socket.ts (reconnect, hello, topics), protocol.ts (32-byte header parse), streams.ts (StreamStore), topics.ts (useTopic)
    ds/         tokens.css, data-colors.ts, components/*, Gallery.tsx (/__ds route)
    lib/        hotkeys.ts, commands.ts (palette registry), format.ts, useSchemaField.ts (min/max/step from OpenAPI)
    features/   arena/ maze/ data/ train/ vision/ runs/ robot/ jobs/ settings/
  e2e/          shots.ts (Playwright), fixtures.ts
  vitest.config.ts, playwright.config.ts
```

Boundaries: `features/*` may import `ds`, `lib`, `api` and `ws`. `ds` imports nothing app-specific. Sections never import each other; they talk through the API, the stores, or `lib/commands`.

**WS client (`ws/socket.ts`):**
- One socket with exponential-backoff reconnect (0.5 s → 5 s).
- On open it sends `hello{client_id, caps}`, then **replays all active topic and stream subscriptions** (the server forces keyframes).
- Connection state goes into a zustand slice, shown as a status-bar dot and a "Reconnecting…" banner.
- Pings every 2 s for RTT.
- Topic data feeds zustand slices. Components read with selectors, so a 20 Hz `arena.state` only re-renders consumers of the fields that changed.

**`<StreamCanvas streamKey fit="contain|cover" overlay={(meta, size) => <svg…/>} interactive?>`:**
- ResizeObserver computes css size × `devicePixelRatio` (also listens to `matchMedia(resolution)`) and sets the canvas backing store.
- **In the same callback it immediately redraws the retained last `ImageBitmap`**, which is never closed until replaced. This is the client half of the black-canvas fix.
- After a 100 ms debounce it sends `stream.resize`.
- Decoding: `createImageBitmap(blob)` with a one-in-flight-plus-one-pending policy (from the spike). Draw in rAF, then `stream.ack`. On a decode error it sends `stream.keyframe`.
- It subscribes on mount and unsubscribes on unmount, when an IntersectionObserver reports it hidden, and on `document.hidden`. It re-subscribes with a keyframe request when visible again.
- Upgrade path: move decode+draw to an OffscreenCanvas worker, and use WebCodecs when codec 3 is negotiated.

**Design system (`web/src/ds`).** Monochrome tokens; colour only where it carries meaning.

| token | dark | light |
|---|---|---|
| bg | #0A0A0A | #FFFFFF |
| surface | #111111 | #FAFAFA |
| raised | #171717 | #F4F4F4 |
| hover | #1F1F1F | #EDEDED |
| border | #262626 | #E5E5E5 |
| border-subtle | #1A1A1A | #F0F0F0 |
| text | #EDEDED | #0A0A0A |
| text-muted | #A1A1A1 | #666666 |
| text-faint | #6E6E6E | #9A9A9A |
| primary-bg / primary-fg | = text / = bg (inverted) | same rule |
| focus-ring | text @ 45 % | text @ 45 % |
| danger | #EF4444 | #DC2626 |

Radius 6 for controls (8 for popovers/cards). Spacing on a 4 px grid. 1 px borders, no shadows except popovers (`0 8px 24px rgb(0 0 0 / .24)`). Inter 13 px body, 11 px uppercase section labels, JetBrains Mono tabular numbers.

`data-colors.ts` holds the domain palettes, each checked for contrast in both themes:
- maze tiles (fixed by the rules: white, black, silver, blue swamp, …)
- victim types (happy, sad, neutral, cognitive, fake)
- an 8-colour categorical chart series
- one sequential ramp for the confusion matrix
- warn/ok are expressed in greys plus icons, except the ToF-near threshold, which uses `danger`.

Theme is set via `data-theme` on `<html>`, defaults to `prefers-color-scheme`, and is persisted in localStorage.

Components: Button (default, primary-inverted, ghost, danger; sizes sm/md; loading), IconButton (with tooltip + KeyHint), Segmented, Slider (with inline NumberField, schema-driven range, drag → WS patch), NumberField (scrub-drag, arrow keys, units), Switch, Select, Card/Section (collapsible, uppercase label), PropRow (label | control | reset-to-default), Tabs, Table (sortable, sticky header, row selection, keyboard nav), Badge, Progress (bar + indeterminate), Tooltip, Popover, Dialog (+ confirm variant for power/delete), Toast, EmptyState, KeyHint, CommandPalette, plus layout helpers Stack/Inspector/SplitPane. A `/__ds` gallery route renders every component in every state for screenshot review.

**Keyboard system (`lib/hotkeys.ts`):**
- A registry of `{id, combo, scope, when?, description, run}`.
- Scope stack: `global` < `section:<name>` < `viewport` (pushed while the viewport is hovered or focused) < `dialog`.
- Plain-key bindings are ignored while focus is in input/textarea/select/contenteditable; `Mod+` combos always work.
- Defaults: `1-7` sections, `Mod+K` palette, `?` cheat sheet, `[`/`]` toggle left/right panels, `Space` auto-explore (arena), `R` reset, `C` cams, `F` follow, `WASD`/arrows drive (viewport scope only, held keys released on blur), `Esc` closes.
- The same registry feeds the palette (`lib/commands.ts`: every command has a title, section, optional hotkey and `run`). Every section registers real commands, e.g. "Generate maze", "Start training with last config", "Deploy model to robot".

---

## 4. Phased plan (GitHub-issue-sized chunks)

Format: **ID: title** · scope · acceptance criteria (AC) · deps · parallel? Rough size in brackets. Every chunk ends with `uv run pytest -q` and, where web code changed, `npm --prefix web run check` (tsc + oxlint + vitest). Branch per chunk, `feat(server|web|…):` commits, PR to `ui-rework` (the epic branch), reference #10 and the chunk issue.

### Phase 0: foundation (serial, in this order)

**P0.1 server: engine thread hosting AppContext** [~900 LOC]
- Scope: `src/rcj_sim/server/{__init__,engine.py,app.py,cli.py}`; EGL standalone context with GLFW fallback; `Engine.call()`; `InputState`; extract `core/sim_tick.py` (physics/replay step from `main.py:451-483`, scene signature `:48`) and `render/debug_overlay.py` (`:295-333`); `main.py` imports them (ImGui unchanged in behaviour); `rcj-sim-web` script; deps `fastapi`, `uvicorn[standard]`; flags `--maze --calib --host --port --gl --state-dir --runs-dir --live-api --token`.
- AC: `uv run rcj-sim-web --gl egl` starts with no X display (or documents the fallback); `GET /api/meta` reports the GL renderer; a pytest starts the Engine, does a `call()` round-trip and reads the robot pose; `rcj_sim.server` does not import imgui_bundle (test). The ImGui app still launches.
- Deps: none. Parallel: no.

**P0.2 server: StreamHub + binary protocol + render-on-demand** [~900]
- Scope: `server/streams.py` (header pack, subscriptions, credits, latest-slot, adaptive q, encode cache), encoder pool, GL-pull streams `arena.main` (MSAA via the new `RenderResources.ensure_msaa_sim_fbo`) and `arena.cam.left/right`; forced frames on sub/resize/keyframe; WS `/ws` with `hello`, `sub/unsub`, `stream.*`, `input.*`, `ping`.
- AC: tests for header round-trip; sub → first frame has the forced flag within 1 s; no renders while there are no subscribers (render counter); with credits exhausted, renders stop and resume on ack; resize → new frame at the new size.
- Deps: P0.1.

**P0.3 server: job manager** [~800]
- Scope: `server/jobs.py`, three executors, resources/locks, `JobContext`, topics `jobs`, `job:<id>`, `job.log:<id>`, REST jobs endpoints; demo jobs `demo.gl`, `demo.thread`, `demo.process` behind `--dev`.
- AC: tests for each executor (progress, cancel within 1 s, failure captured, a `scene` lock serialises two jobs); the GL-slice budget is respected (a job never exceeds budget + 1 slice).
- Deps: P0.1. Parallel: optionally with P0.2 (separate files).

**P0.4 server: settings store + runs store** [~700]
- Scope: `server/settings.py` (`AppSettings` skeleton with `robot.connection`, `arena`; atomic debounced writes; merge-patch; `settings.changed` event), `server/runs.py` (RunRecord, RunHandle, index, lineage, git sha); `JobContext.run` wiring; `.rcj/` and `runs/` in `.gitignore`.
- AC: tests for corrupt/missing/old-version settings → defaults plus a log line; concurrent patch ordering; run create → metric append → reload index → lineage query; a process job writes metrics.jsonl.
- Deps: P0.3.

**P0.5 api: schemas + type generation** [~400 + generated]
- Scope: `server/schemas/{common,ws,meta}.py`, `export_openapi` module, `/api/_schema/ws`, `web` scripts `gen:api`, drift test.
- AC: `test_openapi_drift` passes; changing a model without regenerating fails it; WS unions are present in `schema.d.ts`.
- Deps: P0.2–P0.4.

**P0.6 web: scaffold + shell** [~1400]
- Scope: move the spike's `web/` (toolchain, fonts) onto `ui-rework`; folder structure; providers; wouter routes with EmptyState per section; Rail/Header/StatusBar; `ws/socket.ts` with reconnect and replay; `api/client.ts` + Query; `lib/hotkeys.ts` + `lib/commands.ts` + palette (cmdk); JobsTray popover on the `jobs` topic; theme toggle; Vite proxy `/api` + `/ws`; FastAPI serves `web/dist`.
- AC: vitest for reconnect replaying subscriptions (mock WS), hotkey scoping (typing in an input does not switch sections), palette lists registered commands; `1-7` navigation works; the demo job shows progress and cancels from the tray.
- Deps: P0.5.

**P0.7 web: design system + gallery** [~1500]
- Scope: `ds/tokens.css` (light/dark), `data-colors.ts`, all listed components, `/__ds` gallery, stylelint rule.
- AC: the gallery renders every component in light and dark; vitest smoke render per component; keyboard focus ring visible; no hex outside tokens (lint).
- Deps: P0.6 scaffold. Parallel: can run alongside P0.6 once the scaffold commit exists.

**P0.8 web: StreamCanvas + minimal Arena + screenshot harness** [~900]
- Scope: `ws/protocol.ts`, `ws/streams.ts`, `<StreamCanvas>` (DPR, retained bitmap redraw on resize, ack, visibility unsubscribe, SVG overlay slot), Arena viewport with orbit/pan/zoom/WASD (ported from the spike's `Viewport.tsx`), `e2e/shots.ts` (starts the server on a free port with `--state-dir $TMP`, builds or uses dev, screenshots `section × {light,dark} @ DPR 2` to an out dir), `e2e/black-canvas.spec.ts`.
- AC: the Playwright resize test resizes the window 5× and asserts the canvas centre pixel is never pure black 50 ms after each resize; key→frame latency is logged; arena screenshots exist for both themes.
- Deps: P0.6, P0.7.

### Phase 1: sections (parallel tracks; chunks within a track are serial unless noted; each in its own worktree)

**Track A: Arena**
- **A1 api: arena controls & state** [~900]. Scope: robot/camera endpoints, settings sections `arena.*` with DTO ranges, lights CRUD, lens load/save/reset, `arena.state` + `arena.map` topics, detection tick extracted from `main.py:603-665` into `core/sim_tick.py`, cam streams carry detection meta. AC: API tests for every endpoint; a lighting patch over WS triggers a re-render (sig change); detection meta present when the active graph contains an ONNX/smiley node. Deps: P0.*. Parallel: yes.
- **A2 ui: Arena screen** [~1400]. Scope: 3D/2D/Split segmented control; client-side 2D map canvas (maze doc + `arena.map`); cam strip with SVG detection overlay; Inspector tabs Drive (ToF bars, coverage, speeds, toggles, signaling, PID under Advanced), Scene, Lights, Lens; palette commands. AC: shots for arena light/dark; every former `sim_panel.py` control has a home (checklist in the PR). Deps: A1.
- **A3 eval: job + results drawer + replay** [~1300]. Scope: eval GL job → eval run (artifacts: per-victim snapshot/annotated PNGs, `replay.npz`), combos API, eval drawer in Arena (results table, victim matches, jump to pose, load replay, replay scrubber via `/api/arena/replay/*`). AC: a 2-combo eval on `sample_maze` completes in a test (short `max_sim_s`), creates a run with metrics, and replay loads; the UI stays interactive during eval (FPS of `arena.main` ≥ 30 in a perf test). Deps: A1, P0.4.

**Track B: Maze**
- **B1 api + rules validator** [~1100]. Scope: maze endpoints, rebuild split (`prepare_scene` on io pool, `upload_scene` on the GL thread), generator as a thread job, new `core/maze_rules.py` with issues keyed to tiles. AC: validator unit tests (≥10 rules, positive and negative); a rebuild blocks the engine for < 30 ms on `practice-2027` (measured in a test); round-trip load → export → load is identical. Deps: P0.*.
- **B2 ui: 2D maze editor** [~1500]. Scope: canvas editor (DPR-aware, pan/zoom), tools wall/tile paint/victim/checkpoint/start, floor layers, undo/redo (client), live validation panel with click-to-tile, dirty state + "Apply to 3D", import/export/save-as, generator dialog with preview. AC: shots; vitest for edit reducer + undo; after an edit and apply, the arena re-renders the new maze. Deps: B1.

**Track C: Data**
- **C1 refactor + Victim Studio api** [~900]. Scope: move variance configs, `DATASET_GEN_PRESETS`, ROI script helpers, category filter into `dataset/` (re-export for ImGui); `victim_presets.py` on config objects; extract `capture_victim_view` (`main.py:888-963`) into `dataset/victim_studio.py`; `data.victim` stream + meta; presets CRUD. AC: ImGui still imports; capture test returns a frame with pose meta; preset save/load round-trip. Deps: P0.*.
- **C2 dataset generation jobs** [~700]. Scope: fast2d process job, pbr3d GL job (**fix `gt_bw` at `main.py:1022`**), dataset runs, generation presets API. AC: a 20-sample fast2d job and a 10-sample pbr3d job in tests produce datasets + runs; the gt_bw test asserts Otsu vs grey output differs; cancel leaves a consistent dataset (or is documented as rollback). Deps: C1.
- **C3 dataset explorer api** [~700]. Scope: `dataset/explorer.py` (moved from `dataset_panel.py:101-340`, batch relabel/delete, no 32×32 forced resize), atlas PNG endpoint with ETag, sample meta paging. AC: tests on a fixture dataset (32 and 64 px): atlas dimensions, relabel and delete persisted, npz consistent. Deps: P0.*. Parallel: with C1/C2.
- **C4 ui: Studio + Generate** [~1300]. Scope: Data tabs "Studio" (capture view, variance cards, presets) and "Generate" (mode segmented Fast 2D / 3D PBR, schema-driven forms, start → jobs tray, link to the run). Deps: C1, C2.
- **C5 ui: Explore & clean** [~1100]. Scope: virtualized atlas grid, class filter, multi-select (shift/ctrl, box), keyboard relabel (`1-9` class keys, `Del`), inspector with metadata. AC: 10k-sample fixture scrolls smoothly (Playwright trace: no long tasks > 50 ms); shots. Deps: C3.

**Track D: Train**
- **D1 api: training process job** [~900]. Scope: extract `train_cnn()` from `cnn_trainer.py:524-720`, `TrainConfig` DTO, process job, per-epoch metrics, artifacts (onnx, labels, confusion, per-class), parent = dataset run. AC: 1-epoch training on a tiny fixture in a test (marked `slow`), run has metrics.jsonl and model; cancel kills the child within 5 s; the engine keeps ticking during training (tick-rate assertion). Deps: P0.*, C3 (dataset service) or a fixture.
- **D2 api: ONNX tester** [~500]. Scope: load cache, predict + perturbation, evaluate job. AC: tests with the model from D1 or a committed tiny ONNX fixture. Deps: C3.
- **D3 ui: Train + Tester** [~1400]. Scope: config form, live uPlot loss/acc curves from `run.metrics`, confusion matrix, per-class table, deploy shortcut (calls the Robot deploy endpoint if G2 has landed, else hidden); Tester with sample picker, perturbation pad (noise/brightness/blur/rotation/flip with live predict), batch eval results with misclassified filter. Deps: D1, D2.

**Track E: Vision**
- **E0 refactor: node param specs** [~800, mostly declarative]. Scope: add `params_spec` (type, min, max, step, enum labels) to `register_node` and every node in `vision/nodes/*`, sourced from `vision_ui.py:175-330`; ImGui may keep its own widgets. AC: test that every `default_params` key has a spec, and default values lie within their ranges. Deps: none (can start in Phase 0). Parallel: yes.
- **E1 api: graphs, tabs, previews, presets, C++ export** [~1200]. Scope: tab store with autosave, PUT graph with validation, WS param patch, `vision/preview_service.py` (from `main.py:124-292`), sources (sim, victim studio if C1 has landed, CM5 if G1 has landed, dataset sample if C3 has landed; register them as pluggable sources so missing ones show "unavailable"), streams with ROI meta, C++ export endpoint. AC: tests for a PUT with a cycle → 422; param patch → new frame on `vision.out`; C++ export equals `export_graph_to_cpp` output. Deps: E0, P0.*.
- **E2 ui: node editor** [~1500]. Scope: React Flow canvas, node palette from the catalog, schema-driven param inspector, handle ↔ pin mapping, source/output/inspected-node previews, tabs, presets load/save. AC: shots; vitest for graph ↔ React Flow conversion round-trip. Deps: E1.
- **E3 api: Evolve** [~1000]. Scope: `iter_` benchmark builders, benchmark cache, evolution thread job + detail/metrics, candidate actions, preview stream, evolve run. AC: synthetic-benchmark evolution for 2 generations in a test, Pareto front in the detail payload, champion → vision tab. Deps: E1.
- **E4 ui: Evolve tool inside Vision** [~1200]. Scope: Evolve side panel/tab: benchmark builder, config, live curves + Pareto scatter (uPlot), candidate list, preview, actions. Deps: E3.

**Track F: Runs**
- **F1 api** [~500]. Runs endpoints, compare (config diff + aligned metrics), artifact serving with path checks. Deps: P0.4.
- **F2 ui: Runs list, detail, compare** [~1400]. Table with kind/tag filters and search; detail with config, metrics charts, artifacts, lineage; compare 2–4 runs side by side (overlaid curves, config diff highlighting). Deps: F1.
- **F3 ui: pipeline status + guided flow** [~600]. Header pipeline chips (sim → data → train → eval → deploy) with staleness from lineage, "next step" CTA per section, palette commands. Deps: F1; best after C2, D1, A3, G2 exist.

**Track G: Robot**
- **G1 api: connection + RobotLink + streams** [~1100]. Scope: `robot.connection` settings, `hardware/robot_link.py` (pollers without UI state), move imgui `draw_*` out of `hardware/*`, telemetry topic, `robot.vision` passthrough + `robot.calib` streams, streamer start/stop/refresh/mode. AC: a fake CM5 HTTP server fixture (aiohttp/`http.server` on localhost) serves `/status`, `/result.json`, `/frame.jpg`; telemetry and frames arrive over WS; no imgui import from `hardware/`. Deps: P0.*.
- **G2 api: deploy center** [~700]. Scope: `hardware/deploy.py` that unifies the four deploy paths into steps taking `RobotConnection` with a streamed subprocess log; deploy run records the model sha and graph hash. AC: tests with `ssh`/`scp` replaced by a fake transport (inject `ssh_run`/`scp_files`), step failures surface in the job; host comes only from settings. Deps: G1.
- **G3 api: calibration + power** [~600]. Scope: pure `hardware/calibration.py` (fisheye + pinhole), capture/clear/run/apply, power with confirm token. AC: calibration on the checkerboard images in `calib_boards/` (if present) or synthetic boards; apply updates `arena.lens` and re-renders. Deps: G1.
- **G4 ui: Robot screen** [~1400]. Connection card (one host), status/telemetry, stream view with overlay, deploy center (checkboxes model/vision/calib server, artifact pickers fed by Runs, live log), calibration workflow (live corners, capture/auto-capture, count, run, RMS/FOV result, apply), power controls behind a confirm dialog. Deps: G1–G3.
- **G5 (post-parity): live robot mirror.** Real CM5 pose, map and cams mirrored in Arena. This needs streamer-side changes in `cm5/rcj_vision_stream.cpp`; plan it separately.

### Phase 2: parity gate (serial, small)
- **P2.1 parity audit** [~300]. A checklist in `docs/WEB_PARITY.md` maps every ImGui control and command (`ui/panels/*`, `command_palette.py:28-88`) to its web home or to an explicit "cut" (Live API panel). The palette must cover every section action. Shots of all 7 sections × 2 themes. AC: the user signs off on the shots.

### Phase 3: cleanup (serial)
- **X1 delete the ImGui UI** [deletion-heavy]. Remove `src/rcj_sim/ui/`, the ImGui loop in `main.py` (`rcj-sim` becomes the web server and opens the browser unless `--no-browser`), the `imgui-bundle` dependency, `imgui.ini`, the top-level shims (`src/rcj_sim/*.py` except `main.py`/`__init__.py`), and `ui/tasks.py` (update `test_architecture_and_perf.py:18,138`). Remove `GeneticEvolverSession` if unused (`genetic_evolver.py:1600`; only snapshot shims reference it). AC: `rg imgui src tests` is empty; full suite is green; `uv run rcj-sim` serves the UI.
- **X2 docs** [~400]. README (German): install, `rcj-sim`, remote use with token/HTTPS, dev workflow (`npm run dev` + server). CLAUDE.md: new architecture table (`server/`, `web/`), engine/job rules ("GL only via `engine.call` or GL jobs"; "regenerate, never hand-merge, `schema.d.ts`"), commands (`npm --prefix web run check`, `shots`), conventions (colours from `ds/tokens.css`). `docs/WEB_ARCHITECTURE.md` with the protocol table. Update APP_AUDIT entries that are now fixed.
- **X3 packaging** [~200]. Build `web/dist` in CI/release; the wheel includes the dist; `uv run rcj-sim` warns if the dist is missing.

---

## 5. Testing and verification (agents can run all of this themselves)

- **Python:** `uv run pytest -q` (add marker `slow` for training/eval; the default run excludes slow, and `-m slow` runs them).
  - New fixtures in `tests/conftest.py`:
    - `engine` (session): `Engine(gl="auto")` started in its own thread on `assets/sample_maze.json` with `tmp_path`-based state/runs dirs.
    - `client`: `fastapi.testclient.TestClient(create_app(engine))`.
    - `ws`: `client.websocket_connect("/ws")` with helpers `recv_frame()` (parse the header) and `recv_topic(name)`.
    - `fake_cm5`: a local HTTP server.
    - `fake_transport`: patches `ssh_run`/`scp_files`.
  - The existing `gl_ctx` stays for the renderer tests. The engine fixture must not run in the same session thread as `gl_ctx`; it gets its own context, and EGL makes that trivial.
  - Contract tests: `test_openapi_drift.py`, `test_no_imgui_in_server.py`, and perf smoke tests (engine tick ≥ 50 Hz with `arena.main` subscribed while a GL job runs; rebuild stall < 30 ms).
- **Frontend:** `npm --prefix web run check` = `tsc -b && oxlint && vitest run`. vitest + jsdom + Testing Library + `vitest-canvas-mock`; unit tests for `protocol.ts`, socket reconnect/replay, hotkey scopes, StreamCanvas redraw-on-resize (assert `drawImage` is called with the retained bitmap after a resize), graph ↔ React Flow conversion, maze editor reducer.
- **Visual:** `npm --prefix web run shots -- --section arena [--out DIR]`. It starts `rcj-sim-web --port 0 --state-dir <tmp> --maze assets/sample_maze.json`, opens each section at 1600×1000, `deviceScaleFactor: 2`, light and dark, waits for the `data-ready` attribute that sections set once their streams have drawn, and writes `<section>-<theme>@2x.png`. The default out dir is the scratchpad, so agents can open the PNGs with Read and review them. `--section __ds` shoots the gallery. Black-canvas and latency specs run in the same Playwright project (`npm --prefix web run e2e`).
- **Review loop:** each section PR includes its shots (light/dark), the parity checklist rows it closes, and test output. Opus reviews against the shots.

---

## 6. Risks, and decisions I made for you

**Risks**
1. **GL-thread contention.** The GL-slice jobs (3D export, eval, benchmark) share the engine with the live view. Mitigations: an adaptive budget and the subscription-aware rendering; the long-term option is a second standalone-context process for eval/export. `evaluate_combinations` already supports its own context (`maze_evaluator.py:501,601`).
2. **Shared-scene mutation by the 3D exporter** (`refresh_victim_gpu_material`, lighting via `begin_frame`). The arena may show randomized victims during export. Mitigation: invalidate signatures per slice and show an "Exporting – scene in use" chip on the viewport. The real fix is a dedicated scene (risk 1).
3. **GIL pressure** from the evolution thread and Python-heavy CGP. Measure in A3/E3 perf tests and move to the process executor if engine ticks drop below 45 Hz.
4. **EGL availability** on teammates' machines (NVIDIA proprietary and Mesa both ship EGL). The GLFW fallback still needs a display. This is documented.
5. **WebCodecs needs HTTPS.** The H.264 path is useless on plain-HTTP LAN; JPEG stays the default.
6. **Multi-client semantics.** One sim, one robot and one orbit camera are shared by all browsers, so concurrent drivers interfere. This is acceptable for the stated users and noted in the README.
7. **Parallel-agent merge conflicts** on `routers/__init__.py`, `app/routes.tsx`, `lib/commands.ts` and the generated schema. Mitigations: one-line registrations and the regenerate-don't-merge rule.
8. **Keeping ImGui alive during the migration.** Every backend extraction must keep `main.py` working through re-exports. Only import-level and test-level checks are automatable; the user should smoke-launch `rcj-sim` before merging refactor chunks C1/E0/G1.
9. **APP_AUDIT bugs** (maze export NameError, 64→32 downscale, cognitive-ring parity). Verify each before relying on the affected function; the B1/C3 AC include checks.
10. **Vision pin-id model.** `VisionGraph` uses integer pin ids, while React Flow uses string handles. E2 needs a careful bidirectional mapping test.

**Decisions made on your behalf**
- `runs/` directory (run.json + metrics.jsonl + artifacts) instead of SQLite. Settings in one JSON file at `.rcj/settings.json`. View prefs in localStorage.
- `openapi-typescript` + `openapi-fetch` from FastAPI's OpenAPI. Pydantic DTOs in `server/schemas`; core dataclasses stay pydantic-free.
- Training and Fast-2D generation in subprocesses. GL jobs time-sliced on the engine thread. Evolution on a thread for v1.
- EGL standalone context by default (true headless).
- Detection/ROI/corner overlays and 2D maps are drawn client-side from data (crisp at any DPR), not burned into frames.
- Credit-based stream backpressure with per-subscription adaptive JPEG quality. A 32-byte header with a meta block.
- Vision graph editing is client-authoritative (full PUT on structural change, WS patch for params). Node param ranges move into the registry.
- Libraries: zustand, TanStack Query, wouter, Radix, cmdk, sonner, React Flow 12, uPlot, TanStack Virtual, lucide; CSS Modules + tokens (no Tailwind).
- Loopback bind by default; token auth for non-loopback; filesystem allowlist.
- `rcj-sim-web` during the migration; `rcj-sim` becomes the web app in X1. The Live HTTP API survives only as `--live-api`.
- Sections and chunks are PR'd into `ui-rework` (the epic branch), and `ui-rework` goes to `master` after X2.

### Critical files for implementation
- /home/mo/prj/hub/src/rcj_sim/main.py (all logic to extract: lines 48, 124-292, 295-333, 451-483, 603-665, 673-1074)
- /home/mo/prj/hub/src/rcj_sim/core/app_context.py (AppContext, `rebuild_scene` split, MSAA FBO)
- /home/mo/prj/hub/.claude/worktrees/agent-a99f8660ac7c737a6/src/rcj_sim/server/sim_host.py and /home/mo/prj/hub/.claude/worktrees/agent-a99f8660ac7c737a6/web/src/net.ts (spike patterns to port)
- /home/mo/prj/hub/src/rcj_sim/ui/state.py (UI-owned configs to move; the settings inventory)
- /home/mo/prj/hub/src/rcj_sim/hardware/pi_calib_hub.py and /home/mo/prj/hub/src/rcj_sim/hardware/cm5_vision_hub.py (single connection, deploy unification, removing imgui from backend)
- /home/mo/prj/hub/src/rcj_sim/dataset/cnn_trainer.py (`train_cnn` extraction for the process job)
- /home/mo/prj/hub/src/rcj_sim/vision/registry.py (param specs for the web node editor)
- /home/mo/prj/hub/tests/conftest.py (engine/client/ws fixtures)
