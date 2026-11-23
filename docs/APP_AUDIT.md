# `rcj-maze-sim` Full Application Audit


**Date:** 2026-11-20  
**Scope:** Full repository (`17,842` LOC across 24 Python modules in `src/rcj_sim/`, 3 CM5 C++/shell files in `cm5/`, `scripts/`, and 8 test files in `tests/`).


> **Status update (2026-11-23, docs X2 / #90).** Re-checked against `ui-rework` (3209e33) and the final web-only layout. File paths in the original text below are historical: modules moved into `core/`, `render/`, `vision/`, `dataset/`, `hardware/`, and the ImGui files (`main.py` loop, `ui/`, `ui_overlay.py`, `vision_ui.py`, `file_browser.py`, `dataset_explorer` UI parts) are gone with X1/#89. Entries are marked **fixed** (code read, behaviour no longer present), **removed with ImGui** (only affected ImGui code), **open** (still true), or **unverified** (could not be confirmed quickly; treat as open). "Read" means verified by reading the code, not by a regression test.

| # | Entry | Status | Evidence |
|---|---|---|---|
| 1 | Maze export `NameError` (`cfg`) | fixed | `maze_data_to_rcjmaze_2027` now takes `maze.settings`; the `cfg` use sits in the generator where `cfg` exists (`core/maze_generator.py`) |
| 2 | Alu posts fallback `NameError` | fixed (read) | `_collect_alu_post_instances` is restructured around `has_glb`; the copy-pasted ramp block is gone (`render/mesh_builder.py`) |
| 3 | `cam_y` `UnboundLocalError` | fixed | `cam_y` is assigned before the retry loops (`dataset/pose_sampler.py`) |
| 4 | 64x64 fake patch 32x32 | fixed | `generate_grayscale_fake_patch(size, rng)` (`dataset/exporter_3d.py`) |
| 5 | `fitEllipse` crash | fixed | C++ guards `size() >= 5` and catches `cv::Exception`; Python nodes check `len(c) >= 5` and catch `cv2.error` (`vision/nodes/cognitive.py`) |
| 6 | 64x64 downscaled to 32x32 on load | fixed | `dataset/explorer.py` keeps native size |
| 7 | 5-class Fast 2D only 4 rings | fixed (read) | `cog_idx` counter is passed as `combo_idx` (`dataset/synth_2d.py`) |
| 8 | CM5 `--w/--h`, `--v4l2` ignored | fixed | hub sends `--width/--height`, the C++ parser also accepts `--w/--h`, `--v4l2` is handled (`hardware/cm5_vision_hub.py`, `cm5/rcj_vision_stream.cpp`) |
| 9 | Cognitive rings 2x radius parity | fixed | C++ uses `rx * 0.725f` (`vision/nodes/cognitive.py`) |
| 10 | Left-cam victims gated by right wall | fixed | `detection_wall_ok(robot, cam)` picks the wall of the detecting camera (`core/sim_tick.py`) |
| 11 | ONNX tester ignores `otsu` | fixed | sidecar `preprocess` is read and applied (`dataset/cnn_trainer.py`) |
| 12 | `rpicam-vid` stderr deadlock | fixed | `stderr=subprocess.DEVNULL` (`scripts/pi_libcamera_calib.py`) |
| 13 | C++ use-after-free on shutdown | open (unverified) | client threads are still `.detach()`ed (`cm5/rcj_vision_stream.cpp`) |
| 14 | Blocking `accept()`, no socket timeouts | fixed | `poll()` loop and `SO_RCVTIMEO` are present |
| 15 | Stale JPEG in `json` mode | fixed | `latest_jpeg.reset()` in JSON mode; `latest_jpeg` is a `shared_ptr` |
| 2.1 | `TrainState` unsynchronised | fixed (read) | `_lock` guards state (`dataset/cnn_trainer.py`) |
| 2.1 | `CM5VisionState`/`FisheyeParams` races, polling threads | unverified | polling threads are joined on stop (`hardware/*_hub.py`); lock coverage not re-checked |
| 2.1 | Live graph passed to deploy thread | removed with ImGui (web path unverified) | the ImGui `vision_ui.py` call is gone; the web deploy path was not re-checked |
| 2.1 | C++ `static` state, dual camera | fixed | no `static` net/deque in the generated code (`vision/`) |
| 2.2 | Scene GPU leak on maze rebuild | unverified | `release()` exists on renderer items; rebuild path not re-checked |
| 2.2 | Depth renderbuffer leak on resize | removed with ImGui | lived in the `main.py` ImGui loop; web FBOs live in `server/arena_streams.py` |
| 2.2 | Fisheye FBO leak | fixed | `release()` on the rig (`render/fisheye_rig.py`) |
| 2.2 | `_STUDIO_CACHE`, `_undistort_cache` unbounded | open | both caches still exist (`dataset/studio_scene.py`, `vision/graph.py`) |
| 2.2 | `DatasetExplorerState` textures | removed with ImGui | textures were ImGui previews; the web serves PNGs |
| 2.3 | Unquoted SSH commands | fixed (read) | `shlex.quote` in `hardware/cm5_vision_hub.py`, `deploy.py`; `ssh -G -- host` in `cm5_transport.py`. `deploy.sh` not re-checked |
| 2.3 | Unauthenticated remote power on the Pi | open | `scripts/pi_libcamera_calib.py` still serves `POST /system` with `--bind 0.0.0.0` and no token. The web app adds a single-use confirmation token before it calls it, which does not protect the Pi endpoint itself |
| 2.3 | Live API DoS and lock-held I/O | fixed (partly) | `Content-Length` is validated and capped (400/413); lock-held socket writes not re-checked |
| 2.3 | Dataset corruption edge cases | unverified | native size and ids changed in `dataset/explorer.py`; `append=True` behaviour not re-checked |
| 2.3 | `file_browser` rmtree without confirm | removed with ImGui | ImGui-only file; web deletes go through confirmed API calls |
| 3 | Workspace 4 and 5 fallback window | removed with ImGui | |
| 3 | Incomplete `scene_sig` | unverified | replaced by `scene_signature` in `server/`; field coverage not re-checked |
| 3 | LED shadow map texel mismatch | fixed | shader constant is `384.0` like `LED_SHADOW_MAP_SIZE` |
| 3 | Duplicate `invert` op | fixed | one registry entry (`vision/nodes/preprocess.py`) |
| 3 | No pin-type/cycle validation, Delete key removes source/output | unverified | |
| 3 | Preset 8 `min_circ`/`size` | open | `min_circ` key still in `vision/presets.py` and `assets/vision_pipelines/smiley_cognitive_full.json` (the node reads `min_circularity`) |
| 3 | `fill_holes` border | fixed | `copyMakeBorder` pad in the C++ emitter (`vision/nodes/morphology.py`) |
| 3 | Dead `max_aspect` filter | fixed (read) | `min_aspect`/`max_aspect` are both used (`vision/nodes/contours.py`) |
| 3 | `onnx_classifier` vote leaks | unverified | |
| 3 | 8 ops without C++ emitters, `undistort` no-op in C++ | unverified | |
| 3 | Preset save/load `.json` asymmetry | unverified | ImGui dialogs are gone; `core/victim_presets.py` sanitises names on both sides |
| 3 | FPS double-counted in YUV420 | unverified | |
| 4.1 | `ssh -G` on the UI thread | removed with ImGui | the per-frame `@property` was ImGui-driven; `ssh -G` now runs in `cm5_transport.py` on connect |
| 4.2 | Blocking disk/inference on the ImGui thread | removed with ImGui | the web uses jobs and the io pool |
| 4.3 | 60+ short-lived TCP connections in the CM5 hub | unverified | |
| 4.4 | Per-frame GPU readbacks | fixed by design | frames render on demand with signature gating (`docs/WEB_ARCHITECTURE.md`, section 5) |
| 4.5 | Slow startup texture generation | unverified | |
| 4.6 | Per-frame preview re-uploads | removed with ImGui | |
| 4.7 | Redundant PBR uniforms and noise | unverified | |
| 4.8 | C++ deep copies under locks | fixed (partly) | `latest_jpeg` is a `shared_ptr`; frame copies not re-checked |
| 4.9 | Vision/training CPU churn | unverified | |

Roadmap items below are historical. Open ones: C++ detached threads (#13), the Pi `/system` authentication, unbounded caches, preset `min_circ`, and everything marked unverified.

---

## Executive Summary

`rcj-maze-sim` has grown into a capable end-to-end robotics studio covering 3D PBR fisheye simulation, 2D maze editing, a node-based OpenCV/ONNX Vision Lab with C++20 export, a 3-step Dataset & CNN training studio, and live Raspberry Pi CM5 deployment/streaming.

However, rapid feature iteration has introduced **critical silent accuracy bugs** (64×64 datasets silently downscaled to 32×32 on load; 5-class Fast 2D only generating 4-ring cognitive targets; CM5 CLI flag mismatches ignoring `--w`/`--h` and `--v4l2`; a 2× ellipse radius mismatch in C++ `cognitive_rings`), **several hard crashes** (`NameError` on maze export and aluminum post fallback), **systemic OpenGL resource leaks** on maze rebuilds, **cross-thread data races**, and **high-impact UI/render stalls**.

```mermaid
flowchart LR
    subgraph Hub["Desktop Hub (Python / ModernGL / ImGui)"]
        Main["main.py (1,017 LOC)\nMain Loop + globals()"]
        Sim["3D PBR & Fisheye\npbr_renderer / fisheye_rig / robot"]
        Vis["Vision Lab\nvision_pipeline (2,314 LOC)\nvision_cpp_export (624 LOC)"]
        DS["Dataset & CNN Studio\ndataset_exporter (1,690 LOC)\ndataset_explorer / cnn_trainer"]
        CM5Hub["CM5 Clients\ncm5_vision_hub / pi_calib_hub"]
    end
    subgraph CM5["Raspberry Pi CM5 (robobert)"]
        Cpp["rcj_vision_stream.cpp\n+ pipeline.hpp (:8090)"]
        Calib["pi_libcamera_calib.py\n+ rpicam-vid (:8766)"]
    end
    Main --> Sim
    Main --> Vis
    Main --> DS
    Main --> CM5Hub
    Vis -- "SCP + g++" --> Cpp
    CM5Hub -- "SSH + HTTP" --> Cpp
    CM5Hub -- "SSH + HTTP" --> Calib
```

### Health Scorecard

| Subsystem | Maintainability | Reliability | Performance | Top Priority |
| :--- | :---: | :---: | :---: | :--- |
| **Core & 3D Renderer** | Low (`globals()` in `main.py`) | Medium | Medium | Fix `maze_generator` / `mesh_builder` `NameError`s, left-cam victim gating, and GPU leaks on scene rebuild |
| **Vision Pipeline & C++ Export** | Low (`2,314` LOC monolith) | Medium | Medium | Fix 2× `cognitive_rings` mask parity, `fitEllipse` crash, `fill_holes` border, and `static` C++ state |
| **Dataset Studio & CNN Trainer** | Medium | Low–Medium | Medium | Fix 32×32 forced downscale, 4-ring cognitive bug, `TrainState` races, and `append=True` `.npz` corruption |
| **CM5 Streamer & Hub Clients** | Medium | Low–Medium | High (C++) / Low (Hub) | Fix `--w`/`--h` & `--v4l2` mismatch, detached-thread UAF, `rpicam-vid` stderr deadlock, and `ssh -G` UI freeze |
| **Testing & CI** | Medium (`38` tests) | Medium | Good | Add `cm5_vision_hub` tests, `g++` compile check in CI, and `pi_calib` edge-case coverage |

---

## 1. Critical Bugs & Silent Failures (P0)

### 1.1 Hard Crashes
1. **Maze Export `NameError` ([maze_generator.py](file:///home/mo/prj/hub/src/rcj_sim/maze_generator.py#L677)):** `maze_data_to_rcjmaze_2027(maze)` references undefined `cfg.ceiling_clearance_mm`. Exporting any maze from the UI ([main.py](file:///home/mo/prj/hub/src/rcj_sim/main.py#L804)) always crashes.
2. **Aluminum Posts Fallback `NameError` ([mesh_builder.py](file:///home/mo/prj/hub/src/rcj_sim/mesh_builder.py#L487-L505)):** When the STEP/GLB profile is missing (`glb_template is None`), `build_alu_posts_mesh` executes a copy-pasted ramp-wall block referencing undefined `t` (`wall_thickness_m`) and emits sloped walls instead of posts.
3. **`UnboundLocalError` for `cam_y` in 3D Dataset Pose Sampling ([dataset_exporter.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_exporter.py#L229-L268)):** `cam_y` is only assigned inside `_is_robot_clear(...)` branches; if both retry loops fail, line 328 raises `UnboundLocalError`.
4. **3D PBR 64×64 Export Fake-Patch Shape Mismatch ([dataset_exporter.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_exporter.py#L746)):** Hardcodes `generate_grayscale_fake_patch(32, rng)` even when `size=64` (partially masked by resize-before-stack, but still upscales 32×32 fakes to 64×64).
5. **C++ `cv::fitEllipse` Crash on `<5`-Point / Collinear Contours ([vision_cpp_export.py](file:///home/mo/prj/hub/src/rcj_sim/vision_cpp_export.py#L401)):** C++ `cognitive_rings` calls `cv::fitEllipse(*best_it)` without checking `size() >= 5` or catching `cv::Exception`. Python nodes ([vision_pipeline.py](file:///home/mo/prj/hub/src/rcj_sim/vision_pipeline.py#L948)) also crash on collinear 5+ point contours.

### 1.2 Silent Accuracy & Hardware Bugs
6. **64×64 Datasets Silently Downscaled to 32×32 on Load ([dataset_explorer.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_explorer.py#L128-L129)):** `load_dataset()` resizes every loaded PNG to `(32, 32)`.
   - Relabeling or deleting any sample rewrites `dataset.npz` at 32×32 ([dataset_explorer.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_explorer.py#L184)).
   - Testing a 64×64 ONNX model feeds 32×32 images that get upscaled back to 64×64, artificially degrading accuracy.
7. **5-Class Fast 2D Preset Only Generates 4-Ring Cognitive Targets ([dataset_exporter.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_exporter.py#L1425-L1431)):** In `SYNTH_CLASS_PRESETS[1]` (length 5), `"__cognitive__"` is always at `i % 5 == 3`. Passing `combo_idx=i` computes `(combo_idx % 5) + 1 == 4` every time—never generating 1, 2, 3, or 5 rings.
8. **CM5 Streamer CLI Mismatch — `--w`/`--h` & `--v4l2` Silently Ignored ([rcj_vision_stream.cpp](file:///home/mo/prj/hub/cm5/rcj_vision_stream.cpp#L284-L299), [cm5_vision_hub.py](file:///home/mo/prj/hub/src/rcj_sim/cm5_vision_hub.py#L122-L123)):**
   - Hub passes `--w {w} --h {h}`, but C++ only parses `--width` and `--height` (resolution selector in UI has no effect).
   - Loop `for (int i = 1; i + 1 < argc; ++i)` skips the final argument; since `--v4l2` is appended last by the hub, it is never parsed.
9. **Cognitive Rings 2× Inner-Mask Radius Parity Bug ([vision_pipeline.py](file:///home/mo/prj/hub/src/rcj_sim/vision_pipeline.py#L1509) vs [vision_cpp_export.py](file:///home/mo/prj/hub/src/rcj_sim/vision_cpp_export.py#L412)):** Python `cv2.ellipse` takes full diameters (`rx * 1.45` → radius `0.725 * rx`), whereas C++ `cv::ellipse(center, Size2f(rx * 1.45f, ...))` takes **half-axes** (radius `1.45 * rx`, larger than the outer target!).
10. **Left-Camera Victim Detections Gated by Right-Wall Check ([main.py](file:///home/mo/prj/hub/src/rcj_sim/main.py#L747-L762)):** `best_det` can come from either left or right fisheye camera, but `wall_ok=robot.has_right_wall()` is passed unconditionally, dropping left-wall victims when no right wall exists.
11. **ONNX Tester Ignores `preprocess: "otsu"` ([cnn_trainer.py](file:///home/mo/prj/hub/src/rcj_sim/cnn_trainer.py#L558-L596)):** `load_onnx_classifier()` discards `"preprocess"` from `.labels.json`, so Otsu-trained models are evaluated on raw grayscale in the Tester.
12. **`rpicam-vid` 64 KB `stderr` Pipe Deadlock ([pi_libcamera_calib.py](file:///home/mo/prj/hub/scripts/pi_libcamera_calib.py#L328-L392)):** Opens `stderr=subprocess.PIPE` without draining it; once libcamera logs fill the 64 KB kernel pipe buffer, the camera stream freezes indefinitely.

### 1.3 CM5 C++ Server Concurrency & Lifecycle Bugs ([rcj_vision_stream.cpp](file:///home/mo/prj/hub/cm5/rcj_vision_stream.cpp))
13. **Use-After-Free on Shutdown (`L301, L325-L333`):** `SharedState st` is stack-allocated in `main()`, while client handlers are spawned with `.detach()`. Exiting `main()` destroys `st` while `/stream.mjpg` or `/stream.json` threads still reference it.
14. **Blocking `accept()` & Missing Socket Timeouts (`L166-L185, L322-L326`):** `accept()` blocks indefinitely on `SIGINT`/`SIGTERM` (due to `SA_RESTART`) or camera failure; clients without `SO_RCVTIMEO`/`SO_SNDTIMEO` can hang threads forever and keep `st.image_clients > 0`.
15. **Stale JPEG Served in `json` Mode (`L150-L160, L225-L265`):** Switching to `mode=json` stops encoding new JPEGs but leaves the old `st.latest_jpeg` in memory while `out_seq` keeps incrementing, serving a frozen image to `/frame.jpg` and `/stream.mjpg`.

---

## 2. Thread Safety, Resource Leaks & Security (P1)

### 2.1 Concurrency & Race Conditions
- **`TrainState` Unsynchronized Mutation ([cnn_trainer.py](file:///home/mo/prj/hub/src/rcj_sim/cnn_trainer.py#L417-L527), [dataset_explorer.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_explorer.py#L404)):** `_worker()` mutates history lists and sets `confusion_matrix` before `confusion_classes` with no lock (risking `IndexError` in `_draw_confusion_matrix`), and reads live editable UI fields instead of snapshotting them on start.
- **Unsynchronized `CM5VisionState` & `FisheyeParams`:** `cm5_vision_hub.py` mutates `busy`/telemetry without `_lock`, `push_cm5_vision_mode` has no `try/except`, and `stop_*_polling` in both `cm5_vision_hub.py` and `pi_calib_hub.py` never joins `_poll_thread`. `calibrate_and_apply_pi` ([pi_calib_hub.py](file:///home/mo/prj/hub/src/rcj_sim/pi_calib_hub.py#L212-L267)) mutates `fisheye` from a background thread while the GL thread reads it.
- **Live Graph Passed to Background Deploy Thread ([vision_ui.py](file:///home/mo/prj/hub/src/rcj_sim/vision_ui.py#L535-L543)):** `deploy_vision_cpp_to_cm5` reads `state.graph` concurrently while the UI edits it.
- **C++ `static` State Prevents Dual-Camera Execution ([vision_cpp_export.py](file:///home/mo/prj/hub/src/rcj_sim/vision_cpp_export.py#L317-L319)):** `static cv::dnn::Net` and `static std::deque<std::string>` inside `run_vision_pipeline_ex` corrupt state if left and right cameras run in parallel threads.

### 2.2 OpenGL & Memory Leaks
- **Full Scene GPU Leak on Maze Rebuild ([main.py](file:///home/mo/prj/hub/src/rcj_sim/main.py#L226-L268), [pbr_renderer.py](file:///home/mo/prj/hub/src/rcj_sim/pbr_renderer.py#L472-L555)):** `static_items.clear()` and `victim_items.clear()` never release VAOs, VBOs, IBOs, or textures; `renderer._textures_to_release` accumulates textures and is never drained.
- **Depth Renderbuffer Leak on Resize ([main.py](file:///home/mo/prj/hub/src/rcj_sim/main.py#L416-L426)):** `sim_depth` is never stored or released when recreating `sim_fbo`.
- **Raw PyOpenGL FBO Leak ([fisheye_rig.py](file:///home/mo/prj/hub/src/rcj_sim/fisheye_rig.py#L246-L272)):** 18 raw FBOs created via `glGenFramebuffers` + cubemaps/textures have no `release()` path.
- **Unbounded Caches & Explorer Textures:** `_STUDIO_CACHE` ([dataset_exporter.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_exporter.py#L545-L574)) leaks `PBRRenderer` GPU objects and ignores `MazeSettings` changes; `_undistort_cache` ([vision_pipeline.py](file:///home/mo/prj/hub/src/rcj_sim/vision_pipeline.py#L399,L1326)) leaks ~3–6 MB remap pairs per slider drag; `DatasetExplorerState` textures (`_gl_textures`, `_preview_tex`, `_test_preview_tex`) and `VisionState.close_tab` (`ed.destroy_editor`) are never released.

### 2.3 Security & Data Integrity
- **Unquoted SSH Commands & Missing `--`:** `cm5_vision_hub.py`, `pi_calib_hub.py`, `cnn_trainer.py:548`, `vision_cpp_export.py:583-614`, and `deploy.sh` interpolate remote paths unquoted and omit `--` before `host`.
- **Unauthenticated Remote Power Control ([pi_libcamera_calib.py](file:///home/mo/prj/hub/scripts/pi_libcamera_calib.py#L612-L626)):** `POST /system` (`reboot`/`shutdown`) listens on `0.0.0.0:8766` with no token/auth.
- **Live API DoS & Lock-Held I/O ([live_api.py](file:///home/mo/prj/hub/src/rcj_sim/live_api.py#L58-L114)):** No `Content-Length` limit or exception handling in `do_POST`; `do_GET` holds `state.lock` across socket writes; `discovered_tiles` grows unboundedly.
- **Dataset Corruption Edge Cases:**
  - `DatasetSample.idx` vs list index mismatch when any PNG is missing ([dataset_explorer.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_explorer.py#L122-L130)).
  - `append=True` drops prior samples in `dataset.npz` (3D) or leaves it stale (2D), and collides filenames after deletions ([dataset_exporter.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_exporter.py#L721,L950-L955,L1628-L1633)).
  - `file_browser.py:211-217` runs `shutil.rmtree` on click with no confirmation modal and no `try/except`.

---

## 3. Vision Parity, UI & Edge-Case Bugs (P2)

- **Workspace 4 & 5 Fallback Window ([ui_overlay.py](file:///home/mo/prj/hub/src/rcj_sim/ui_overlay.py#L544-L555,L1085-L1110)):** `draw_dataset_studio_tabs()` and `##CM5SubTabs` render without an enclosing `imgui.begin(...)` window, falling into ImGui's `Debug##Default` window while dead dock-builder code still targets the old 5 windows.
- **Incomplete Render Dirty-Check (`scene_sig`) ([main.py](file:///home/mo/prj/hub/src/rcj_sim/main.py#L371-L388)):** Only hashes `overhead_lights[0]` and omits `bounce_intensity`, `noise_seed`, `led_falloff`, `fisheye.k3/k4`, `robot.y`, `robot.pitch_rad`, and material preset swaps.
- **LED Shadow Map Texel Mismatch ([pbr_renderer.py](file:///home/mo/prj/hub/src/rcj_sim/pbr_renderer.py#L221,L455)):** Shadow maps are `384×384`, but `LedShadowPCF` divides by `512.0`.
- **Vision Pipeline Bugs ([vision_pipeline.py](file:///home/mo/prj/hub/src/rcj_sim/vision_pipeline.py), [vision_cpp_export.py](file:///home/mo/prj/hub/src/rcj_sim/vision_cpp_export.py)):**
  - Duplicate `"invert"` op in `NODE_CATALOG` (`L246`, `L326`) and `_eval_node` (`L1042`, `L1333`).
  - No pin-type validation in `add_link()`; `from_dict()` lacks cycle validation; Delete key can delete `source`/`output` nodes.
  - Preset 8 sets `min_circ` (Python reads `min_circularity`) and `size: 32` on `roi_crop` (Python ignores `size`, C++ uses it).
  - `fill_holes` floods from `(0, 0)` without a 1px zero border—fails whenever foreground touches `(0, 0)`.
  - Dead `max_aspect` filter (`asp = min(w, h) / max(w, h) <= 1.0`).
  - `onnx_classifier` temporal voting leaks stale votes on `"NO ROI"` and duplicates votes when sliders re-evaluate a static frame.
  - 8 Vision ops (`sobel_laplacian`, `overlay`, `hough_circles`, `blob_filter`, `convex_hull`, `distance_transform`, `symmetry_score`, `smiley_algo`) fall through to invalid C++ fallbacks, and `undistort` is a no-op in C++.
- **Preset Save/Load `.json` Asymmetry:** Saving `"foo"` writes `foo.json`, while loading `"foo"` fails to append `.json` ([dataset_gen_ui.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_gen_ui.py#L218-L227), [dataset_explorer.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_explorer.py#L595-L605)).
- **FPS Double-Counted in YUV420 Calibration Mode ([pi_libcamera_calib.py](file:///home/mo/prj/hub/scripts/pi_libcamera_calib.py#L223,L407-L418)):** Reports 2× actual FPS.

---

## 4. Performance Bottlenecks

### High Impact (Directly Felt by User)
1. **UI Thread Freeze on Every Keystroke in CM5 Host Input ([pi_calib_hub.py](file:///home/mo/prj/hub/src/rcj_sim/pi_calib_hub.py#L92-L98), [cm5_vision_hub.py](file:///home/mo/prj/hub/src/rcj_sim/cm5_vision_hub.py#L66-L76)):** `effective_host` synchronously runs `subprocess.run(["ssh", "-G", h])` inside a `@property` called every ImGui frame via `state.base_url`.
2. **Blocking Main-Thread Disk & Inference Ops:** `load_dataset()` (sequential `cv2.imread`), `_persist_dataset()` (full `np.savez_compressed` on every relabel/delete), `evaluate_onnx_detailed()`, `calibrate_fisheye_from_checkerboards()`, and per-frame `glob()` polling (`list_victim_presets()`, `get_dataset_roi_script_options()`) all run on the ImGui thread.
3. **60+ Short-Lived TCP Connections/sec in CM5 Hub ([cm5_vision_hub.py](file:///home/mo/prj/hub/src/rcj_sim/cm5_vision_hub.py#L195-L222)):** Sequentially polls `/result.json` + `/frame.jpg` with `Connection: close` instead of streaming persistent `/stream.json` (NDJSON) and `/stream.mjpg`.
4. **Synchronous GPU→CPU Readbacks & Uncached Vision Evaluation ([main.py](file:///home/mo/prj/hub/src/rcj_sim/main.py#L524-L622,L747-L759)):** `tex.read()` stalls the GL pipeline every frame in live Vision modes even when the scene is static; `source_mode == 6` ignores camera sequence numbers.
5. **Slow Startup 4K Texture Generation ([textures.py](file:///home/mo/prj/hub/src/rcj_sim/textures.py#L68-L145), [main.py](file:///home/mo/prj/hub/src/rcj_sim/main.py#L155-L174)):** Loads 4K plywood maps twice (`white_painted=True/False`) and runs 32 Python iterations of `np.exp`/`np.sqrt` over `2048×2048` grids at startup.

### Medium Impact
6. **Per-Frame Preview Texture Re-Uploads ([dataset_explorer.py](file:///home/mo/prj/hub/src/rcj_sim/dataset_explorer.py#L235-L263)):** `sync_dataset_textures()` re-uploads `_preview_tex` and `_test_preview_tex` every frame even when unchanged, and runs `filtered_samples()` twice per frame.
7. **Redundant PBR Uniforms & Fragment Noise ([pbr_renderer.py](file:///home/mo/prj/hub/src/rcj_sim/pbr_renderer.py#L58,L257-L268,L645-L707)):** Re-uploads identical lighting/LED arrays across all 10 cubemap passes and evaluates 3D hash noise + per-vertex `inverse(u_model)` on every pass.
8. **CM5 C++ Deep Copies Under Locks ([rcj_vision_stream.cpp](file:///home/mo/prj/hub/cm5/rcj_vision_stream.cpp#L108,L127,L234,L256)):** Two full-frame copies under `frame_mtx` and per-client JPEG vector copies under `out_mtx` (fixable with `std::move` swap and `std::shared_ptr<const std::vector<uchar>>`).
9. **Vision & Training CPU Churn:** `cognitive_rings` runs full-frame HSV + 3× Canny + Python ray loop instead of ROI-cropped vectorized sampling; `blob_filter` does `O(N_blobs * H * W)` masking; `DataLoader` uses `num_workers=0` and ONNX benchmark runs batch-1; synthetic 2D recomputes `np.mgrid` per sample and generates discarded roughness/normal maps.

---

## 5. Improvement Roadmap

### Phase 1 — Quick Wins & Critical Fixes (High ROI, 1–2 days)
- [ ] Fix `maze_generator.py:677` (`cfg` `NameError`), `mesh_builder.py:487-505` (`t` `NameError`), `dataset_exporter.py:328` (`cam_y`), and `main.py:762` (left/right wall check).
- [ ] Fix `dataset_explorer.py:128` to preserve native 64×64 resolution, apply `preprocess: "otsu"` in ONNX Tester, and fix `combo_idx` in 5-class Fast 2D cognitive generation (`dataset_exporter.py:1570`).
- [ ] Fix CM5 CLI parsing (`--w`/`--h` + `--v4l2` at end), clear `st.latest_jpeg` in `json` mode, add socket timeouts + `poll()` loop + joinable client tracking in `cm5/rcj_vision_stream.cpp`.
- [ ] Fix `cognitive_rings` C++ 2× inner-mask radius (`rx * 0.725f`), add `size() >= 5` + `try/catch` around `fitEllipse`, and pad `fill_holes` by 1px.
- [ ] Fix `rpicam-vid` `stderr` pipe deadlock (`stderr=subprocess.DEVNULL` or drain thread) and YUV420 FPS double-counting.
- [ ] Wrap Workspace 4 & 5 in explicit fullscreen ImGui windows and remove dead dock-builder code.

### Phase 2 — Thread Safety, Resource Lifecycle & Performance (3–5 days)
- [ ] Add `threading.Lock` / immutable snapshots to `TrainState` and `CM5VisionState`; lock config widgets during training; join polling threads on stop.
- [ ] Add `.release()` to `GPUDrawItem`, `PBRRenderer`, `DualFisheyeRig`, `_STUDIO_CACHE`, `DatasetExplorerState`, and `VisionState.close_tab`.
- [ ] Cache `effective_host` asynchronously (never call `ssh -G` on the UI thread); switch `cm5_vision_hub.py` to persistent `/stream.json` + `/stream.mjpg` readers.
- [ ] Move `load_dataset`, `_persist_dataset`, and `evaluate_onnx_detailed` off the UI thread; cache `glob()` results; dirty-flag `sync_dataset_textures()` and Vision live readbacks.
- [ ] Quote all SSH commands with `shlex.quote()` and `--`; harden `live_api.py` (`Content-Length` cap, error handling, release lock before socket I/O); add delete confirmation in `file_browser.py`.

### Phase 3 — Architecture, Testing & CI (Ongoing)
- [ ] Refactor `main.py` (`run_app` + 16 `globals()` keys) into a typed `SimApp` / `SceneManager` class.
- [ ] Split `vision_pipeline.py` (`2,314` LOC) into a `src/rcj_sim/vision/` package with a single `NodeSpec` registry unifying metadata, Python eval, UI widgets, and C++ emission.
- [ ] Refactor generated `pipeline.hpp` into a stateful `class VisionPipeline` (no `static` globals) for thread-safe dual-camera CM5 execution, plus a `cm5/Makefile` with `-Wall -Wextra`.
- [ ] Add unit/integration tests for `cm5_vision_hub.py`, `live_api.py` error cases, `pi_calib_hub.py` YUV/system paths, and a GitHub Actions CI workflow running `pytest`, `ruff`, and a `g++` compile check for `cm5/rcj_vision_stream.cpp`.
- [ ] Update `.gitignore` (`cm5/pipeline.hpp`, `cm5/rcj_vision_stream`) and refresh `README.md` to match the current architecture (7 ToFs, Vision Lab, Dataset Studio, CM5 C++ streamer).
