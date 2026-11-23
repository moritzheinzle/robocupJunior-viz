# Web parity audit (P2.1, issue #77)

Maps every user-facing control and command of the ImGui app (`ui/panels/*`, `ui/overlay.py`, `ui/command_palette.py`,
the keyboard and mouse handling in `main.py`) to its home in the web app. Baseline: `ui-rework` at 941b4d7 plus the
fixes in this branch.

**Status**

| status | meaning |
|---|---|
| `done` | same capability and form; the web code was read from the control to the API call (or the settings path) |
| `changed` | same capability, different form (the "web home" cell says how) |
| `gap` | missing, or the control exists but does not reach the backend. Each has a size estimate and a recommendation in [Open gaps](#open-gaps) |
| `cut` | removed on purpose. Only the Live HTTP API panel (owner decision) |

**How things were verified.** "read" = the web component, its handler and the API/settings call were read. "schema" = the
settings path resolves in the server schema (`web/src/lib/settingPaths.test.ts` checks every literal `path="..."` of all
controls, 80+ paths, so a control cannot silently render "unknown setting"). "e2e" = an existing Playwright spec drives it.
The ImGui node parameters were compared mechanically against the node registry (34 ops, 0 missing keys).

Owner decisions applied: only the Live API panel is cut; light theme, vision prototype tabs, CM5 power controls and the
perturbation pad are kept (all present, see Global, Vision, Robot, Train).

Line numbers: ImGui `path:line` are relative to `src/rcj_sim/ui/`; web `path:line` relative to `web/src/`.

**Counts** (rows of the tables below)

| section | done | changed | gap | cut | new (web only) |
|---|---|---|---|---|---|
| Global | 14 | 12 | 0 | 1 | 1 |
| 1 Arena | 33 | 6 | 5 | 1 | 2 |
| 2 Maze | 16 | 2 | 3 | 0 | 2 |
| 3 Data | 19 | 4 | 0 | 0 | 0 |
| 4 Train | 12 | 5 | 0 | 0 | 1 |
| 5 Vision | 22 | 3 | 1 | 0 | 0 |
| 6 Runs | n/a (new section) | | | | |
| 7 Robot | 11 | 3 | 1 | 0 | 0 |
| **total** | **127** | **35** | **10** | **2** (one panel, listed twice) | **6** |

## Global (top bar, status strip, palette, shortcuts)

| ImGui control | Source | Web home | Status | Verified |
|---|---|---|---|---|
| Studio switcher Arena / Perception / Hardware | overlay.py:63-77 | Rail with 7 sections, keys 1-7: `app/Rail.tsx:17`, `app/routes.tsx`, `app/appCommands.tsx:15` | changed (3 studios became 7 sections) | read |
| Perception stage pills Vision / Evolve / Victims / Dataset&CNN | overlay.py:127-141 | Vision `/vision` (Evolve toggle), Data `/data/studio`, Data+Train | changed | read |
| Hardware pills CM5 Stream / Calibration | overlay.py:144-155 | Robot tabs Overview / Calibrate: `features/robot/Robot.tsx:45` | changed | read |
| Hardware pill "Live API" | overlay.py:149, sim_panel.py:446 | none in the UI. Backend `core/live_api.py` kept; `rcj-sim-web --live-api` starts it (`server/live_api_service.py`) | cut (UI), backend done (G1) | read |
| Ctrl+K palette button | overlay.py:160 | Header button + `Mod+K`: `app/Header.tsx`, `app/Palette.tsx:8` | done | read, e2e `shell.test.tsx` |
| Theme toggle | overlay.py:169 | Rail button `app/Rail.tsx:44`, Settings dialog (Light/Dark/System), palette command | done | read |
| Reset layout | overlay.py:174 | palette "Reset panel layout" `app/appCommands.tsx:65` (clears pane sizes, shows both panels) | changed (panes are fixed splits, not free docking) | new unit test `ds/splitReset.test.ts` |
| FPS readout | overlay.py:179 | StatusBar frames/s received + ping: `app/StatusBar.tsx:13` | changed (client receive rate, not render FPS) | read |
| Status strip: nav state, map coverage, victims | overlay.py:221-228 | Arena status slot `features/arena/Arena.tsx:140` | changed (only shown in the Arena) | read |
| Status strip: BLINK countdown | overlay.py:229-233 | Arena inspector "Signal" line `features/arena/inspector/DriveTab.tsx:30` | changed | read |
| Status strip: "Background task running" / Exporting | overlay.py:234-238 | Jobs tray `features/jobs/JobsTray.tsx:55` (all long jobs, progress, cancel) | done | read, e2e |
| Status strip: maze name WxH, API port | overlay.py:241-247 | Maze name/size in Arena Scene tab `inspector/SceneTab.tsx:38`; API port cut | changed | read |
| Dockspace windows (drag, tab, resize) | overlay.py:262-330 | fixed layouts with resizable split panes (`ds/components/SplitPane.tsx`), panels toggle with `[` `]` | changed | read |
| Palette: switch studio (6 commands) | command_palette.py:55-60 | "Go to <Section>" x7: `app/appCommands.tsx:15`, plus Data/Train/Robot/Vision/Evolve "Go to ..." | done | read |
| Palette: Arena view 3D / 2D / Split | command_palette.py:61-63 | `arena.view.3d/2d/split` (switch to the Arena first): `features/arena/Arena.tsx:64` | done | new test `app/globalCommands.test.tsx` |
| Palette: toggle fisheye cams / eval drawer | command_palette.py:64-65 | `arena.cams`, `eval.toggle` | done | new test |
| Palette: toggle auto-explore, reset robot | command_palette.py:66-67 | `arena.auto`, `arena.reset` | done | new test |
| Palette: toggle victim stand & blink | command_palette.py:68 | `arena.blink.toggle` (new; patches `arena.signal.enable`) | done | new test |
| Palette: follow camera, center camera | command_palette.py:69-70 | `arena.follow`, `arena.center` | done | new test |
| Palette: capture random victim view (N) | command_palette.py:71 | `data.capture` `features/data/Data.tsx:30` (works from every section) | done | read, e2e `data.spec.ts` |
| Palette: dark/light | command_palette.py:72 | `theme.toggle` | done | read |
| Palette: reset workspace layout | command_palette.py:73 | `layout.reset` | changed | unit test |
| Palette: "Load Maze: <path>" per maze | command_palette.py:75-83 | `maze.open.<path>` per maze (new), `maze.open`, `maze.new`: `features/maze/commands.tsx:35` | done | new test (static ids); per-maze entries read |
| Palette: fuzzy filter, Up/Down, Enter, Esc, click outside | command_palette.py:117-185 | cmdk `ds/components/CommandPalette` via `app/Palette.tsx:8` | done | read, e2e |
| Space toggles auto-explore | main.py:343-346 | `arena.auto` hotkey, Arena section scope (`Space`): `Arena.tsx:64` | changed (only in the Arena, not while typing) | read |
| WASD / arrows drive | main.py:334-341 | `features/arena/Viewport3D.tsx:9` (viewport scope; keys released on blur) | changed (viewport hovered or focused) | read, e2e `arena.spec.ts` |
| Orbit (left drag), pan (right drag), wheel zoom | app_context.py:80-108, main.py:273 | `features/arena/useViewportInput.ts:9` -> WS `input.orbit/pan/zoom` -> `server/ws.py:182-186` | done (Shift-drag also pans) | read |
| Escape / `?` / `[` `]` / 1-7 | n/a | web-only extras: cheat sheet `app/HelpDialog.tsx`, panel toggles `app/uiStore.ts:9` | new | read |

## 1 Arena

| ImGui control | Source | Web home | Status | Verified |
|---|---|---|---|---|
| Pill: Auto / Driving | sim_panel.py:95 | header button `Arena.tsx:133` -> `ws input.auto` | done | read, e2e |
| Pill: Reset to spawn | sim_panel.py:99 | `Arena.tsx:130` -> `input.reset` | done | read, e2e |
| Pill: Blink (stand & blink enable) | sim_panel.py:104 | Drive tab "Stand & blink" `inspector/DriveTab.tsx:87` (`arena.signal.enable`), palette toggle | done | read, schema |
| Pill: Follow | sim_panel.py:111 | Drive tab "Follow camera" `DriveTab.tsx:73`, `F` hotkey | done | read, schema |
| Pill: Center camera | sim_panel.py:115 | Drive tab "Center" -> `POST /api/arena/camera/center`, palette | done | read |
| Pill: sim speed slider 1-20x | sim_panel.py:122 | header select `Arena.tsx:31` (1, 2, 3, 5, 10, 20, plus the current value) -> `arena.sim_speed` | changed (presets instead of a continuous slider) | read, schema |
| Replay Play/Pause + scrub | sim_panel.py:130-145 | `features/arena/ReplayBar.tsx:12` -> `/api/arena/replay/{play,pause,seek}`; palette "Play/pause recorded run" | done | read, e2e |
| View mode 3D / 2D / Split | overlay.py:110-122 | header Segmented `Arena.tsx:50`, `V`, `Alt+1..3` | done | read |
| Cams toggle | overlay.py:125 | header IconButton + `C` | done | read |
| Eval drawer toggle | overlay.py:129 | header IconButton + `E` | done | read |
| Drive: telemetry text (pose, ToF) | sim_panel.py:181-190 | ToF meters `DriveTab.tsx:12`; pose line `DriveTab.tsx` (`pose-line`) | done (G9) | read |
| Drive: stat row State / Coverage / Victims | sim_panel.py:200-210 | Status section `DriveTab.tsx:30` | done | read |
| Drive: ToF & nav rays | sim_panel.py:193 | `arena.show_debug_rays` `DriveTab.tsx:73` | done | read, schema, `server/arena_apply.py:26` |
| Drive: 3D SLAM map + Clear Map | sim_panel.py:195-198 | `arena.show_3d_map`, "Clear map" -> `/api/arena/robot/clear-map` | done | read |
| Drive: manual / auto speed | sim_panel.py:199-202 | `arena.drive.*` `DriveTab.tsx:68` | done | read, schema |
| Drive: Min Frames, Frame Window, Blink Duration | sim_panel.py:214-223 | `arena.signal.*` `DriveTab.tsx:87` | done | read, schema |
| Drive: advanced PID (Kp Ki Kd, ToF noise, steering bias, wobble, wall offset) | sim_panel.py:226-242 | `arena.pid.*` `DriveTab.tsx:99` | done | read, schema, `arena_apply.py:36` |
| Scene: maze preset combo + Load | sim_panel.py:249-255 | Maze section Open menu `features/maze/MazeActions.tsx:34` | changed | read, e2e |
| Scene: custom path + Import | sim_panel.py:257-262 | Open menu "Open a file by path" `MazeActions.tsx:13` (new) | done | read, e2e `maze.spec.ts` |
| Scene: wall / alu / floor material combos | sim_panel.py:266-281 | Scene tab `inspector/SceneTab.tsx:38` (`arena.scene.*`) | done | read, schema |
| Lights: add, remove, select, enable | sim_panel.py:291-310 | `inspector/LightsTab.tsx:24` -> `POST/DELETE /api/arena/lights` | done | read, e2e |
| Lights: fixtures, intensity, color temp, exposure | sim_panel.py:311-318 | LightsTab "Overhead lights" + "Scene light" | done | read, schema |
| Lights: left/right LED | sim_panel.py:322-325 | LightsTab `LightsTab.tsx:69` | done | read, schema |
| Lights: advanced (height, offsets, panel size, shadow, bounce, noise, LED falloff/cone) | sim_panel.py:330-347 | LightsTab "Advanced" | done | read, schema |
| Lens: FOV, barrel mask, k1-k4 | sim_panel.py:357-366 | LensTab `inspector/LensTab.tsx:30` (web ranges are wider: FOV 60-200) | done | read, schema |
| Lens: Reset defaults | sim_panel.py:368 | LensTab -> `/api/arena/lens/reset` | done | read, e2e |
| Lens: Calib JSON path, Load, Save | sim_panel.py:382-395 | LensTab "Calibration file" `LensTab.tsx:42` -> `/api/arena/lens/{load,save}` | done | read |
| Lens: board dir, cols, rows, square, "Calibrate from Checkerboards" (offline folder) | sim_panel.py:396-436 | Robot > Calibrate works on frames captured from the CM5 only | done (G5): Robot > Calibrate > From folder (#84) | read |
| Lens: CM5 live checkerboard calib (detect, capture, force, clear, auto, calibrate & apply) | robot_imgui.py:179-205 | Robot > Calibrate `features/robot/Calibrate.tsx:85` | done | read, e2e `robot.spec.ts` |
| Edit tab (embedded maze editor) | sim_panel.py:440 | Maze section | changed | read |
| API tab | sim_panel.py:446-473 | none | cut (UI) | see Global |
| 3D viewport + fisheye windows (left/right + detection output) | sim_panel.py:485-541 | `Viewport3D.tsx`, `CamStrip.tsx:29` (detections as an overlay on the camera, toggle) | changed | read |
| 2D canvas in Arena: live map, mapped victims, robot dot, layer select, Reset View, zoom, pan | maze_2d_view.py:128-240 | `features/arena/map/MapView.tsx:16` (read-only map with SLAM overlay, floors, fit) | changed | read |
| 2D canvas in Arena: edit tiles/walls with live 2D->3D sync | maze_2d_view.py:382-474, maze_panel.py:34-39 | Maze section edits, explicit "Apply to 3D" | changed, opt-in "Auto-apply to 3D" switch (G4 done) | read |
| Eval: Max Time, Speed | eval_panel.py:39-40 | `arena/eval/EvalDrawer.tsx:34` (Time, m/s; default 120 s as in ImGui) | done | read, e2e `eval.spec.ts` |
| Eval: Cam rate | n/a | Hz field (web only) | new | read |
| Eval: Run / Stop + progress | eval_panel.py:42-51 | `EvalDrawer.tsx:34` -> `POST /api/eval`, job cancel | done | read, e2e |
| Eval: "+ File", pipeline file combos | eval_panel.py:55-64 | file combos `file:<path>` restricted to allowed roots | done (#83) | read, e2e `eval-map.spec.ts` |
| Eval: "+ Active Vision" combo | eval_panel.py:65-75 | none (#36) | done (#83) | read, e2e `eval-map.spec.ts` |
| Eval: All / None, per-combo checkboxes | eval_panel.py:77-87 | `EvalDrawer.tsx:51-65` | done | read, e2e |
| Eval: results table (F1, TP/FP/FN, Map %, Vis ms, Speed) + select | eval_panel.py:99-119 | `EvalDrawer.tsx:23` sortable table, selectable | done | read, e2e |
| Eval: live map while running, final map, tile GT vs ToF walls | eval_panel.py:125-159 | Map tab in the eval drawer: live (throttled) and final map from the run artifact, tile GT vs ToF walls | done (#83) | read, e2e `eval-map.spec.ts` |
| Eval: victim table (Expected / Detected / Status) | eval_panel.py:172-192 | `EvalDrawer.tsx:108` | done | read, e2e |
| Eval: Load replay in 3D | eval_panel.py:169 | `EvalDrawer.tsx:120` -> `/api/arena/replay/from-run` | done | read, e2e |
| Eval: Jump to 3D pose | eval_panel.py:199 | `EvalDrawer.tsx:148` -> `/api/arena/robot/pose` | done | read, e2e |
| Eval: snapshot + annotated images | eval_panel.py:203-209 | `EvalDrawer.tsx:97` thumbs, click to enlarge | done | read |
| Eval: history of runs | n/a | run select + Runs section (web only) | new | read |

## 2 Maze

| ImGui control | Source | Web home | Status | Verified |
|---|---|---|---|---|
| Tool combo: Inspect, Toggle Wall, Paint Tile, Place/Remove Victim, Set Start | maze_panel.py:23, state.py:41 | tool bar `maze/Toolbar.tsx:8` (Select, Walls, Paint, Victims, Start + Checkpoint, Ramp, Feature, Erase) with hotkeys | done | read, e2e `maze.spec.ts`, `tools.test.ts` |
| Surface combo | maze_panel.py:25-28 | `maze/ToolOptions.tsx` swatches (white, silver, blue, red, black), `Alt+1..5` | done | read |
| Victim preset combo (happy, sad, cog harmed/stable/fake/custom) | maze_panel.py:30-33 | `ToolOptions.tsx` Segmented Happy/Sad/Neutral/Cognitive/Fake | done | read |
| Custom cognitive rings (count, per ring colour, sum -> state) | maze_panel.py:34-43 | `ToolOptions.tsx:62` RingEditor | done | read, e2e |
| Live 2D->3D Sync checkbox | maze_panel.py:46 | explicit "Apply to 3D" `MazeActions.tsx` (`Mod+Enter`) with a dirty dot | done (G4): opt-in "Auto-apply to 3D" switch in the Maze status bar, off by default, debounced 1.5 s, valid mazes only (`gridActions.ts`) | read |
| Apply 2D Edits to 3D | maze_panel.py:47-49 | "Apply to 3D" button | done | read, e2e |
| Left-click wall to add / right-click remove | maze_panel.py:42, maze_2d_view.py:407-430 | wall tool, right-click removes (`ToolOptions.tsx` hints) | done | read |
| Canvas: wheel zoom, middle-drag pan, Reset View, floor select | maze_2d_view.py:128-153, 217-221 | `maze/MazeCanvas.tsx:171`, `0` fit, floor bar `Maze.tsx:45` (add/remove floor too) | done | read |
| Generator: grid, tile, wall H/T, ceiling | maze_panel.py:61-66 | `maze/generatorFields.ts:16` (ranges from the schema) | done | read, e2e |
| Generator: loop ratio, straightness, room openness, void cutouts | maze_panel.py:68-71 | same | done | read |
| Generator: 2nd layer, stairs, speed bump, upper W/H/elevation/X/Y, ramp tiles | maze_panel.py:72-81 | same ("Second floor") | done | read |
| Generator: silver, blue, black, hazard, debris, speed bumps, obstacles | maze_panel.py:84-90 | same | done | read |
| Generator: seed + Rand | maze_panel.py:92-95 | `GeneratorDialog.tsx:39` seed + dice | done | read, e2e |
| Generator: "Generate & Load in 3D" | maze_panel.py:96-100 | dialog "Generate & load" (also "Generate preview", "Open in editor") | done | read, e2e |
| Victims tab: smiley / cognitive / decoy counts | maze_panel.py:108-115 | generator "Victims" tab | done | read |
| Victims tab: multi-victim walls, diameters, stroke, protrusion, rotation, wall pos ranges, colour variance | maze_panel.py:117-127 | same | done | read |
| Export: path + Save .rcjmaze.json | maze_panel.py:133-137 | Save menu / "Save as..." (2027.1 or legacy v1) `MazeActions.tsx:106`, `Mod+S` | done | read, e2e |
| Export: status text | maze_panel.py:139 | toasts + issues panel | changed | read |
| Tile tooltips (mapped victim, victim details) | maze_2d_view.py:331-362 | issue list, inspector panel `maze/InspectorPanel.tsx` | changed | read |
| Rules validation | n/a (CLI only) | live validation + issue list (web only) | new | read |
| Undo/redo, select/paint box, ramps, obstacles, features | n/a | web only | new | read |
| Grid resize, editable stairs | n/a | not in either app (#36) | done (G7): `GridResize` and `RampProps` in `InspectorPanel.tsx`, `resize.ts`; stairs load as ramps, so they are edited as ramps | read, e2e `maze-resize.spec.ts` |
| Checkpoint marker separate from silver | n/a | #36 | gap (G8) | n/a |

## 3 Data

| ImGui control | Source | Web home | Status | Verified |
|---|---|---|---|---|
| Capture random victim view (button, `N`) | victim_panel.py:104-113 | Studio Capture + `N` `features/data/Studio.tsx:119`; also palette | done | read, e2e `data.spec.ts` |
| Category + Target combos | victim_panel.py:147-153 | `data/StudioInspector.tsx:15` category chips with counts, target select | done | read, schema |
| Vary Image, 3-Tile Studio, Classes | victim_panel.py:156-168 | same card (`data.studio.*`) | done | read, schema |
| Presets: select, Load, Del, name, Save | victim_panel.py:178-205 | `StudioInspector.tsx:122` `data/presets.tsx:38` | done | read, e2e |
| Pose variance (dist min/max, angle) | victim_panel.py:221-225 | `StudioInspector.tsx:79` | done | read, schema |
| Lighting variance (10 fields) | victim_panel.py:239-258 | `StudioInspector.tsx:89` | done | read, schema |
| Noise variance (9 fields) | victim_panel.py:272-289 | `StudioInspector.tsx:106` | done | read, schema |
| Smiley variance (enable, colour mode, stroke, rotation, eye shape) | victim_panel.py:303-319 | `StudioInspector.tsx:61` SmileyStyle | done | read, schema |
| "Open Dataset Generator" | victim_panel.py:321 | Generate tab | changed | read |
| Victim 3D render window | victim_panel.py (window) | Studio stage with bbox overlay, chips, filmstrip | done | read |
| Generate: presets Apply / Save / Load / Browse | dataset_gen_ui.py:80-136 | `data/presets.tsx:75` PresetBar (server-side presets, built-ins; no file browser) | changed | read, e2e |
| Generate: pipeline mode (Fast 2D / 3D PBR) | dataset_gen_ui.py:157 | Segmented in `Generate.tsx:82` | done | read |
| Generate: output dir, append, classes, group fakes, size, format, samples, seed | dataset_gen_ui.py:163-197 | "Output" card (dataset select or new name under `datasets/`) | done | read, schema |
| Generate: smiley style, perspective, white outside, fake white ratio, rim pad | dataset_gen_ui.py:212-262 | "Style" card | done | read, schema |
| Generate: camera realism (noise, blur, JPEG, gain) | dataset_gen_ui.py:276-322 | "Camera realism" card | done | read, schema |
| Generate: 3D options (studio, vary, ROI mode, save FP, ROI script, wall fakes, curriculum) | dataset_gen_ui.py:342-380 | "3D PBR & ROI" card (victims, ROI mode, ROI script, difficulty) | done | read, schema |
| Generate: "Active Vision Tab" ROI script (#98) | dataset_gen_ui.py | 3D uses a snapshot of the active tab (hash, tab id and name in the run `config.roi_source`, 422 at submit if empty or without Output); the select shows the tab and links to Vision. Fast 2D and the Victim Studio capture never evaluate a ROI graph, so they have nothing to follow | done | schema, `test_dataset_active_tab.py` |
| Generate: Run / Cancel + progress | dataset_gen_ui.py:382-388 | `Generate.tsx:204` summary -> `POST /api/data/generate`, job cancel | done | read, e2e |
| Explore: dataset dir, Load, Browse | dataset_panel.py:384-392 | dataset select `explore/Toolbar.tsx:25` | changed | read |
| Explore: class filter | dataset_panel.py:417 | class chips + search | done | read, e2e `explore.spec.ts` |
| Explore: prev/next page, thumbnail grid | dataset_panel.py:441-500 | virtualized grid `explore/Grid.tsx:52`, S/M/L sizes | done | read |
| Explore: eval filter (all/misclassified/low conf/correct) on the grid | dataset_panel.py:426 | Train > Tester error list with filters `train/TesterEval.tsx` | changed | read |
| Explore: relabel, delete sample | dataset_panel.py:506-515 | `explore/Inspector.tsx:143`, multi-select bulk relabel (digits) and delete with confirm | done | read, e2e |
| Explore: class distribution | dataset_panel.py:522 | inspector bars (clickable filters) | done | read |

## 4 Train

| ImGui control | Source | Web home | Status | Verified |
|---|---|---|---|---|
| Preset file: save, load, browse | cnn_panel.py:136-180 | `train/TrainForm.tsx:61` PresetBar | changed (named presets, no file browser) | read, e2e `train.spec.ts` |
| Dataset dir + Browse | cnn_panel.py:203-205 | Dataset select (`train.dataset`) | changed | read |
| Out ONNX + Browse, Auto-Name | cnn_panel.py:215-226 | "Output" card (`train.auto_name`, `train.out_onnx`) | done | read, schema |
| Load in Tester | cnn_panel.py:231 | Tester model select lists models incl. the new run | changed | read |
| Input size, architecture, preprocess | cnn_panel.py:235-237 | "Data"/"Model" cards | done | read, schema |
| Epochs, batch, LR, class weights, early stop | cnn_panel.py:238-243 | "Optimisation" card | done | read, schema |
| Augmentations, real-cam aug | cnn_panel.py:245-247 | "Augmentation" card | done | read, schema |
| Train & Export ONNX / Cancel / progress | cnn_panel.py:250-260 | `train/Train.tsx:57` -> `POST /api/train`, cancel, live curves | done | read, e2e |
| Deploy .onnx to CM5 (host, dir) | cnn_panel.py:276-278 | Robot > Deploy model target `robot/Deploy.tsx:235` | changed | read, e2e `robot.spec.ts` |
| Confusion matrix | cnn_panel.py:333 | `train/ConfusionMatrix.tsx:19` + per-class table | done | read, e2e |
| Training graphs and metrics | cnn_panel.py (graphs panel) | `train/Chart.tsx` loss/accuracy | done | read |
| Tester: ONNX path, Load, Use Trained, Browse | cnn_panel.py:367-377 | model select `train/Tester.tsx` | changed | read |
| Tester: conf threshold | cnn_panel.py:393 | "Confidence" `TesterEval.tsx:184` | done | read |
| Tester: pick random sample | cnn_panel.py:399 | "Random" (`R`) `Tester.tsx` | done | read, e2e |
| Tester: perturbation pad (noise, brightness, rotation, blur, h-flip, reset) | cnn_panel.py:450-459 | `Tester.tsx:219` (kept, as decided) | done | read, e2e |
| Tester: probability bars | cnn_panel.py:445 | `Tester.tsx` probs list | done | read |
| Tester: upload image | n/a | `Tester.tsx:175` (web only) | new | read |
| Dataset eval and error list | cnn_panel.py:469-514 | `TesterEval.tsx:184` batch evaluation, error list, filters | done | read, e2e |

## 5 Vision (including Evolve)

| ImGui control | Source | Web home | Status | Verified |
|---|---|---|---|---|
| Prototype tabs: switch, close, + Tab, Clone | vision_ui.py:580-600 | `vision/TabsBar.tsx:22` (rename too; `Shift+N`), palette "Duplicate tab" | done | read, e2e `vision.spec.ts` |
| Source combo (victim view, live dual, left, right, CM5 left, external right, external dual) | vision_ui.py:28-36, 446 | Source select `vision/Toolbar.tsx:46`: Sim left/right/dual, Studio capture, Dataset sample, CM5 camera (raw left, Calibration server) and CM5 vision streamer frame, External left/right/dual (Live API); state, reason and next step under the preview | done (#81) | read, e2e `vision-sources.spec.ts` |
| "Next Victim (N)" | vision_ui.py:454 | `Toolbar.tsx:23` + `N` (new) | done | read, e2e |
| Show Raw (dual) | vision_ui.py:458 | Previews "Both" `vision/Previews.tsx:50` | changed | read |
| Inspect Node toggle | vision_ui.py:469 | `I` command, "inspected node" preview | done | read, e2e |
| Detection badge / status | vision_ui.py:480-500 | Previews stats (ms, ROIs, label, confidence) | done | read |
| Add Node popup (by category) + canvas context menu | vision_ui.py:410, 610, 904 | `AddNodeDialog.tsx`, `A`, palette "Add node: <name>" per node | done | read, e2e |
| Built-in preset combo | vision_ui.py:618 | Presets dialog `vision/PresetsDialog.tsx:24` | done | read, e2e |
| Fit | vision_ui.py:631 | `F` / Fit button | done | read |
| Save JSON / Load JSON / Browse | vision_ui.py:638-688 | Presets dialog (saved pipelines list, save with overwrite confirm) | done | read, e2e |
| Export C++ | vision_ui.py:691 | `Toolbar.tsx` "C++" download | done | read, e2e |
| Deploy CM5 | vision_ui.py:702 | Robot > Deploy "Vision pipeline" + tab select `robot/Deploy.tsx:235` | changed | read, e2e |
| Node params (34 ops) | vision_ui.py:182-327 | schema-driven `vision/Inspector.tsx:39` | done | read; mechanical check: 0 missing keys |
| Node: bypass B, delete X | vision_ui.py:784-791 | `B`, Delete, palette | done | read, e2e |
| Pins, drag links, reject invalid link | vision_ui.py:803-885 | `vision/Canvas.tsx:133` (React Flow, `isValidConnection`) | done | read, e2e |
| Delete link / "Disconnect Link" context menu | vision_ui.py:910-918 | select edge + Delete (no context menu) | changed | read |
| Evolve: benchmark mode, sim time, samples, holdout, Build | evolve_panel.py:304-331 | `vision/evolve/Setup.tsx:57` | done | read, e2e `evolve.spec.ts` |
| Evolve: optimizer, target mode | evolve_panel.py:351-353 | `Setup.tsx:114` | done | read |
| Evolve: Start, Pause/Resume, Stop, Mutation burst, progress | evolve_panel.py:359-407 | `evolve/Monitor.tsx:34` (+ hard cancel) | done | read, e2e |
| Evolve: population, generations, nodes, mutation, elitism, workers, latency/complexity weights, seed from active | evolve_panel.py:427-459 | `Setup.tsx:114-170` | done | read |
| Evolve: Load into Vision Graph | evolve_panel.py:667 | `evolve/ActionsPanel.tsx:207` new tab / replace tab | done | read, e2e |
| Evolve: Export C++ (CM5) | evolve_panel.py:670 | `ActionsPanel.tsx` "C++" | done | read |
| Evolve: Save Preset JSON | evolve_panel.py:673 | `ActionsPanel.tsx` "Save" | done | read |
| Evolve: preview Prev / Next sample | evolve_panel.py:681-685 | `PreviewPanel.tsx` `,` `.` | done | read |
| Evolve: Pareto plot select, Reset to Champion | evolve_panel.py:556, 701 | `evolve/Scatter.tsx:32`, `Candidates.tsx:36`, `G` | done | read, e2e |
| Evolve: telemetry plots | evolve_panel.py:839-844 | `Monitor.tsx` fitness + F1/IoU charts | done | read |
| `N` captures victim view (Vision) | vision_ui.py:433 | see "Next Victim" | done | read |

## 6 Runs

No ImGui counterpart: this section is new (history, compare, artifacts, lineage, pipeline chips). Nothing to map.

## 7 Robot

| ImGui control | Source | Web home | Status | Verified |
|---|---|---|---|---|
| Vision streamer: host, port, remote dir | robot_imgui.py:70-72 | `robot/ConnectionCard.tsx:57` (one host for all; ports, dirs) | changed | read, e2e `robot.spec.ts` |
| Deploy & Compile Vision Graph | robot_imgui.py:77 | Deploy tab `robot/Deploy.tsx:235` -> `POST /api/robot/deploy` (steps, log, cancel) | done | read, e2e (fake robot) |
| Start / Stop streamer, Refresh process & log | robot_imgui.py:83-93 | `robot/StreamerCard.tsx:59` -> `/api/robot/streamer/{start,stop,refresh}` | done | read, e2e |
| Stream mode (json/image/both), cam index, resolution, FPS, V4L2 | robot_imgui.py:99-105 | StreamerCard (`/streamer/mode`, `robot.streamer.*`) | done | read, schema |
| Connect / Disconnect telemetry | robot_imgui.py:109-112 | link buttons `ConnectionCard.tsx` (`/api/robot/link/*`) | done | read, e2e |
| Status badges, FPS, infer ms, seq, victim, CNN, cognitive | robot_imgui.py:114-130 | telemetry list + vision stage tag | done | read |
| Live feed, last result JSON, remote log | robot_imgui.py:133-165 | `robot/StreamerCard.tsx` stage + log | changed (raw JSON is not shown) | read |
| Calibration server: host, port, Deploy & Start, Connect/Disconnect | robot_imgui.py:216-233 | Deploy "Calibration server" + link buttons | done | read, e2e |
| Push settings; camera, resolution, FPS, format, detect, overlay | robot_imgui.py:237-260 | Calibrate "Settings" `Calibrate.tsx` (auto push on change while connected, `robot_calib.py:209`) | changed | read |
| Capture, Auto-capture + interval, Force, Clear, count | robot_imgui.py:186-196 | `Calibrate.tsx:85` (`/api/robot/calib/{capture,clear}`) | done | read, e2e |
| Calibrate & Apply | robot_imgui.py:199 | `Calibrate.tsx` run + apply dialog -> `arena.lens` | done | read, e2e |
| CPU temp, load, RAM, FPS | robot_imgui.py:268-283 | telemetry on `ConnectionCard.tsx` | done | read, e2e |
| Restart stream | robot_imgui.py:289 | Power card `robot/Power.tsx:133` | done | read, e2e |
| Reboot / Shutdown with confirm | robot_imgui.py:294-309 | Power dialog with confirm token (kept as decided) | done | read, e2e |
| "CM5 Cam Left" as a Vision source | robot_imgui.py:314 | Vision source "CM5 camera (left, raw)" from the Calibration server link; needs Connect in Robot | done (#81) | read, e2e |

## Open gaps

Most important first. Size: S < 60 lines, M < 250, L more.

| id | gap | size | recommendation |
|---|---|---|---|
| G1 | ~~Live HTTP API is not reachable with the web server.~~ **Done (#79).** `rcj-sim-web --live-api [--live-api-port 8765]` serves `/api/health` and `/api/run/{pose,tiles,cam/*}` on 127.0.0.1 (off by default, no host option). Handlers only write `LiveRunState`; the engine thread applies the external pose in `step_sim`. A port conflict is logged and the web server keeps running. External cam frames are stored and served on `/api/health` but are not yet a Vision source (see G2). | done | none |
| G2 | ~~Vision sources: CM5, external API cams and Live dual cams.~~ **Done (#81).** `cm5` is the ImGui "CM5 Cam Left" (raw frame of the Calibration server, `calib` endpoint), `cm5.stream` the annotated frame of the Vision streamer. `external.left/right/dual` read `LiveRunState` (only with `--live-api`), `sim.dual` is the ImGui "Live Dual Cams". Dual sources run the graph per camera and show left \| right. Choosing a source never connects the robot or starts the Live API; a source that is not live (unavailable or no frame for 3 s) says why and what to do, is veiled in the preview and is not evaluated. | done | none |
| G3 | ~~Eval has no live/final SLAM map with ground-truth vs ToF walls per tile.~~ **Done (#83).** | done | none |
| G4 (done, #87) | No auto-apply of 2D edits to 3D (ImGui default: live sync on). | S | Debounced "Auto-apply" switch in the Maze status bar calling `applyToArena`. Needs an owner decision: each apply rebuilds the scene |
| G5 | **Done (#84).** Offline fisheye calibration from a folder of checkerboard images (Lens tab). | M | Job calling `calibrate_fisheye_from_checkerboards`, button in Calibrate tab. Recommend skipping unless the folder workflow is still used |
| G6 | ~~Eval: add a pipeline file or the active Vision tab as a combo (#36, also its "active vision graph" combo item).~~ **Done (#83).** | done | none |
| G7 (done, #87) | Maze editor: grid resize and editable stairs (#36). | L | Own issue |
| G8 | Maze: checkpoint is only the silver surface, no separate marker (#36). | M | Revisit with the rules; asset format change |
| G9 | ~~Arena Drive tab does not show the numeric pose / yaw line.~~ **Done (#86).** | done | none |
| G10 | ~~Shipped assets `sample_maze.json` and `practice-2027.rcjmaze.json` fail validation (#36).~~ **Done (#86).** Minimal edits, `tests/test_shipped_mazes.py` keeps both valid. | done | none |
| G11 | ~~Web bundle is 1.39 MB (#36): `openapi.json` imported whole, no code splitting.~~ **Done (#86).** Screens are lazy chunks, `settingsSchema.json` replaces the whole spec (initial JS 1414 kB to 449 kB). | done | none |
| G12 | ~~Eval form values live in localStorage, not a settings section (#36).~~ **Done (#83).** | done | none |
