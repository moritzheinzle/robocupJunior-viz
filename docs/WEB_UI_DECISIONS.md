# UI rework: user decisions (authoritative)

- Epic #10, branch `ui-rework` (repo /home/mo/prj/hub). Toolkit: **web UI** = React + Vite + TS frontend; the Python server runs the sim and streams frames over WebSocket. The old ImGui UI stays working until the web UI reaches parity, then gets deleted.
- Users: mainly the owner (power user, speed, keyboard), plus some teammates. Linux. Must work remotely/headless (open a browser on another machine).
- Design: "simple but powerful". **Monochrome**: dark and light theme, neutral greys only, no accent colour. Primary buttons = inverted (text colour as background). Colour is allowed only where it carries meaning: error red, plus data/domain colours (maze tile colours fixed by the rules, chart series, victim types). Inter + JetBrains Mono, radius 6, 4px grid, 1px borders.
- Sharpness matters: DPR-aware rendering, 4x MSAA, JPEG q92 4:4:4. Later: H.264 via WebCodecs for WAN.
- Known bug from the spike: the canvas sometimes goes black. Cause: a canvas resize clears it, and the server skips re-rendering when the scene is unchanged. The client must redraw the last frame on resize, and the server must force a frame on resize/connect/subscribe.
- IA (approved), 7 sections with keys 1–7:
  1. **Arena**: 3D/2D/Split, fisheye cams with detection overlay, drive, Scene/Lights/Lens, run an eval
  2. **Maze**: new 2D editor (paint tiles/walls/victims/checkpoints, validation against the 2027 rules), generator, import/export
  3. **Data**: victim studio (capture/variance) → generate datasets (Fast 2D / 3D PBR) → explore & clean (grid, filter, relabel, delete)
  4. **Train**: CNN training (live curves, confusion matrix) + ONNX tester (incl. perturbation pad)
  5. **Vision**: node graph (React Flow), presets, live preview on sources, C++ export; Evolve (CGP/NSGA-II) as a tool inside Vision
  6. **Runs**: NEW experiment history. Every eval / training / evolution / dataset-generation run is saved with config + metrics + artifacts, and runs can be compared side by side
  7. **Robot**: ONE CM5 connection (host etc. defined once), deploy center (ONNX + vision C++), stream + telemetry, checkerboard calibration, power controls
- Across all sections: jobs tray (every background job with progress/cancel), pipeline status (sim → data → train → eval → deploy), Ctrl+K palette with real commands, persisted settings, nothing blocking.
- Cut: the Live HTTP API panel (the backend can stay as a CLI flag). Keep: light theme, vision prototype tabs, CM5 power controls, perturbation pad.
- Wanted new features: guided pipeline flow, Runs history, better maze editor, live robot telemetry (real CM5 state/map/cams mirrored in the UI).
- Workflow: GitHub issues per chunk, feature branch(es), atomic Conventional Commits, PR to master. Sonnet agents implement; Opus plans and reviews.
