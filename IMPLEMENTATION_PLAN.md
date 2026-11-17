# RoboCupJunior Rescue Maze 2027 — Simulation & Computer Vision Pipeline

## 1. Overview & Target Hardware
This repository houses the simulation, synthetic data generation, and computer vision development pipeline for a **RoboCupJunior Rescue Maze 2027** autonomous robot.

- **Target Compute:** Raspberry Pi Compute Module 5 (CM5, 8 GB RAM)
- **Sensors:** Dual side-mounted 160° FOV fisheye cameras (calibrated via OpenCV Kannala-Brandt checkerboard intrinsics/extrinsics) + onboard side-mounted LED illumination
- **2027 Victim Categories:**
  1. **Smiley Victims** (Happy, Sad, Neutral, plus negative/background crops) with wide visual variation (stroke color, stroke width, background color, eye shape, scale, rotation, perspective).
  2. **Cognitive Target Victims** (5 concentric color-coded rings whose values sum to determine victim health status).
- **Planned Vision Pipelines:**
  - **Smiley Pipeline:** Fisheye ROI extraction → contrast normalization (CLAHE) → resize & normalize to `32×32` grayscale tensor → lightweight CNN classifier (`Happy` / `Sad` / `Neutral` / `None`), exported to ONNX/TFLite for CM5 inference.
  - **Cognitive Target Pipeline:** Classical OpenCV contour/color-ring segmentation and radial value summation.

---

## 2. Tech Stack Architecture
- **Real-Time 3D Viewer & Live Sim (Milestones 1 & 4):** Python (`uv`) + **ModernGL** + **GLFW** + **ImGui (`imgui-bundle`)**
  - Native Linux desktop application (60 FPS, zero browser overhead).
  - Custom GLSL Physically Based Rendering (PBR) with PCF soft shadow mapping, dual lighting (arena overhead + robot-mounted LEDs), and dual offscreen cubemap-to-Kannala-Brandt fisheye shaders.
  - Direct zero-copy / FBO NumPy readback for seamless OpenCV and PyTorch/ONNX integration.
- **High-Quality Synthetic Dataset Renderer (Milestone 3):** **Dual-Backend**
  - **Blender 5.x Cycles (Raytracing)** consuming the exact same canonical Maze JSON schema for photorealistic global illumination, physically accurate soft shadows, specular glare on printed victim cards, and raytraced fisheye/panoramic lens distortion.
  - **ModernGL Headless Renderer** for ultra-fast, high-volume domain-randomized batch capture.
- **2D Maze Editor & Fog-of-War API (Milestone 2):** Python desktop/Qt or ImGui + FastAPI/WebSocket server sharing the canonical Maze JSON schema.

---

## 3. Canonical Maze Data Schema (JSON)
All milestones (3D Viewer, 2D Editor, Blender Cycles Dataset Generator, and Live Vision Loop) read and write a single canonical JSON format.

```json
{
  "schema_version": "1.0",
  "name": "RCJ 2027 Sample Arena",
  "settings": {
    "tile_size_m": 0.30,
    "wall_height_m": 0.15,
    "wall_thickness_m": 0.012,
    "ramp_elevation_m": 0.08
  },
  "grid": {
    "cols": 6,
    "rows": 6
  },
  "tiles": [
    {
      "col": 0,
      "row": 0,
      "floor": "white",
      "elevation_level": 0,
      "ramp_direction": null,
      "walls": { "north": true, "east": false, "south": true, "west": true }
    }
  ],
  "victims": [
    {
      "id": "v_smiley_1",
      "col": 1,
      "row": 0,
      "wall_side": "north",
      "type": "smiley",
      "subtype": "happy",
      "offset_xy": [0.0, 0.0],
      "rotation_deg": 0.0,
      "scale": 1.0,
      "style": {
        "stroke_color": "#111111",
        "stroke_width": 3.5,
        "bg_color": "#f5f5f5",
        "eye_shape": "circle"
      }
    },
    {
      "id": "v_cog_1",
      "col": 2,
      "row": 1,
      "wall_side": "east",
      "type": "cognitive",
      "subtype": "target_5ring",
      "offset_xy": [0.02, 0.0],
      "rotation_deg": 0.0,
      "scale": 1.0,
      "rings": ["#d32f2f", "#fbc02d", "#388e3c", "#1976d2", "#212121"]
    }
  ],
  "spawn": {
    "col": 0,
    "row": 0,
    "heading_deg": 0.0
  }
}
```

### Schema Field Reference
| Field | Values / Units | Notes |
|---|---|---|
| `settings.tile_size_m` | `0.30` (or `0.28`) | Configurable per maze (1 world unit = 1 meter) |
| `settings.wall_height_m` | `0.15` | Standard 15 cm MDF/plywood wall height |
| `settings.wall_thickness_m` | `0.012` | 1.2 cm wall thickness |
| `tiles[].floor` | `"white"` \| `"black"` \| `"silver"` \| `"blue"` \| `"ramp"` | Standard RCJ Rescue Maze tile types |
| `tiles[].ramp_direction` | `"north"` \| `"east"` \| `"south"` \| `"west"` \| `null` | Direction of upward slope when `floor == "ramp"` |
| `tiles[].walls` | `{north, east, south, west}: bool` | Wall presence on each tile edge |
| `victims[].type` | `"smiley"` \| `"cognitive"` | 2027 victim classes |
| `victims[].subtype` | `"happy"` \| `"sad"` \| `"neutral"` \| `"target_5ring"` | Class label for dataset export |
| `victims[].style` | `{stroke_color, stroke_width, bg_color, eye_shape}` | Procedural variation parameters for Smiley victims |
| `victims[].rings` | `[hex0, hex1, hex2, hex3, hex4]` | Outer-to-inner ring colors for Cognitive Targets |

---

## 4. Roadmap & Milestones

### Milestone 1 (Current): Realistic 3D Maze Viewer & Fisheye Camera Sim
- **PBR Materials & Shadows:** Procedural wood/MDF albedo, roughness, and normal maps for 15 cm walls; matte white/silver/blue/black floor tiles with subtle tile seams; real-time PCF soft shadow mapping.
- **Dual Lighting:**
  - Arena overhead directional/ambient light with adjustable intensity and color temperature (Kelvin).
  - Robot-mounted left/right spot/point LEDs attached to the chassis with adjustable brightness and falloff to simulate glare on printed victims.
- **Virtual Robot & Dual 160° Fisheye Rig:**
  - Compact `16×16×10 cm` chassis with left/right cameras mounted at `±7.5 cm`, `7 cm` height.
  - Real-time Cubemap → OpenCV **Kannala-Brandt** fisheye GLSL shader (`k1, k2, k3, k4`, `FOV`, `fx/fy/cx/cy` calibration JSON support).
  - Live ImGui Picture-in-Picture (PiP) HUD showing Left & Right Fisheye feeds alongside the 3rd-person orbit camera.
- **Navigation:** Smooth `WASD` / Arrow manual driving with wall collision detection + toggleable **Auto-Explore Demo** mode.

### Milestone 2: 2D Maze Editor, Inspector & Step-by-Step Exploration API
- Interactive 2D top-down grid builder to place/remove walls, assign floor types (checkpoint, black hole, hazard, ramp), and place/edit Smiley & Cognitive victims with live property inspection.
- Direct import/export of the canonical Maze JSON schema.
- **Fog-of-War Exploration API (REST + WebSocket):**
  - Step-by-step tile uncovering (`step()`, `sense()`, `get_visible_maze()`) so mapping and exploration algorithms (BFS/DFS/Tremaux/frontier) can be tested without ground-truth leakage.

### Milestone 3: Synthetic Dataset Generation Pipeline (Smiley CNN)
- **Dual-Backend Headless Capture:**
  - **Blender Cycles Raytracing Backend:** Reads canonical Maze JSON, generates procedural PBR wood/paper materials, places domain-randomized Smiley victims (varying `stroke_color`, `stroke_width`, `bg_color`, `eye_shape`, scale, rotation, position), randomizes overhead/LED lighting and camera poses, and renders raytraced fisheye frames.
  - **ModernGL Batch Backend:** High-throughput OpenGL headless capture for rapid augmentation sweeps.
- **Exact Preprocessing Parity:**
  - Fisheye ROI extraction → OpenCV CLAHE contrast normalization → `32×32` grayscale tensor normalization (`[0, 1]` / z-score) → exported as labeled `.npz` / PyTorch `Dataset` + metadata manifest ready for CNN training and ONNX export.

### Milestone 4: Live Vision Algorithm Integration
- Hook the **Smiley `32×32` CNN (ONNX Runtime)** and **Cognitive Target OpenCV radial ring detector** directly into the simulated Left & Right fisheye FBO streams.
- Render live bounding boxes, ROI crops, predicted class/confidence, and Cognitive Target ring-sum readouts in the ImGui HUD for closed-loop validation before deploying to the CM5.
