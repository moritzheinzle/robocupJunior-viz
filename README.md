# RCJ Rescue Maze 2027 — 3D Simulator & Dual-Fisheye Plattform

Eine native Linux-3D-Simulationsplattform (**Python + ModernGL + GLFW + ImGui**) für das **RoboCupJunior Rescue Maze 2027** Regelwerk. Entwickelt zur realitätsnahen Simulation der Dual-160°-Fisheye-Kameras eines Raspberry Pi CM5 Roboters, der Beleuchtungs- und Materialphysik sowie autonomer ToF/PID-Navigation.

---

## 1. Projektstruktur

```text
/home/mo/prj/hub/
├── IMPLEMENTATION_PLAN.md          # Mehrstufen-Roadmap (Milestones 1–4)
├── RCJMAZE_2027_SPEC.md            # Dokumentation & Verbesserungen zum RCJMaze 2027.1 Standard
├── README.md                       # Plattform-Dokumentation (aktueller Stand)
├── pyproject.toml                  # Python-Projekt & Abhängigkeiten (uv)
├── assets/
│   ├── sample_maze.json            # 6x6 Beispiel-Labyrinth (v1.0 Schema)
│   ├── practice-2027.rcjmaze.json  # Offizielles 2027.1 Referenz-Labyrinth (2 Ebenen, Rampe, Hazard Zone)
│   ├── models/
│   │   ├── PROFILE_20_20.STEP      # CAD-Modell der 20x20 mm Alu-Extrusionsprofile
│   │   └── aluminium_profile_2020.glb
│   └── textures/
│       ├── plywood/                # 4K Plywood PBR (JPG Diffuse + EXR NormalGL & Roughness)
│       ├── aluminium/              # 4K Aluminium 1 (Brushed Diffuse, AO, Normal, Specular)
│       └── aluminium2/             # 4K Aluminium 2 (Metal009 Color, NormalGL, Roughness)
└── src/rcj_sim/
    ├── main.py                     # GLFW/ModernGL/ImGui Hauptschleife, Orbit-Kamera & Szenenaufbau
    ├── maze_schema.py              # Loader für v1.0 JSON & RCJMaze 2027.1 (.rcjmaze.json / .rcjmaze)
    ├── mesh_builder.py             # Boden, Rampen, 2cm-Wände, STEP-2020-Profile, Opferkarten, Roboter
    ├── textures.py                 # 4K-Texture-Loader, prozedurale PBR-Materialien & 2027-Opfer-Generatoren
    ├── pbr_renderer.py             # Cook-Torrance PBR, 2048px Poisson-Schatten, LED-Schatten, Overhead-Diffuser
    ├── fisheye_rig.py              # Dual Cubemap-FBOs + 4:3 Kannala-Brandt 160°-Fisheye-Shader
    ├── robot_controller.py         # Kinematik, Wand-Kollision, 5x ToF-Raycasting, PID + 90°/180°-Turn-Logik
    ├── ui_overlay.py               # ImGui-HUD: 4:3 Kamera-PiPs, Material-, Licht-, Linsen- & PID-Steuerung
    └── math3d.py                   # NumPy 3D-Matrizen & Kelvin-zu-RGB
```

---

## 2. Installation & Start

Voraussetzungen: Linux mit OpenGL 3.3 Core Support und `uv`.

```bash
# Abhängigkeiten in .venv installieren
uv sync

# Simulator mit Standard-Labyrinth starten
uv run rcj-sim

# Direkt ein bestimmtes Labyrinth (.rcjmaze.json / .json) oder Kalibrierungs-JSON laden
uv run rcj-sim --maze assets/practice-2027.rcjmaze.json
uv run rcj-sim --maze assets/sample_maze.json --calib pfad/zur/fisheye_calib.json
```

---

## 3. Aktuelle Features (Stufe 1)

### 3.1 Realistisches PBR-Rendering & Beleuchtung
- **Cook-Torrance GGX PBR** ([pbr_renderer.py](file:///home/mo/prj/hub/src/rcj_sim/pbr_renderer.py)) mit Tangent-Space Normal-Maps, Roughness-Maps, Metallic-Workflow, ACES-Filmic-Tonemapping und World-Space 3D-Macro-Variation gegen gleichförmige Texturwiederholungen.
- **Konfigurierbare Overhead-Diffuser (`MAX_OVERHEAD_LIGHTS = 6`):**
  - Rechteckige Softbox-Area-Lights mit realistischem Helligkeitsabfall und Representative-Point-Specular.
  - Bis zu 6 Diffuser über `+ Add Diffuser` / `Remove Selected` hinzufügbar und einzeln einstellbar (`Intensity`, `Height`, `Offset X/Z`, `Panel Size`, `Color Temp (K)`).
  - Optionale **sichtbare 3D-Softbox-Gehäuse** in der 3rd-Person-Ansicht (`Show Overhead Light Fixtures` – für die Roboter-Kameras unsichtbar).
  - **2048×2048 16-Tap Poisson-Disk Soft-Shadows** (5-Tap-PCF in den Fisheye-Cubemaps für >60 FPS).
- **Roboter-Seiten-LEDs mit Echtzeit-Schatten:** Zwei an den Seiten des Roboters montierte LED-Spots (mit eigenen `384×384` Shadow-Maps) und getrennt regelbarer Helligkeit (`Left/Right Robot LED`), `Falloff` und `Cone (deg)`.

### 3.2 CAD-Geometrie, Materialien & 2027-Opfer
- **20×20 mm Alu-Extrusionsprofile:** Direkt aus [PROFILE_20_20.STEP](file:///home/mo/prj/hub/assets/models/PROFILE_20_20.STEP) per `cascadio` tesselliert (gecached unter `.cache/`), platziert an allen 4 Ecken jedes Tiles sowie als Stützbeine unter erhöhten Plattformen.
- **2 cm Wände & erhöhte Plattformen:** Wandpaneele (`20 mm` Standarddicke, bündig zu den 2020-Profilen) und `12 mm` dünne Plattform-Bodenplatten.
- **Live-Material-Presets im UI:**
  - *Wall:* `White-Painted 4K Plywood` (mit nicht-periodischen Schmutz- und Bumper-Scuff-Impurities), `Raw 4K Plywood`, `Matte White Melamine`, `Textured White Plaster`
  - *2020 Alu:* `4K Aluminum 1 (Brushed)`, `4K Aluminum 2 (Metal009)`, `Anodized Silver (Proc)`, `Black Anodized 2020`
  - *Floor:* `Matte Competition White`, `Glossy Laminate White`, `Scuffed Arena White`
- **2027-Opfer:** Prozedural gerenderte, supersampled **Smiley-Opfer** (mit Rotation, Farbe, Augenform, Ausdruck) und **5-Ring Cognitive Targets** inkl. Fake/Decoy-Targets.

### 3.3 Dual 160° Kannala-Brandt Fisheye-Kameras
- Zwei seitlich montierte Kameras (`±7.5 cm` seitlich, `7.0 cm` Höhe) rendern jeweils in eine `320×320`-Cubemap (mit Frustum-Culling der rückwärtigen Faces) und werden über den **OpenCV Kannala-Brandt** Fragment-Shader auf **`640×480` (4:3)** projiziert ([fisheye_rig.py](file:///home/mo/prj/hub/src/rcj_sim/fisheye_rig.py)).
- Im UI lassen sich `FOV`, `k1`, `k2`, `k3`, `k4` live anpassen oder per `--calib` aus einer OpenCV-Kalibrierung laden.
- Beide Kamera-Fenster passen ihre `4:3`-Darstellung dynamisch beim Resizen der ImGui-Fenster an.

### 3.4 Steuerung, ToF-PID-Autonavigation & Debug-Visualisierung
- **Manuell:** `W/A/S/D` oder `Pfeiltasten` (Geschwindigkeit einstellbar über `Manual Speed`), `Linksklick + Ziehen` zum Orbitieren der 3rd-Person-Kamera, `Mausrad` zum Zoomen.
- **Auto-PID Maze Nav (`Space`):**
  - 5 simulierte ToF-Strahlen (`L`, `FL`, `F`, `FR`, `R`) mit Kollisionsabfrage gegen Wände, 2020-Profile und Hindernisse.
  - `FOLLOW` / `TURN` State-Machine: Korridor-Zentrierung per PID (`Kp`, `Ki`, `Kd`) und sauberes Drehen auf der Stelle bei 90°-Ecken und 180°-Sackgassen.
  - **Einstellbare Imperfektionen:** `ToF Noise (mm)`, `Steering Bias`, `Motor Wobble` und `Wall Offset (cm)`.
- **Visuelle Debug-Pfeile (`Show ToF & Nav Arrows`):** Zeigt die 5 ToF-Strahlen (Cyan bzw. Rot-Orange bei `< 16 cm`) inkl. Trefferpunkten und einen Richtungspfeil (Grün/Gelb) für den gewünschten Kurs.

### 3.5 Labyrinth-Import (v1.0 & RCJMaze 2027.1)
- Unterstützt das interne `v1.0` JSON-Format sowie den vollständigen **RCJMaze 2027.1 Standard** (`.rcjmaze.json` / `.rcjmaze`) inkl. Multi-Floor-Ebenen, Rampen, Speed-Bumps, Hindernissen, `red`/`blue`/`silver`/`black`-Tiles, automatischen Außenwänden und `wall_pos`-Opferplatzierung ([RCJMAZE_2027_SPEC.md](file:///home/mo/prj/hub/RCJMAZE_2027_SPEC.md)).
- Labyrinthe können direkt im laufenden Simulator über das Panel **Maze Import (.rcjmaze / .json)** gewechselt oder per Dateipfad importiert werden.
