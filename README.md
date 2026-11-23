<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/parallax-wordmark-dark.svg">
    <img alt="parallax" src="assets/brand/parallax-wordmark-light.svg" width="320">
  </picture>
</p>

# RCJ Rescue Maze 2027 — 3D-Simulator, Vision-Studio & Dual-Fisheye-Plattform

Eine Linux-Simulations- und Vision-Plattform für das **RoboCupJunior Rescue Maze 2027** Regelwerk. Der Simulator rendert die Dual-160°-Fisheye-Kameras eines Raspberry Pi CM5 Roboters (PBR-Beleuchtung, Materialphysik, ToF/PID-Autonavigation). Darauf aufbauend gibt es ein Studio für Labyrinthe, Datensätze, CNN-Training, Vision-Pipelines (OpenCV/ONNX, C++20-Export für den CM5) und die Roboter-Anbindung.

Die Bedienung läuft **im Browser**: `rcj-sim` startet einen lokalen Webserver (FastAPI + WebSocket), der 3D-Renderer (**Python + ModernGL**) läuft im selben Prozess in einem eigenen Engine-Thread, die Oberfläche (**React/Vite**) liegt unter `web/`. Die frühere ImGui-Oberfläche gibt es nicht mehr.

Architektur und Protokoll: [docs/WEB_ARCHITECTURE.md](docs/WEB_ARCHITECTURE.md). Hinweise für Entwickler und Agenten: [CLAUDE.md](CLAUDE.md).

---

## 1. Installation

Voraussetzungen: Linux mit OpenGL 3.3 Core (oder EGL für den Betrieb ohne Display), [`uv`](https://docs.astral.sh/uv/) und Node.js mit `npm` (nur zum Bauen der Weboberfläche).

```bash
uv sync                          # Python-Abhängigkeiten in .venv
npm --prefix web ci              # Web-Abhängigkeiten
npm --prefix web run build       # baut web/dist (wird vom Server ausgeliefert)
```

Das Wheel enthält `web/dist`; für einen Checkout muss `web/dist` einmal gebaut werden. Fehlt es, liefert der Server nur API und WebSocket, aber keine Oberfläche, und `rcj-sim` warnt beim Start mit dem Befehl zum Bauen (`npm --prefix web run build`).

---

## 2. Start

```bash
uv run rcj-sim                   # Server starten und den Browser öffnen
uv run rcj-sim --no-browser      # nur den Server starten
uv run rcj-sim-web               # Alias für denselben Server
```

Standardmäßig lauscht der Server auf `http://127.0.0.1:8000`. Das zuletzt geladene Labyrinth wird gemerkt (sonst `assets/sample_maze.json`).

Optionen (Stand X1/#89; `uv run rcj-sim --help` zeigt die aktuelle Liste, `--no-browser` ist die einzige Ergänzung gegenüber `rcj-sim-web`):

| Option | Bedeutung |
|---|---|
| `--maze PFAD` | Labyrinth (`.rcjmaze.json` oder v1.0-`.json`) laden, z. B. `assets/practice-2027.rcjmaze.json` |
| `--calib PFAD` | OpenCV-Fisheye-Kalibrierung (JSON) laden |
| `--host HOST` | Bind-Adresse, Standard `127.0.0.1` (siehe Abschnitt 3) |
| `--port N` | Port, Standard `8000`; `0` wählt einen freien Port |
| `--gl auto\|egl\|glfw` | GL-Backend; `egl` braucht kein Display |
| `--state-dir PFAD` | Einstellungen und Zustand, Standard `.rcj/` |
| `--runs-dir PFAD` | Experiment-Läufe, Standard `runs/` |
| `--live-api` | zusätzlich die Live-HTTP-API auf `127.0.0.1:8765` bereitstellen (standardmäßig aus) |
| `--live-api-port N` | Port der Live-API (`0` = frei) |
| `--token TOKEN` | **derzeit ohne Wirkung** (siehe Abschnitt 3) |
| `--dev` | Entwickler-Endpunkte (Demo-Jobs) aktivieren |
| `--no-browser` | den Browser nicht automatisch öffnen |

---

## 3. Fernzugriff

Der Server bindet standardmäßig nur an `127.0.0.1` und ist damit von anderen Rechnern nicht erreichbar. Der empfohlene Weg ist ein SSH-Portforward; der Server bleibt dabei auf Loopback:

```bash
# auf dem Rechner mit der GPU/dem Simulator
uv run rcj-sim --no-browser --gl egl
# auf dem Laptop
ssh -L 8000:127.0.0.1:8000 user@simulator-host
# danach im Laptop-Browser: http://127.0.0.1:8000
```

`--host 0.0.0.0` (oder eine andere Nicht-Loopback-Adresse) macht den Server für das gesamte Netzwerk erreichbar. **Es gibt dort keine Authentifizierung**: Wer den Port erreicht, kann den Roboter-Bereich, Dateizugriffe der API und Jobs bedienen. `--token` wird zwar akzeptiert, ist aber ein TODO und hat aktuell keine Wirkung; verlasse dich nicht darauf. Auch HTTPS gibt es nicht. Nutze `--host` mit Nicht-Loopback-Adresse nur in einem vertrauenswürdigen Netz oder besser gar nicht und nimm den SSH-Forward.

Die Live-HTTP-API (`--live-api`) lauscht immer nur auf `127.0.0.1`.

---

## 4. Entwicklung

```bash
uv run rcj-sim --no-browser      # Terminal 1: Server auf :8000
npm --prefix web run dev         # Terminal 2: Vite-Dev-Server mit Hot Reload (proxyt /api und /ws auf :8000)
npm --prefix web run check       # tsc + oxlint + vitest
npm --prefix web run gen:api     # API-Typen neu erzeugen (nach jeder Änderung an Server-Modellen oder Routen)
```

Die generierten Dateien `web/src/api/openapi.json` und `schema.d.ts` nie von Hand ändern; `tests/test_openapi_drift.py` prüft das. Weitere Befehle (Playwright, Screenshots) stehen in [CLAUDE.md](CLAUDE.md).

---

## 5. Die sieben Bereiche

Die Navigation links wechselt mit den Tasten `1` bis `7`, `Ctrl+K` öffnet die Befehlspalette, `?` die Tastenübersicht. Mit `` ` `` (Backtick) schaltest du den Fahrmodus um: solange er an ist, steuern WASD und Pfeiltasten den Roboter in jeder Sektion (nicht beim Tippen und nicht bei offenem Dialog), ein kleines Dock zeigt Kamera und Pose.

1. **Arena** (`1`): Roboter im 3D-Labyrinth fahren (WASD), Auto-Exploration, Fisheye-Kameras mit Erkennungen, Licht und Linse, Evaluation und Replay.
2. **Maze** (`2`): Labyrinthe zeichnen, gegen die 2027-Regeln prüfen, generieren, importieren und exportieren.
3. **Data** (`3`): Opfer im Studio aufnehmen, Fast-2D- und 3D-PBR-Datensätze erzeugen, durchsuchen und bereinigen.
4. **Train** (`4`): CNNs mit Live-Kurven und Konfusionsmatrix trainieren, ONNX-Export testen.
5. **Vision** (`5`): Node-Graph-Pipelines (OpenCV/ONNX) live ansehen, als C++ exportieren und per Evolution ROI-Pipelines suchen.
6. **Runs** (`6`): alle Evaluations-, Trainings-, Evolutions- und Datensatz-Läufe ansehen und vergleichen.
7. **Robot** (`7`): CM5 verbinden, Modelle ausrollen, Telemetrie und Kameras ansehen, kalibrieren, Strom steuern.

Weitere Hintergründe: [RCJMAZE_2027_SPEC.md](RCJMAZE_2027_SPEC.md) (Labyrinth-Format), [docs/EVOLUTION_BACKEND.md](docs/EVOLUTION_BACKEND.md), [docs/WEB_PARITY.md](docs/WEB_PARITY.md).

---

## 6. Sicherheit beim Roboter

- Der Server startet **ohne konfigurierten Roboter** (leerer Host). Es verbindet sich nichts, bevor du im Bereich Robot selbst einen Host einträgst und aktiv verbindest.
- Aktionen, die den Roboter verändern (Deploy, Streamer, Kalibrierung), werden nur auf deinen Klick hin ausgeführt. Strom-Aktionen (Neustart, Herunterfahren) brauchen eine ausdrückliche Bestätigung: der Server gibt erst ein einmaliges, kurz gültiges Token zurück, erst die zweite Anfrage führt die Aktion aus.
- Diese Dokumentation und ihre Tests wurden **nicht gegen echte Hardware** geprüft. Die automatischen Tests nutzen einen Fake-CM5 und aufzeichnende Fake-`ssh`/`scp` nur auf `127.0.0.1`. Teste Deploy und Strom-Aktionen zuerst mit Vorsicht an einem Gerät, dessen Verlust nicht kritisch ist.
- Der Kalibrierungsdienst `scripts/pi_libcamera_calib.py` auf dem Pi hat standardmäßig `--bind 0.0.0.0` und keine eigene Authentifizierung (siehe `docs/APP_AUDIT.md`). Betreibe ihn nur in einem vertrauenswürdigen Netz.

---

## 7. Tests

```bash
uv run pytest -q                 # Python-Tests, brauchen einen GL-Kontext (EGL oder GLFW-Fenster)
npm --prefix web run check       # tsc, oxlint, vitest
cd web && npx playwright test    # End-to-End gegen einen echten Server (nur localhost)
```

---

## 8. Projektstruktur

```text
src/rcj_sim/
├── main.py       # CLI-Einstieg (rcj-sim)
├── server/       # FastAPI-App, Engine-Thread, WebSocket, Streams, Jobs, Einstellungen, Läufe
├── core/         # Domänenlogik ohne UI: Labyrinth-Schema/-Generator, Roboter, Evaluator, AppContext
├── render/       # PBR-Renderer, Fisheye-Rig, Meshes, Texturen, GLSL
├── vision/       # Node-Graph-Pipeline, Registry, C++-Export, Presets
├── evolution/    # ROI-Pipeline-Evolution (CGP+NSGA-II, Zufalls-Baseline)
├── dataset/      # Synthetische Daten (2D/3D), CNN-Training
└── hardware/     # CM5-Clients (SSH + HTTP), Kalibrierung
web/              # React/Vite-Oberfläche (src/app, ds, features, lib, ws, api)
assets/           # Beispiel-Labyrinthe, Vision-Pipelines, Modelle, Texturen
cm5/              # C++-Streamer für den Roboter (pipeline.hpp wird generiert)
docs/             # Architektur, Audit, Pläne
```
