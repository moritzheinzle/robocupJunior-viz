# RCJMaze File Format Specification (`2027.1.0`) & Rulebook Notes

- **File Extension:** `.rcjmaze.json` or `.rcjmaze`
- **MIME Type:** `application/vnd.robocup.rcjmaze+json`
- **Encoding:** UTF-8 (no BOM)
- **Rules Reference:** RoboCupJunior Rescue Maze Rules 2027

---

## 1. Overview & Coordinate Systems

### 1.1 Grid Coordinate System (per Floor Level)
Each horizontal `floor` is a 2D Cartesian grid of square tiles (`260 mm` to `320 mm`, default `280 mm`):
- **Origin `(0, 0)`:** Top-left (North-West) corner of the floor's `dimensions` (`width × height`).
- **`+x`:** Eastward (`0 .. width - 1`)
- **`+y`:** Southward (`0 .. height - 1`)
- **`elevation_mm`:** Vertical height of the floor surface relative to ground floor `level: 0`.
- **Cardinal Directions:** `"N"` (`-y`), `"E"` (`+x`), `"S"` (`+y`), `"W"` (`-x`).

### 1.2 Normalized Wall Coordinates (`wall_pos`)
Victims and fake decoys are placed on the inner face of a `"solid"` wall using `(x, y)` in `[0.0, 1.0]`:
- **`(0.0, 0.0)`:** Bottom-left corner at the floor line (viewed frontally from inside the tile).
- **`x`:** `0.0` (left edge) to `1.0` (right edge); `0.5` is horizontally centered.
- **`y`:** `0.0` (floor line) to `1.0` (top edge of wall).

---

## 2. Document Structure

### 2.1 `metadata`
| Field | Type | Default | 2027 Rulebook Constraint |
|---|---|---|---|
| `id`, `name` | `string` | Required | Unique arena slug and display title |
| `rules_edition` | `string` | `"2027"` | Must be `"2027"` |
| `tile_size_mm` | `number` | `280` | `260 <= x <= 320` (0% tolerance) |
| `wall_height_mm` | `number` | `125` | `>= 125` (±10% tolerance → `>= 112.5`) |
| `wall_thickness_mm` | `number` | `20` | Matches 20×20 mm aluminum extrusion posts flush |
| `ceiling_clearance_mm` | `number` | `250` | `>= 250` under overpasses/ceilings |

### 2.2 `environment`
- **`start_tile`**: `{ "floor": int, "x": int, "y": int, "orientation": "N"|"E"|"S"|"W" }` (must have `hazard_zone: false`, Sec. 4.2.2).
- **`floors[]`**: `{ level, name, elevation_mm, dimensions: {width, height}, cells[] }`. Omitted `(x, y)` cells default to `type: "normal", surface: "standard", hazard_zone: false, walls: {}`.
- **`connections[]`**: Links floors via `"ramp"` or `"stairs"` (`incline_deg <= 25°` outside Hazard Zone, `<= 30°` inside Hazard Zone, Sec. 4.4.4–4.4.5).

### 2.3 `cell` Surfaces & Features (Sec. 4.2–4.4)
- **`surface`**: `"standard"` (white), `"silver"` (checkpoint, +10 pts), `"black"` (impassable trap / LoP), `"blue"` (5 s stop, +30 pts), `"red"` (Hazard Zone entrance, Sec. 4.2.1).
- **`hazard_zone`**: `bool` — every open boundary between `false` and `true` must pass through a `"red"` tile.
- **`debris`**: `bool` — loose debris ≤ 10 mm high, valid only when `hazard_zone == true` (Sec. 4.4.3).
- **`speed_bump`**: `{ height_mm, orientation: "N-S"|"E-W" }` (`<= 10 mm` outside Hazard Zone, `<= 20 mm` inside).
- **`obstacles[]`**: Free-standing `"cylinder"` or `"box"` (`height_mm >= 150`, Sec. 4.4.2).

### 2.4 `victim` (Sec. 4.4.6 & Sec. 6.7)
- **Placement (Sec. 4.4.6.1):** Only on `"solid"` walls not facing colored tiles (`silver`, `black`, `blue`, `red`), obstacles, speed bumps, stairs, or ramps.
- **Vertical Clearance (Sec. 4.4.6.1):** *"Any part of the victim must be 7 cm from the floor"*:
  $$\frac{70 + \text{diameter\_mm}/2}{\text{wall\_height\_mm}} \le \text{wall\_pos.y} \le \frac{\text{wall\_height\_mm} - \text{diameter\_mm}/2}{\text{wall\_height\_mm}}$$
  - For `wall_height_mm = 125`: Smiley (`40 mm`) → `y >= 0.72`; Cognitive (`50 mm`) → `y >= 0.76`.
- **Smiley (`category: "smiley"`):** `diameter_mm` (40), `rotation_deg` (`0..360`), `color`.
- **Cognitive (`category: "cognitive"`):** `outer_diameter_mm` (50), `rings[5]` (outer-to-inner) from `{"black": -2, "red": -1, "yellow": 0, "green": +1, "blue": +2}`.
  - Sum `== 2` → `"harmed"` (`2` kits)
  - Sum `== 1` → `"stable"` (`1` kit)
  - Sum `== 0` → `"unharmed"` (`0` kits)
  - Any other sum → `"fake"` (decoy, `-5` pts on misidentification)

---

## 3. Identified Spec Improvements (Official 2027 Rulebook Alignment)

1. **Implicit Outer Perimeter Walls (Sec. 4.1):**
   - *Issue:* Sparse `cells` arrays often omit `"solid"` walls on the outer boundary of a floor, leaving open-air perimeter gaps.
   - *Fix / Rule:* Any tile edge bordering out-of-bounds, `"void"`, or a different-elevation tile must be treated as `"solid"` unless explicitly connected by a `connection` portal (`from`/`to`). Our loader in [maze_schema.py](file:///home/mo/prj/hub/src/rcj_sim/maze_schema.py) now enforces this automatically.
2. **Wall Thickness vs. 20×20 mm Aluminum Extrusions (Sec. 4.1):**
   - *Issue:* `wall_thickness_mm: 12` leaves an 8 mm step/recess against standard 20×20 mm (`PROFILE_20_20.STEP`) corner extrusions.
   - *Fix / Rule:* Default `wall_thickness_mm` to `20` (and clamp to `>= 20 mm` when rendering with 20×20 extrusions) so walls sit flush with corner posts.
3. **Smiley Expression & Visual Variation Metadata (Sec. 4.4.6.3):**
   - *Improvement:* Allow optional `smiley.expression` (`"happy" | "sad" | "neutral"`), `stroke_width`, `bg_color`, and `eye_shape` (`"circle" | "oval" | "arc" | "dot"`) in addition to `state`, so simulators and synthetic dataset generators can model sticker variations independently of `state`.
4. **Explicit `rings` Ordering:**
   - *Improvement:* Specify explicitly that `cognitive.rings` is ordered **outer-to-inner** (`rings[0]` = outermost ring, `rings[4]` = center bullseye) so all renderers and ring-segmentation validators agree.
5. **Hazard Zone Perimeter & Connection Portals:**
   - *Improvement:* Require `"void"` cells to be excluded from implicit perimeter walls only on the void side, while adjacent `"normal"` cells bordering `"void"` automatically receive `"solid"` perimeter walls.
