# RCJ Rescue Maze 2027 — High-Performance Victim Detection & Classification Plan

## 1. Problem & Constraints
On the Raspberry Pi CM5 with **Dual 160° Fisheye Cameras (`640x480`)**, we must detect and classify two distinct victim families in real time while rejecting decoys (`fake_empty`, `fake_x_eyes`, `H/S/U`, shapes, tape, wall corners):

1. **Visual Victims (Smileys):** `Happy`, `Sad`, `Neutral` — **any color** with sufficient contrast.
2. **Cognitive Victims (5 Concentric Rings):** `5 cm` outer diameter (`1 cm` center + four `1 cm` rings).
   - Ring values: `black = -2`, `red = -1`, `yellow = 0`, `green = +1`, `blue = +2`.
   - Victim state = sum of the 5 rings: **`2` = Harmed**, **`1` = Stable**, **`0` = Unharmed**.
   - **Critical rule detail:** Adjacent rings **may share the same color** (e.g., `Blue, Yellow, Black, Black, Black` = `+2 + 0 - 2 - 2 - 2 = -4`, or merged black bands). Edge-counting alone fails — rings must be sampled by **normalized radius**.

---

## 2. Chosen Architecture: Two-Stage Hybrid Pipeline

**Selected Strategy:** **Shared Elliptical ROI Proposal (C++20 OpenCV) → Dual Specialized Decoders (Radial 5-Ring Decoder + `32x32` Grayscale Tiny-CNN) + Temporal Voting**.

### Why this is the most performant *and* most accurate choice on CM5
| Approach | CM5 Latency | Smiley Accuracy | 5-Ring Cognitive Accuracy | Verdict |
|---|---|---|---|---|
| Monolithic `320x240` RGB YOLO11n | ~25–45 ms | High | Low–Medium (1 cm rings blur at 15 cm; fails on merged same-color rings) | Too slow & weak on ring math |
| Pure Classical CV (Hough + Rules) | ~2 ms | Medium (fragile to glare/tilt) | High (with radial sampling) | Fragile on tilted/glare smileys |
| **Algorithmic Ellipse-Dewarp + Mouth Curve** | **~1.9 ms** | **High (when ROI is clean)** | **High (radial median)** | **Zero-ML baseline; super fast** |
| **Hybrid: Shared ROI + Radial Ring Decoder + `32x32` Grayscale Tiny-CNN** | **~2.5–4.0 ms total** | **Very High (98%+)** | **Very High (radial median + LAB)** | **Optimal Speed & Accuracy** |

```mermaid
flowchart LR
    Cam["640x480 Fisheye Cam"] --> Down["Resize 320x240 (or ToF-gated)"]
    Down --> Prop["Stage 1: Shared Elliptical ROI Proposal<br/>LAB L -> CLAHE -> AdaptiveThresh -> Morph -> FitEllipse<br/>(~1.8 ms)"]
    Prop --> Split{"Chroma / Multi-Ring<br/>Check?"}
    Split -- "Colored Concentric" --> Cog["Stage 2A: Radial 5-Ring Decoder<br/>Warp Ellipse -> Sample r=0.1,0.3,0.5,0.7,0.9 R<br/>Median LAB -> Sum 5 Rings (~0.15 ms)"]
    Split -- "Smiley / Monochrome / Decoy" --> CNN["Stage 2B: 32x32 Grayscale Tiny-CNN<br/>25K-param Depthwise CNN (ONNX/NCNN)<br/>happy | sad | neutral | background_fp (~0.8 ms)"]
    Cog --> Vote["Stage 3: 3-of-5 Temporal Voting"]
    CNN --> Vote
```

---

## 3. Detailed Pipeline Stages

### Stage 1 — High-Recall Shared Elliptical ROI Proposal (~1.8 ms)
Run **once per frame** (optionally gated when side ToF reads `3–28 cm`) using `assets/vision_pipelines/smiley_cnn_ready.cpp`:
1. **Color-invariant luminance:** Convert BGR → `LAB`, extract `L` channel (`mode=1`).
2. **Local contrast normalization:** `CLAHE(clipLimit=2.8, tileGridSize=8x8)`.
3. **Noise suppression & binarization:** `GaussianBlur(3x3, σ=0.9)` → `AdaptiveThreshold(Gaussian, block=23, C=5, INV)`.
4. **Contour & permissive ellipse filter:** `Morphology(Close, 3x3)` → `findContours(RETR_TREE)` → `fitEllipse` with permissive bounds (`aspect 0.45..2.10`, `circularity >= 0.35`, `solidity >= 0.55`) so tilted fisheye targets are **never missed** (high recall; Stage 2 filters false positives).

### Stage 2A — Cognitive 5-Ring Radial Decoder (~0.15 ms)
1. **Ellipse Dewarp:** Compute affine transform mapping the fitted ellipse `(cx, cy), (w, h), angle` to an upright `50x50` circle (`R = 25 px`).
2. **Exact Ring Midpoint Sampling:** Sample 36 angles (`0°..350°`) at the exact geometric midpoints of the 5 `1 cm` rings:
   - `r = [0.10, 0.30, 0.50, 0.70, 0.90] * R`
   - Taking the **per-ring median** in `LAB` / `HSV` ignores specular LED glare and handles merged same-color rings (e.g., `Black, Black, Black`) automatically.
3. **Color Classification & Sum:** Map each ring's median `(L, a, b)` / `(H, S, V)` to `{black:-2, red:-1, yellow:0, green:+1, blue:+2}` and sum `S = sum(v_1..v_5)`.
   - Valid cognitive states: `S == 2` (`Harmed`), `S == 1` (`Stable`), `S == 0` (`Unharmed`).
   - Reject if radial variance within a ring is too high (not concentric) or `S not in {0, 1, 2}`.

### Stage 2B-Alt — Algorithmic Smiley Classifier (Zero-ML, ~0.2 ms)
If you want **zero neural-network dependencies** or a fast pre-filter before the CNN:
1. **Dewarp fitted ellipse** to an upright `32x32` circle (inverted binary/adaptive mask so strokes = `255`).
2. **Upper-half Eye Check (`y = 7..16`):** Require 2 symmetric foreground blobs (`x_left in 6..15`, `x_right in 17..26`) with comparable area (`0.4 <= A_L/A_R <= 2.5`) — rejects `fake_empty`, `H/S/U`, triangles, and wall corners.
3. **Lower-half Mouth Curvature (`y = 17..27, x = 7..25`):** Compute mean stroke `y` at left/right thirds (`y_ends`) vs. center third (`y_mid`):
   - `y_mid - y_ends > +1.4 px` → **`happy`** (smile curves down in image Y)
   - `y_mid - y_ends < -1.4 px` → **`sad`** (frown curves up in image Y)
   - `|y_mid - y_ends| <= 1.4 px` and horizontal span `>= 8 px` → **`neutral`**

### Stage 2B — `32x32` Grayscale Tiny-CNN for Smileys (~0.8 ms)
1. **Input:** Square-padded `32x32` **CLAHE-normalized Grayscale** crop from Stage 1 (preserving thin eyes/mouths that binary thresholding can drop).
2. **Model Architecture (~25K parameters, ONNX / NCNN INT8):**
   - `Conv2d(1→16, 3x3) + BN + ReLU + MaxPool(2)` → `16x16`
   - `DWConv(16→32, 3x3) + BN + ReLU + MaxPool(2)` → `8x8`
   - `DWConv(32→48, 3x3) + BN + ReLU + GlobalAvgPool` → `48`
   - `Linear(48→4)` → `[happy, sad, neutral, background_fp]`
3. **Training Data Mix (generated via `dataset_exporter.py`):**
   - **80% `Ground-Truth 3D ROI` (`Grayscale`):** Balanced `happy / sad / neutral` + all `fake_*` decoys (labeled `background_fp`) across random solid walls, lighting, surface noise, camera grain, and `160°` fisheye angles.
   - **20% `Vision ROI + IoU Check` (`Save Stray ROIs as background_fp`):** Captures real false-positive wall corners, extrusions, and shadows from Stage 1 so the CNN rejects them cleanly.

### Stage 3 — Temporal Multi-Frame Confirmation (~0.0 ms)
- Track detections over a sliding 5-frame window; trigger a victim report only when **`>= 3 / 5` frames** agree on class with confidence `>= 0.80`.

---

## 4. Implementation Roadmap (Linked Issues)
1. **Export `32x32` Grayscale Dataset** using `Batch 32x32 Dataset Export` (`80% GT 3D ROI` + `20% Vision ROI + background_fp`).
2. **Train Tiny-CNN & Export ONNX**, then benchmark Precision/Recall/F1 across full mazes via **Issue `#3`**.
3. **Implement Cognitive 5-Ring Radial Decoder node** (`cognitive_ring_decoder`) in `vision_pipeline.py` & `vision_cpp_export.py`.
4. **Validate on physical CM5** via **Issue `#5` (Live Run API)** & **Issue `#4` (Checkerboard Calibration)**.
