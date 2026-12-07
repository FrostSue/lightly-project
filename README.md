# Traffic Light State Detection System

A real-time and static-image traffic light state detector built entirely with **classical digital image processing** techniques. No machine learning, no pre-trained models — only OpenCV and NumPy.

---

## Table of Contents

1. [Overview](#overview)
2. [Technical Pipeline](#technical-pipeline)
3. [HSV Color Ranges](#hsv-color-ranges)
4. [Project Structure](#project-structure)
5. [Requirements](#requirements)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Keyboard Controls](#keyboard-controls)
9. [Module Reference](#module-reference)
10. [Diagnostic Output](#diagnostic-output)

---

## Overview

This system detects the active state of a traffic light — **RED**, **YELLOW**, or **GREEN** — by analyzing pixel color distributions in HSV color space. It supports two execution modes:

- **Image mode (default)** — browse a folder of images with keyboard navigation
- **Webcam mode** — live video stream from the default camera

The pipeline is deliberately minimal and explainable: every stage maps to a well-defined classical CV operation, making it suitable for academic presentations and oral technical exams.

---

## Technical Pipeline

### Stage 1 — Color Space Conversion (BGR → HSV)

OpenCV reads images in **BGR** format. Converting to **HSV** (Hue, Saturation, Value) decouples chromaticity (the actual color) from luminance (how bright it is). This makes color thresholding robust to lighting variations — a bright red and a dark red share the same Hue range in HSV, even though they look different in RGB.

```
BGR frame  →  cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)  →  HSV frame
```

### Stage 2 — Multi-Range Color Thresholding

Binary masks are generated with `cv2.inRange(hsv, lower_bound, upper_bound)`. White pixels (255) in the mask indicate the target color; black pixels (0) indicate everything else.

**Red requires two separate ranges** because the red Hue wraps around the circular 0°–180° OpenCV axis (OpenCV compresses the standard 0°–360° Hue to 0°–180°). Red appears near both 0° and 180°:

```
Red mask = inRange(hsv, [0,100,100], [10,255,255])
         | inRange(hsv, [170,100,100], [180,255,255])
```

Yellow and green each fall in a single continuous Hue band, so one `inRange` call suffices for each.

### Stage 3 — Morphological Opening (Noise Reduction)

A **morphological opening** (erosion followed by dilation) is applied to each binary mask using a 5×5 structuring element:

```
cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_5x5)
```

This eliminates isolated noise pixels and small false-positive blobs that survive thresholding, without significantly shrinking genuine detections.

### Stage 4 — Contour Localization and Decision Engine

1. `cv2.countNonZero(mask)` counts active white pixels in each mask → `pixel_counts`
2. The state with the highest pixel count **above** `MIN_PIXEL_AREA = 500` wins. Ties broken: **RED > YELLOW > GREEN**
3. `cv2.findContours` extracts contours from the winning mask; the largest by area is selected
4. `cv2.boundingRect` returns the bounding box `(x, y, w, h)` for the dominant light region
5. If no color exceeds the threshold, the state is reported as **NO SIGNAL**

---

## HSV Color Ranges

OpenCV uses a compressed Hue range of **0–180** (not 0–360).

| Color | Hue Low | Hue High | Sat Low | Sat High | Val Low | Val High | Note |
|-------|---------|----------|---------|----------|---------|----------|------|
| Red (band 1) | 0 | 10 | 100 | 255 | 100 | 255 | Lower Hue wrap |
| Red (band 2) | 170 | 180 | 100 | 255 | 100 | 255 | Upper Hue wrap |
| Yellow | 18 | 35 | 100 | 255 | 100 | 255 | — |
| Green | 36 | 90 | 50 | 255 | 50 | 255 | Lower S/V for faded greens |

> **Why two red ranges?** The HSV Hue axis is circular. Pure red sits at 0° and 360° simultaneously. OpenCV maps this to 0 and 180, so red pixels can appear at either end of the axis.

---

## Project Structure

```
traffic-light-detector/
├── scripts/
│   └── generate_samples.py  # Generates 4 synthetic test images into assets/
├── src/
│   ├── __init__.py
│   ├── config.py            # All tunable constants (HSV bounds, kernel, thresholds)
│   ├── processor.py         # Core CV pipeline — masking, morphology, contour detection
│   └── visualizer.py        # Bounding box rendering, telemetry overlay, diagnostic grid
├── assets/                  # Drop test images here (.jpg, .jpeg, .png)
│   ├── sample_red.jpg
│   ├── sample_yellow.jpg
│   ├── sample_green.jpg
│   └── sample_off.jpg
├── main.py                  # CLI entry point (argparse) — image mode is default
├── requirements.txt         # Python dependencies
├── LICENSE                  # MIT License
└── README.md
```

---

## Requirements

- Python 3.9 or higher
- opencv-python >= 4.8.0
- numpy >= 1.24.0

---

## Installation

```bash
git clone https://github.com/FrostSue/lightly-project.git
cd lightly-project
pip install -r requirements.txt
```

Generate the built-in test images (optional — only needed once):

```bash
python scripts/generate_samples.py
```

---

## Usage

### One-command run (default: image mode on `assets/`)

```bash
python main.py
```

Browses all `.jpg` / `.jpeg` / `.png` images inside `assets/` with keyboard navigation.

### Specific directory

```bash
python main.py --mode image --source path/to/images/
```

### Single image file

```bash
python main.py --mode image --source assets/sample_red.jpg
```

### Webcam (live detection)

```bash
python main.py --mode webcam
```

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `D` or `→` (Right Arrow) | Next image |
| `A` or `←` (Left Arrow) | Previous image |
| `Q` or `ESC` | Exit |

Controls are shown in the footer bar of every diagnostic window.

---

## Module Reference

### `src/config.py`

Centralizes every tunable constant. Edit this file to adjust detection sensitivity without touching any pipeline logic.

| Constant | Type | Default | Description |
|----------|------|---------|-------------|
| `RED_LOWER_1` / `RED_UPPER_1` | `np.ndarray` | `[0,100,100]` / `[10,255,255]` | Lower red Hue band |
| `RED_LOWER_2` / `RED_UPPER_2` | `np.ndarray` | `[170,100,100]` / `[180,255,255]` | Upper red Hue band |
| `YELLOW_LOWER` / `YELLOW_UPPER` | `np.ndarray` | `[18,100,100]` / `[35,255,255]` | Yellow range |
| `GREEN_LOWER` / `GREEN_UPPER` | `np.ndarray` | `[36,50,50]` / `[90,255,255]` | Green range |
| `MORPH_KERNEL` | `np.ndarray` | 5×5 ones (uint8) | Structuring element for opening |
| `MIN_PIXEL_AREA` | `int` | `500` | Minimum white pixels to count as a detection |
| `WINDOW_TITLE` | `str` | `"Traffic Light Detector"` | OpenCV window name |

### `src/processor.py`

```python
class TrafficLightProcessor:
    def process(self, frame: np.ndarray) -> DetectionResult
```

Returns a `DetectionResult` dataclass:

```python
@dataclass
class DetectionResult:
    state: str                          # "RED" | "YELLOW" | "GREEN" | "NONE"
    label: str                          # "RED - STOP" | "YELLOW - READY" | "GREEN - GO" | "NO SIGNAL"
    active_mask: np.ndarray             # Binary mask of the winning color
    bbox: tuple[int,int,int,int] | None # (x, y, w, h) bounding box, or None
    pixel_counts: dict[str, int]        # {"RED": n, "YELLOW": n, "GREEN": n}
```

### `src/visualizer.py`

```python
class TrafficLightVisualizer:
    def annotate(self, frame, result) -> np.ndarray
    def build_diagnostic_grid(self, original, mask, annotated, filename="") -> np.ndarray
```

- `annotate` — draws the bounding box, state label, and pixel telemetry onto a copy of the frame
- `build_diagnostic_grid` — produces a horizontally stacked composite of **Original | Mask | Detection** with a footer bar showing the filename and navigation hints

### `scripts/generate_samples.py`

Standalone utility that writes 4 synthetic test images to `assets/`:

```bash
python scripts/generate_samples.py
```

Generates dark-background traffic light images with realistic glow and noise for each state (Red, Yellow, Green, Off).

---

## Diagnostic Output

The diagnostic window shows three panels side by side, with a footer bar:

| Panel | Content |
|-------|---------|
| **Original** | Raw input frame, unmodified |
| **Mask** | Active binary mask of the detected color |
| **Detection** | Annotated frame: bounding box, state label, pixel counts |
| **Footer** | Current filename + keyboard navigation hints |

Pixel telemetry in the bottom-left corner of the Detection panel:
```
R: 1024   Y: 48   G: 302
```

---

## License

MIT — see [LICENSE](LICENSE) for details.
