import numpy as np

# ---------------------------------------------------------------------------
# HSV Color Ranges
# Each entry is (H_low, S_low, V_low) paired with (H_high, S_high, V_high).
# ---------------------------------------------------------------------------

# Red wraps around the 0/180 Hue boundary in OpenCV's 0-179 scale,
# so two separate bands are required to capture the full red range.
# S/V floors raised to 130/80 to reject dark reds, browns, and skin tones.
RED_LOWER_1: tuple[int, int, int] = (0, 130, 80)
RED_UPPER_1: tuple[int, int, int] = (8, 255, 255)
RED_LOWER_2: tuple[int, int, int] = (172, 130, 80)
RED_UPPER_2: tuple[int, int, int] = (180, 255, 255)

# Hue tightened to 22-32 (pure yellow) to avoid orange and gold.
YELLOW_LOWER: tuple[int, int, int] = (22, 130, 100)
YELLOW_UPPER: tuple[int, int, int] = (32, 255, 255)

# Hue tightened to 42-85 to avoid cyan/teal; S floor raised to reject pale greens.
GREEN_LOWER: tuple[int, int, int] = (42, 100, 60)
GREEN_UPPER: tuple[int, int, int] = (85, 255, 255)

# ---------------------------------------------------------------------------
# Morphological kernel — used for noise removal on binary masks
# ---------------------------------------------------------------------------
MORPH_KERNEL: np.ndarray = np.ones((5, 5), dtype=np.uint8)

# ---------------------------------------------------------------------------
# Detection threshold
# ---------------------------------------------------------------------------
MIN_PIXEL_AREA: int = 500  # minimum white pixels to treat a color as active

# ---------------------------------------------------------------------------
# Display settings
# ---------------------------------------------------------------------------
WINDOW_TITLE: str = "Traffic Light Detector"

FONT_SCALE: float = 0.7
FONT_THICKNESS: int = 2

# Maximum width (px) the diagnostic grid is scaled down to before display.
# Prevents oversized windows on high-resolution cameras or large images.
MAX_DISPLAY_WIDTH: int = 1280

# ---------------------------------------------------------------------------
# State label strings
# ---------------------------------------------------------------------------
STATE_LABELS: dict[str, str] = {
    "RED": "RED - STOP",
    "YELLOW": "YELLOW - READY",
    "GREEN": "GREEN - GO",
    "NONE": "NO SIGNAL",
}

# ---------------------------------------------------------------------------
# Bounding box colors in BGR format
# ---------------------------------------------------------------------------
BBOX_COLORS: dict[str, tuple[int, int, int]] = {
    "RED": (0, 0, 255),
    "YELLOW": (0, 255, 255),
    "GREEN": (0, 255, 0),
    "NONE": (128, 128, 128),
}
