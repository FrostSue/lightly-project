"""Generate synthetic traffic light test images for the traffic-light-detector project."""

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def _dark_background(height: int = 480, width: int = 640) -> np.ndarray:
    return np.random.randint(30, 80, (height, width, 3), dtype=np.uint8)


def _draw_housing(img: np.ndarray) -> None:
    # Dark rounded rectangle centered at (320, 240), 100x280 px
    x1, y1 = 270, 100
    x2, y2 = 370, 380
    cv2.rectangle(img, (x1, y1), (x2, y2), (25, 25, 25), thickness=-1)


_LENS_CENTERS: list[Tuple[int, int]] = [(320, 130), (320, 240), (320, 350)]
_INACTIVE_COLOR: Tuple[int, int, int] = (15, 15, 15)
_LENS_RADIUS: int = 35

_ACTIVE_COLORS: dict[str, Tuple[int, int, int]] = {
    "red": (0, 0, 220),
    "yellow": (0, 200, 230),
    "green": (0, 200, 0),
}

_GLOW_COLORS: dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = {
    "red": ((0, 0, 100), (0, 0, 50)),
    "yellow": ((0, 100, 130), (0, 50, 80)),
    "green": ((0, 100, 0), (0, 50, 0)),
}


def _draw_lenses(img: np.ndarray, active: str) -> None:
    """Draw three lens circles; activate the one matching *active* ('red'/'yellow'/'green'/'off')."""
    active_index: int = {"red": 0, "yellow": 1, "green": 2}.get(active, -1)

    for idx, center in enumerate(_LENS_CENTERS):
        if idx == active_index:
            color = _ACTIVE_COLORS[active]
            cv2.circle(img, center, _LENS_RADIUS, color, thickness=-1)
            # Glow bloom rings
            glow1, glow2 = _GLOW_COLORS[active]
            cv2.circle(img, center, _LENS_RADIUS + 5, glow1, thickness=3)
            cv2.circle(img, center, _LENS_RADIUS + 10, glow2, thickness=2)
        else:
            cv2.circle(img, center, _LENS_RADIUS, _INACTIVE_COLOR, thickness=-1)


def _add_noise(img: np.ndarray) -> np.ndarray:
    blurred: np.ndarray = cv2.GaussianBlur(img, (3, 3), 0)
    noise: np.ndarray = np.random.normal(0, 8, blurred.shape).astype(np.int16)
    noisy: np.ndarray = np.clip(blurred.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy


def _build_image(state: str) -> np.ndarray:
    img: np.ndarray = _dark_background()
    _draw_housing(img)
    _draw_lenses(img, active=state)
    return _add_noise(img)


def generate_samples() -> None:
    assets_dir: Path = Path(__file__).parent.parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    states: list[str] = ["red", "yellow", "green", "off"]
    for state in states:
        filename: str = f"sample_{state}.jpg"
        output_path: Path = assets_dir / filename
        img: np.ndarray = _build_image(state)
        cv2.imwrite(str(output_path), img)
        print(f"Saved: assets/{filename}")


if __name__ == "__main__":
    generate_samples()
